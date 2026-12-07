"""B2 route of the ARPES engine router: polarization ARPES from QE projections (no Qt).

``QEProjARPESWrapper.run_simulation(crystal_data, experiment_kwargs)`` takes

crystal_data
    ``structure``   pymatgen Structure of the QE run (same atom order as the inputs)
    ``proj_path``   atomic_proj.xml or atomic_proj.xml.gz of a bands + projwfc run
    ``upf``         {species: UPF path} (fully relativistic for spin-orbit runs)
    ``alat``        optional alat in A (default |a1|) to convert QE k (2 pi / alat) to 1/A
    ``proj``        optional pre-read dict from ``qe_bands_io.stream_atomic_proj`` (skips the file)

experiment_kwargs (all optional)
    hv, work, mfp, lmax, spinor, final (dict: kind pw|atom|ss, v0_eV, rmt_emitter, rmt_scatterer,
    phase_shifts_deg, lmax_scatter, r_max, extra_atoms), theta_deg, side, slit_azimuth_deg, flipped,
    k_indices, band_window, time_reversal, pols, E_grid (emin, emax, n), gauss_sigma_eV,
    lorentz_gamma_eV, temperature_K, energy_shift_eV, k_scale, k_origin, progress(i, n)

and returns ``{"cut": CutResult, "maps": {...}, "checks": {...}, "tensors": {pol: TensorData},
"meta": {...}}`` with one (E, k) TensorData per polarization plus ``CD = CP - CM``.
"""
from __future__ import annotations

import os

import numpy as np

from tensorspec.core.data_models import TensorData
from tensorspec.core.arpes.one_step.qe_proj_arpes import (
    FinalStateOptions,
    QEProjARPES,
    broaden_cut,
    k_cart_to_inv_ang,
    polarizations,
    rotate_c2_about_slit,
    simulate_cut,
)


def _final_options(spec) -> FinalStateOptions:
    if spec is None:
        return FinalStateOptions()
    if isinstance(spec, FinalStateOptions):
        return spec
    spec = dict(spec)
    spec["phase_shifts_deg"] = {int(k): float(v) for k, v in (spec.get("phase_shifts_deg") or {}).items()}
    return FinalStateOptions(**spec)


class QEProjARPESWrapper:
    """Thin orchestration around ``qe_proj_arpes`` for the router and the DFT-suite tab."""

    def run_simulation(self, crystal_data: dict, experiment_kwargs: dict | None = None) -> dict:
        kw = dict(experiment_kwargs or {})
        structure = crystal_data["structure"]
        upf = crystal_data["upf"]
        proj = crystal_data.get("proj")
        if proj is None:
            from tensorspec.core.dft.qe_bands_io import stream_atomic_proj

            proj = stream_atomic_proj(crystal_data["proj_path"], k_indices=kw.get("k_indices"), progress=kw.get("read_progress"))
        alat = crystal_data.get("alat") or float(np.linalg.norm(structure.lattice.matrix[0]))
        k_inv = k_cart_to_inv_ang(proj["k"], alat)
        E_rel = np.asarray(proj["E"], float) - float(proj["fermi"])
        nk = E_rel.shape[0]
        k_indices = kw.get("k_indices")
        if k_indices is None or proj.get("nk", nk) != nk:
            # a pre-filtered projection dict already holds only the requested k-points
            k_indices = list(range(nk))
        final = _final_options(kw.get("final"))
        sim = QEProjARPES(
            structure, upf, hv=kw.get("hv", 75.0), work=kw.get("work", 4.5), mfp=kw.get("mfp", 5.0),
            lmax=kw.get("lmax", 2), spinor=kw.get("spinor", True), final=final,
        )
        if len(sim.states) != proj["proj"].shape[1]:
            raise ValueError(
                f"basis mismatch: {len(sim.states)} atomic states from the UPFs / structure vs "
                f"{proj['proj'].shape[1]} in atomic_proj.xml (check atom order, pseudopotentials, lspinorb)"
            )
        pols, q = polarizations(kw.get("theta_deg", 55.0), kw.get("side", +1), kw.get("slit_azimuth_deg", 0.0))
        face = +1
        if kw.get("flipped", False):
            pols = rotate_c2_about_slit(pols, kw.get("slit_azimuth_deg", 0.0))
            face = -1
        wanted = kw.get("pols") or ["LH", "LV", "CP", "CM"]
        pols = {p: pols[p] for p in ("LH", "LV", "CP", "CM")}  # always all four: checks need them
        cut = simulate_cut(
            sim, proj["proj"], E_rel, k_inv, k_indices, pols=pols, face=face,
            band_window=tuple(kw.get("band_window", (-2.0, 0.5))), time_reversal=kw.get("time_reversal", True),
            progress=kw.get("progress"),
        )
        emin, emax, n = kw.get("E_grid", (-2.0, 0.5, 251))
        E_grid = np.linspace(float(emin), float(emax), int(n))
        br = broaden_cut(
            cut, E_grid,
            gauss_sigma_eV=kw.get("gauss_sigma_eV", 0.03), lorentz_gamma_eV=kw.get("lorentz_gamma_eV", 0.03),
            temperature_K=kw.get("temperature_K", 20.0), energy_shift_eV=kw.get("energy_shift_eV", 0.0),
            k_scale=kw.get("k_scale", 1.0), k_origin=kw.get("k_origin", 0.0),
        )
        br["maps"]["CD"] = br["maps"]["CP"] - br["maps"]["CM"]
        meta = {
            "engine": "B2 ARPES from QE projections",
            "proj_path": crystal_data.get("proj_path", ""),
            "hv": sim.hv, "work_function": sim.work, "mfp": sim.mfp, "final_state": final.kind,
            "v0_eV": final.v0_eV, "rmt_emitter": dict(final.rmt_emitter), "phase_shifts_deg": dict(final.phase_shifts_deg),
            "theta_deg": kw.get("theta_deg", 55.0), "side": kw.get("side", +1),
            "slit_azimuth_deg": kw.get("slit_azimuth_deg", 0.0), "flipped": bool(kw.get("flipped", False)),
            "photon_direction": [float(x) for x in q], "bands": [int(b) for b in cut.bands],
            "band_window": list(kw.get("band_window", (-2.0, 0.5))), "time_reversal": bool(kw.get("time_reversal", True)),
            "gauss_sigma_eV": kw.get("gauss_sigma_eV", 0.03), "lorentz_gamma_eV": kw.get("lorentz_gamma_eV", 0.03),
            "temperature_K": kw.get("temperature_K", 20.0), "energy_shift_eV": kw.get("energy_shift_eV", 0.0),
            "k_scale": kw.get("k_scale", 1.0), "k_origin": kw.get("k_origin", 0.0),
            "checks": dict(cut.checks),
            "limits": "no multiple scattering; CD sign of the top band depends on r_MT; DFT+U projections unverified",
        }
        tensors = {}
        for p in list(wanted) + ["CD"]:
            if p not in br["maps"]:
                continue
            tensors[p] = TensorData(
                value=np.asarray(br["maps"][p], float),
                axes=[br["E"], br["k"]],
                labels=["Energy", "k"],
                units=["eV", "1/Å"],
                data_type=f"Simulated ARPES (QE B2, {p})",
                metadata=dict(meta, polarization=p),
            )
        return {"cut": cut, "maps": br, "checks": dict(cut.checks), "tensors": tensors, "meta": meta}


def upf_for_structure(structure, pseudo_files: dict) -> dict:
    """Keep only the species present in ``structure`` from a {species: UPF path} map."""
    species = {site.specie.symbol for site in structure}
    missing = [s for s in species if s not in pseudo_files]
    if missing:
        raise FileNotFoundError(f"no UPF for {', '.join(sorted(missing))}")
    return {s: os.path.abspath(pseudo_files[s]) for s in species}
