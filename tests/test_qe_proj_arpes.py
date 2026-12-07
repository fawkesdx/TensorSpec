"""Part 5: ARPES from QE projections (B2) — conventions, geometry, checks; real-run validation when present."""
import os

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from tensorspec.core.arpes.one_step.qe_proj_arpes import (
    CutResult,
    FinalStateOptions,
    broaden_cut,
    build_basis,
    consistency_checks,
    gaunt_dipole,
    k_cart_to_inv_ang,
    kramers_whole,
    polarizations,
    rotate_c2_about_slit,
    time_reverse,
    to_lms,
    ylm,
)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MONO = os.path.expanduser("~/Documents/AI_Sandy_QE_work_WTe2/mono")
UPF = {"W": os.path.join(REPO, "pseudo", "W_FR.upf"), "Te": os.path.join(REPO, "pseudo", "Te_FR.upf")}
HAVE_RUN = os.path.isfile(os.path.join(MONO, "atomic_proj.xml.gz")) and all(os.path.isfile(p) for p in UPF.values())


def test_ylm_orthonormal_and_condon_shortley():
    x, w = np.polynomial.legendre.leggauss(30)
    ph = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    TH, PH = np.meshgrid(np.arccos(x), ph, indexing="ij")
    W = np.outer(w, np.full(60, 2 * np.pi / 60))
    for (l1, m1), (l2, m2) in [((1, 1), (1, 1)), ((2, -1), (2, -1)), ((1, 1), (1, -1)), ((2, 0), (1, 0))]:
        v = np.sum(W * np.conj(ylm(l1, m1, TH, PH)) * ylm(l2, m2, TH, PH))
        assert abs(v - (1.0 if (l1, m1) == (l2, m2) else 0.0)) < 1e-10
    # Condon-Shortley: Y_1,1 = -sqrt(3/8pi) sin(th) e^{i ph}
    assert abs(ylm(1, 1, np.pi / 2, 0.0) + np.sqrt(3 / (8 * np.pi))) < 1e-12
    assert abs(ylm(1, -1, np.pi / 2, 0.0) - np.sqrt(3 / (8 * np.pi))) < 1e-12


def test_gaunt_dipole_selection_rules():
    G = gaunt_dipole(2)
    # z couples m -> m, x/y couple m -> m +- 1
    assert all(k[1] == k[3] for k in G[2])
    assert all(abs(k[1] - k[3]) == 1 for k in G[0]) and all(abs(k[1] - k[3]) == 1 for k in G[1])
    assert abs(G[2][(1, 0, 0, 0)] - 1 / np.sqrt(3)) < 1e-8  # <Y10| cos th |Y00>


def test_spinor_basis_and_time_reversal():
    chis = {"X": [dict(l=1, j=1.5), dict(l=1, j=0.5)]}
    states = build_basis(["X"], chis, spinor=True)
    assert len(states) == 4 + 2  # j = 3/2: 4 states, j = 1/2: 2 states
    for s in states:
        assert abs(sum(cf ** 2 for _, _, cf in s["comp"]) - 1.0) < 1e-12
    rng = np.random.default_rng(0)
    c = rng.normal(size=(3, 6)) + 1j * rng.normal(size=(3, 6))
    A = to_lms(c, states, 1, 2, lmax=1)
    B = time_reverse(A, lmax=1)
    # Theta^2 = -1 and |B| = |A| per (atom, chi) block
    assert np.allclose(time_reverse(B, lmax=1), -A)
    assert np.allclose(np.abs(B).sum((2, 3, 4)), np.abs(A).sum((2, 3, 4)))
    assert build_basis(["X"], {"X": [dict(l=2, j=None)]}, spinor=False).__len__() == 5
    with pytest.raises(ValueError):
        build_basis(["X"], {"X": [dict(l=2, j=None)]}, spinor=True)


def test_kramers_pairs_whole():
    assert kramers_whole([3, 4, 5], 20) == [2, 3, 4, 5]
    assert kramers_whole([2, 3], 20) == [2, 3]
    assert kramers_whole([19], 20) == [18, 19]


def test_geometry_polarizations_and_flip():
    pols, q = polarizations(55.0, side=-1, slit_azimuth_deg=0.0)
    assert np.allclose(pols["LV"], [1, 0, 0])
    assert abs(np.dot(pols["LH"], q)) < 1e-12 and abs(np.dot(pols["LV"], q)) < 1e-12
    assert np.allclose(q, [0, np.sin(np.radians(55)), -np.cos(np.radians(55))])
    assert np.allclose(pols["CP"] + pols["CM"], np.sqrt(2) * pols["LV"])
    # slit along y: LV along y, light in the x-z plane
    pols_y, q_y = polarizations(55.0, side=+1, slit_azimuth_deg=90.0)
    assert np.allclose(pols_y["LV"], [0, 1, 0]) and abs(q_y[1]) < 1e-12
    flipped = rotate_c2_about_slit(pols, 0.0)
    assert np.allclose(flipped["LV"], pols["LV"]) and np.allclose(flipped["LH"], pols["LH"] * np.array([1, -1, -1]))
    assert np.allclose(k_cart_to_inv_ang([[0.5, 0, 0]], 3.5), [[np.pi / 3.5, 0, 0]])


def test_consistency_checks_and_broadening():
    k = np.array([-0.2, -0.1, 0.1, 0.2])
    E = np.array([[-0.5, -0.2]] * 4)
    lh = np.array([[1, 2], [3, 4], [3, 4], [1, 2]], float)
    cd = np.array([[0.1, -0.1], [0.2, 0.0], [-0.2, 0.0], [-0.1, 0.1]])
    I = {"LH": lh, "LV": lh * 0.5, "CP": 0.75 * lh + cd / 2, "CM": 0.75 * lh - cd / 2}
    ch = consistency_checks(k, I)
    assert ch["cp_cm_vs_lh_lv"] < 1e-12 and ch["LH_even_residual"] < 1e-12 and ch["CD_odd_residual"] < 1e-12
    res = CutResult(k=k, E=E, I=I, bands=np.array([0, 1]), checks=ch)
    br = broaden_cut(res, np.linspace(-1, 0.3, 131), gauss_sigma_eV=0.02, lorentz_gamma_eV=0.02, energy_shift_eV=-0.1, k_scale=2.0)
    assert br["maps"]["LH"].shape == (131, 4) and np.allclose(br["k"], 2 * k)
    i_peak = np.argmax(br["maps"]["LH"][:, 1])
    assert abs(br["E"][i_peak] - (-0.3)) < 0.02  # shifted band at -0.2 - 0.1
    assert br["maps"]["LH"][-1, 1] < 1e-3 * br["maps"]["LH"].max()  # Fermi cutoff above E_F


@pytest.mark.skipif(not HAVE_RUN, reason="real monolayer WTe2 run / FR pseudopotentials not present")
def test_real_run_symmetry_checks_all_final_states():
    from tensorspec.core.arpes.one_step.qe_proj_arpes import QEProjARPES, simulate_cut, to_lms as _to_lms
    from tensorspec.core.arpes.one_step.qe_proj_wrapper import QEProjARPESWrapper
    from tensorspec.core.dft.qe_bands_io import stream_atomic_proj

    rows = [l.split() for l in open(os.path.join(MONO, "relaxed_positions.txt")) if l.strip()]
    st = Structure(Lattice.orthorhombic(3.497941, 6.338274, 20.0), [r[0] for r in rows], [[float(x) for x in r[1:4]] for r in rows])
    d = stream_atomic_proj(os.path.join(MONO, "atomic_proj.xml.gz"), k_indices=[90, 120])
    E = d["E"] - d["fermi"]
    k = k_cart_to_inv_ang(d["k"], 3.497941)
    pols, _ = polarizations(55.0, -1)
    direct = None
    for kind in ("pw", "atom", "ss"):
        sim = QEProjARPES(st, UPF, hv=75.0, work=4.5, mfp=5.0, final=FinalStateOptions(kind=kind, rmt_emitter={"W": 1.4, "Te": 1.4}))
        assert len(sim.states) == d["proj"].shape[1]
        res = simulate_cut(sim, d["proj"], E, k, [0, 1], pols=pols, band_window=(-1.7, 0.45))
        assert res.checks["cp_cm_vs_lh_lv"] < 1e-12
        assert res.checks["LH_even_residual"] < 1e-8 and res.checks["LV_even_residual"] < 1e-8
        assert res.checks["CD_odd_residual"] < 1e-8
        assert len(res.bands) % 2 == 0
        if kind == "ss":
            A = _to_lms(d["proj"][0][:, res.bands].T, sim.states, len(st), sim.nchi)
            m_direct = sim.amplitudes(A, k[0, :2], E[0, res.bands], pols)
            m_noscat = sim.amplitudes_ss(A, k[0, :2], E[0, res.bands], pols, scatter=False)
            assert np.abs(m_direct - m_noscat).max() < 1e-12 * np.abs(m_direct).max()
    out = QEProjARPESWrapper().run_simulation(
        {"structure": st, "proj": d, "upf": UPF, "proj_path": "x"},
        {"final": {"kind": "pw", "phase_shifts_deg": {0: 30, 1: 0, 2: 30, 3: 210}}, "band_window": (-1.7, 0.45), "E_grid": (-1.7, 0.45, 100)},
    )
    assert set(out["tensors"]) == {"LH", "LV", "CP", "CM", "CD"}
    t = out["tensors"]["CD"]
    assert t.value.shape == (100, 4) and t.labels == ["Energy", "k"] and t.metadata["final_state"] == "pw"
