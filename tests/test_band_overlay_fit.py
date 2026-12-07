"""Part 6: DFT band overlay free-knob fit — synthetic recovery, peak extraction from peak-fit
products, path splitting, and the monolayer WTe2 reference fit (match_free_knobs.py) when
the QE run and the peak table are present."""
import json
import os
import re

import numpy as np
import pytest
import xarray as xr

from tensorspec.core.arpes import band_overlay_fit as bf

#: reference analysis folder (WTe2_monolayer_peaks.json, WTe2_monolayer_free_knob_fit.json) and the
#: monolayer QE run (wte2_bands.dat.gnu, scf.out); unset -> the reference test is skipped
REF_DIR = os.environ.get("TENSORSPEC_WTE2_REF_DIR", "")
MONO = os.environ.get("TENSORSPEC_WTE2_QE_MONO", "")
HAVE_REF = bool(REF_DIR and MONO) and all(os.path.isfile(p) for p in (
    os.path.join(REF_DIR, "WTe2_monolayer_peaks.json"), os.path.join(REF_DIR, "WTe2_monolayer_free_knob_fit.json"),
    os.path.join(MONO, "wte2_bands.dat.gnu"), os.path.join(MONO, "scf.out")))


def _bands():
    k = np.linspace(0, 0.8, 81)
    E = np.array([-0.3 - 1.5 * k ** 2, 0.2 - 3.0 * k ** 2, -2.5 + 0.1 * k, 1.5 + k])       # last two outside the window
    return k, E


def _peakfit_ds(direction, positions, centres, names=("a", "b")):
    line_axis, fit_axis = ("Energy", "kx") if direction == "mdc" else ("kx", "Energy")
    c = np.asarray(centres, float)
    return xr.Dataset(
        {"centre": ((line_axis, "band"), c), "centre_err": ((line_axis, "band"), np.full_like(c, 0.002))},
        coords={line_axis: np.asarray(positions, float), "band": np.array(list(names), dtype=object)},
        attrs={"kind": f"{direction}_peakfit", "direction": direction, "line_axis": line_axis, "fit_axis": fit_axis},
    )


def test_curve_points_and_residual_metric():
    k, E = _bands()
    pts = bf.curve_points(k, E, n=50)
    assert pts.shape == (2 * 4 * 50, 2)                      # 2 bands in the window x (±k, ±repeated zone)
    assert bf.curve_points(k, E, n=50, mirror=False, repeat_zone=False).shape == (100, 2)
    assert np.isclose(pts[:, 1].max(), 0.2) and np.isclose(pts[:, 1].min(), 0.2 - 3.0 * 0.64)
    curves = bf.band_curves(k, E, {"dE": -0.1, "ks": 2.0})
    assert len(curves) == 8 and np.isclose(curves[0][0].max(), 1.6) and np.isclose(curves[0][1][0], -0.4)
    pk = np.array([[0.0, -0.3 + 0.03], [0.02, 0.2]])         # 0.03 eV above the first band top, on the second
    dist, near = bf.residuals(bf.DEFAULT_KNOBS, k, E, pk)
    assert abs(dist[0] - 1.0) < 0.05 and dist[1] < 0.1       # 0.03 eV = one metric unit
    assert np.allclose(near[1], [0.02, 0.2], atol=0.02)      # on the second band next to the peak


def test_free_knobs_recovered_on_synthetic_peaks():
    k, E = _bands()
    truth = {"dE": -0.15, "k0": -0.02, "ks": 0.95, "w": 1.0}
    kp = np.linspace(-0.5, 0.5, 26)
    pk = np.vstack([np.column_stack([truth["ks"] * kp + truth["k0"], truth["w"] * np.interp(np.abs(kp), k, E[i]) + truth["dE"]])
                    for i in (0, 1)])
    p, err = bf.fit_free_knobs(k, E, pk, ("dE", "k0", "ks"))
    assert abs(p["dE"] - truth["dE"]) < 0.005 and abs(p["k0"] - truth["k0"]) < 0.003 and abs(p["ks"] - truth["ks"]) < 0.01
    assert p["w"] == 1.0 and set(err) == {"dE", "k0", "ks"}
    out = bf.fit_stages(k, E, pk)
    assert list(out) == [s for s, _ in bf.STAGES]
    assert out["none"]["rms"] > out["E shift"]["rms"] > out["+ k scale"]["rms"]
    assert out["+ k scale"]["rms_k"] < 0.003 and out["+ k scale"]["rms_E"] < 0.005
    assert "rms" in bf.describe_stage("+ k scale", out["+ k scale"])
    ds = bf.overlay_fit_dataset(out, peaks={"points": pk, "track": ["t"] * len(pk)}, attrs={"segment": "Γ-X", "k_factor": 1.0})
    assert ds.attrs["kind"] == bf.OVERLAY_KIND and ds["params"].shape == (6, 4) and ds["peaks"].shape == (len(pk), 2)
    assert float(ds["params"].sel(stage="+ k scale", knob="ks")) == pytest.approx(p["ks"], abs=1e-6)
    with pytest.raises(ValueError):
        bf.fit_free_knobs(k, E, np.zeros((0, 2)), ("dE",))


def test_peaks_from_peakfit_datasets():
    mdc = _peakfit_ds("mdc", [-0.3, -0.2, -0.1], [[-0.2, 0.2], [-0.15, np.nan], [-0.1, 0.1]])
    p = bf.peaks_from_peakfit_dataset(mdc)
    assert p["points"].shape == (5, 2) and p["points"][0].tolist() == [-0.2, -0.3] and all(t.startswith("mdc_peakfit:") for t in p["track"])
    assert bf.peaks_from_peakfit_dataset(mdc, bands=["b"])["points"].shape == (2, 2)
    assert bf.peaks_from_peakfit_dataset(mdc, k_range=(0, 1))["points"].shape == (2, 2)
    assert bf.peaks_from_peakfit_dataset(mdc, max_err=0.001)["points"].shape == (0, 2)
    edc = _peakfit_ds("edc", [0.1, 0.2], [[-0.4, -0.1], [-0.45, -0.12]])
    q = bf.peaks_from_peakfit_dataset(edc)
    assert q["points"].tolist()[0] == [0.1, -0.4]
    both = bf.merge_peaks(p, q, None)
    assert both["points"].shape == (9, 2) and both["track"].size == 9
    assert bf.merge_peaks()["points"].shape == (0, 2)


def test_segments_from_path_and_band_structure_dict():
    k = np.concatenate([np.linspace(0, 0.5, 51), np.linspace(0.5, 1.5, 101)[1:]])   # Y(0) Γ(0.5) X(1.5)
    E = np.column_stack([-k, k - 1])                                                 # two bands
    segs = bf.segments_from_path(k, E, [0.0, 0.5, 1.5], ["Y", "G", "X"], k_factor=2.0)
    assert set(segs) == {"Γ-Y", "Γ-X"} or set(segs) == {"G-Y", "G-X"}
    gy = segs[[s for s in segs if s.endswith("Y")][0]]
    gx = segs[[s for s in segs if s.endswith("X")][0]]
    assert gy[0][0] == 0 and np.isclose(gy[0][-1], 1.0) and gy[1].shape == (2, 51)
    assert np.isclose(gy[1][0][0], -0.5) and np.isclose(gy[1][0][-1], 0.0)                 # measured away from Γ
    assert np.isclose(gx[0][-1], 2.0) and gx[1].shape == (2, 101) and np.isclose(gx[1][0][0], -0.5)
    assert bf.segments_from_path(k, E, [0.0, 0.5, 1.5], ["Y", "G", "X"], every=2)["G-X" if "G-X" in segs else "Γ-X"][1].shape[0] == 1
    bs = {"k_dist": k, "eigenvalues": E, "node_pos": [0.0, 0.5, 1.5], "node_labels": ["Y", "Γ", "X"], "k_unit": "2pi/alat", "alat": np.pi}
    assert np.isclose(bf.k_factor_of(bs), 2.0)
    assert np.isclose(bf.segments_from_band_structure(bs)["Γ-X"][0][-1], 2.0)
    bs_tb = {"k_dist": k, "eigenvalues": E, "node_idx": [0, 50, 150], "labels": ["Y", "Γ", "X"]}
    assert np.isclose(bf.segments_from_band_structure(bs_tb)["Γ-X"][0][-1], 1.0)
    with pytest.raises(ValueError):
        bf.segments_from_band_structure({"k_dist": k, "eigenvalues": E})


@pytest.mark.skipif(not HAVE_REF, reason="TENSORSPEC_WTE2_REF_DIR / TENSORSPEC_WTE2_QE_MONO not set or incomplete")
def test_monolayer_wte2_reference_fit():
    from tensorspec.core.dft.qe_bands_io import parse_bands_gnu

    A = 3.497941
    ef = float(re.findall(r"the Fermi energy is\s+([-\d.]+)", open(os.path.join(MONO, "scf.out")).read())[-1])
    k, E = parse_bands_gnu(os.path.join(MONO, "wte2_bands.dat.gnu"))
    segs = bf.segments_from_path(k, E - ef, [k[0], k[80], k[160]], ["Y", "Γ", "X"], k_factor=2 * np.pi / A, every=2)
    peaks = json.load(open(os.path.join(REF_DIR, "WTe2_monolayer_peaks.json")))
    pk = np.array([[p["k"], p["E"]] for p in peaks["peaks"]])
    ref = json.load(open(os.path.join(REF_DIR, "WTe2_monolayer_free_knob_fit.json")))
    for seg, key in (("Γ-X", "X"), ("Γ-Y", "Y")):
        out = bf.fit_stages(*segs[seg], pk)
        for label, entry in out.items():
            r = ref[f"{key}:{label}"]
            for n in bf.KNOBS:
                # within 2e-3, or half the quoted 1 sigma (least_squares on soft_l1 is not bit-reproducible)
                tol = max(2e-3, 0.5 * r["errors"].get(n, 0.0))
                assert abs(entry["params"][n] - r["params"][n]) < tol, (key, label, n)
            assert abs(entry["rms"] - r["rms"]) < 5e-3 and abs(entry["rms_k"] - r["rms_k"]) < 5e-4
    best = out = bf.fit_stages(*segs["Γ-X"], pk, stages=[("+ k scale", ("dE", "k0", "ks"))])["+ k scale"]["params"]
    assert abs(best["dE"] + 0.178) < 2e-3 and abs(best["k0"] + 0.019) < 1e-3 and abs(best["ks"] - 0.958) < 1e-3
