"""Part 6: dichroism of measured cuts — synthetic checks and the monolayer WTe2 reference
numbers (cd_arrays_test.py) when the extracted arrays are present."""
import os

import numpy as np
import pytest

from tensorspec.core.arpes import dichroism as dc
from tensorspec.core.data_models import TensorData

#: folder of the monolayer WTe2 reference analysis (data/ML_WTe2_CD.npz); unset -> the test is skipped
REF_DIR = os.environ.get("TENSORSPEC_WTE2_REF_DIR", "")
ML_NPZ = os.path.join(REF_DIR, "data", "ML_WTe2_CD.npz") if REF_DIR else ""


def _synthetic(s_true=1.15, k0_true=0.02, noise=0.0, seed=0):
    """CP and CM whose CP - s_true*CM is purely odd about k0_true: SUM even, CD odd."""
    k = np.linspace(-0.6, 0.7, 261)
    E = np.linspace(-1.2, 0.1, 131)
    K, EE = np.meshgrid(k - k0_true, E)
    band = np.exp(-((EE + 0.4 - 0.8 * K ** 2) / 0.05) ** 2)       # even in k
    odd = band * np.tanh(K / 0.1)                                   # odd in k
    cp_s = 0.5 * (band + 0.6 * odd) + 0.05                          # "CP" with CD_s = CP - s CM = 0.6*odd*band
    cm_s = cp_s - 0.6 * odd
    cm = cm_s / s_true                                              # the measured CM is weaker by 1/s
    rng = np.random.default_rng(seed)
    return E, k, cp_s + noise * rng.normal(size=cp_s.shape), cm + noise * rng.normal(size=cm.shape)


def test_layout_helpers_and_parts():
    E = np.linspace(-1, 0, 11)
    k = np.linspace(-0.5, 0.5, 21)
    img = np.outer(E, k)                                             # [E, k]
    t_ek = TensorData(img, [E, k], ["Energy", "k"], ["eV", "1/A"], "x", {})
    t_ke = TensorData(img.T, [k, E], ["kx", "Energy"], ["1/A", "eV"], "x", {})
    for t in (t_ek, t_ke):
        E2, k2, a = dc.energy_k_arrays(t)
        assert np.allclose(E2, E) and np.allclose(k2, k) and np.allclose(a, img)
    E_desc, a_desc = dc.ascending_energy(E[::-1], img[::-1])
    assert np.allclose(E_desc, E) and np.allclose(a_desc, img)
    kk = dc.symmetric_grid(k, k0=0.1)
    assert kk[0] == -kk[-1] and abs(kk[len(kk) // 2]) < 1e-12 and kk[-1] <= 0.4 + 1e-9
    o, e = dc.odd_even(img)
    assert np.allclose(o + e, img) and np.allclose(o, -o[:, ::-1]) and np.allclose(e, e[:, ::-1])
    assert abs(dc.even_fraction(img)) < 1e-12 and abs(dc.odd_fraction(img) - 1) < 1e-12   # E*k is odd in k
    cp, cm = dc.split_cp_cm(img, 3 * np.abs(img) + 1)
    assert np.allclose(cp - cm, img) and np.allclose(cp + cm, 3 * np.abs(img) + 1)


def test_helicity_scale_and_k0_recovered_on_synthetic_cut():
    E, k, cp, cm = _synthetic(s_true=1.15, k0_true=0.02)
    fit = dc.fit_helicity_scale(cp, cm, k, k0=0.02, s_range=(0.9, 1.4), step=0.005)
    assert abs(fit["s"] - 1.15) < 0.006 and fit["even_fraction"] < 1e-3
    scan = dc.scan_k0(cp - 1.15 * cm, k, part="even", k0_range=(-0.06, 0.06), step=0.004)
    assert abs(scan["k0"] - 0.02) < 0.003
    sum_scan = dc.scan_k0(cp + cm, k, part="odd", k0_range=(-0.06, 0.06), step=0.004)
    assert abs(sum_scan["k0"] - 0.02) < 0.003
    res = dc.analyze_dichroism(E, k, cp=cp, cm=cm, e_window=(-1.0, 0.05), k0=None, s_range=(0.9, 1.4))
    assert abs(res.s - 1.15) < 0.006 and abs(res.k0 - 0.02) < 0.003
    assert res.even_fraction < 1e-3 < res.even_fraction_raw
    assert res.cd.shape == (res.E.size, res.kk.size) and np.allclose(res.odd + res.even, res.cd)
    assert np.isfinite(res.D).any() and np.nanmax(np.abs(res.D)) <= 1.0 + 1e-9
    assert "upper" in res.lobes and {"k<0", "k>0"} <= set(res.lobes["upper"])
    assert res.lobes["upper"]["k<0"]["CD"] * res.lobes["upper"]["k>0"]["CD"] < 0      # opposite lobes
    assert "helicity scale" in res.summary()
    # CD / SUM inputs give the same answer
    res2 = dc.analyze_dichroism(E, k, cd=cp - cm, sm=cp + cm, e_window=(-1.0, 0.05), k0=0.02, s_range=(0.9, 1.4))
    assert abs(res2.s - res.s) < 1e-9


def test_fixed_scale_and_errors():
    E, k, cp, cm = _synthetic()
    res = dc.analyze_dichroism(E, k, cp=cp, cm=cm, s=1.0, k0=0.0)
    assert res.s == 1.0 and res.k0 == 0.0
    with pytest.raises(ValueError):
        dc.analyze_dichroism(E, k, cp=cp)
    with pytest.raises(ValueError):
        dc.analyze_dichroism(E, k, cp=cp, cm=cm, e_window=(5, 6))


@pytest.mark.skipif(not (ML_NPZ and os.path.isfile(ML_NPZ)), reason="TENSORSPEC_WTE2_REF_DIR not set / CD arrays not present")
def test_monolayer_wte2_reference_numbers():
    z = np.load(ML_NPZ)
    res = dc.analyze_dichroism(z["E"], z["k"], cd=z["dichroic"], sm=z["sumCPCM"], smooth_px=4, kmax=0.70, nk=281,
                               e_window=(-1.0, 0.03), k0=0.0)
    assert abs(res.s - 1.185) < 1e-9                       # helicity_scale_s_minimizing_even
    assert abs(res.even_fraction - 0.1953) < 5e-4          # even_fraction_CD_after_scale
    assert abs(res.even_fraction_raw - 0.4773) < 5e-4      # even fraction at 4 px smoothing, s = 1
    assert abs(res.details["s_background"] - 1.183) < 1e-3
    assert abs(res.details["sum_k0"] - 0.06) < 1e-9 and abs(res.details["sum_odd_fraction"] - 0.00598) < 2e-4
    up, lo = res.lobes["upper"], res.lobes["lower"]
    assert (up["k<0"]["k"], up["k<0"]["E"]) == pytest.approx((-0.08, -0.065), abs=1e-3) and abs(up["k<0"]["D"] - 0.876) < 2e-3
    assert (up["k>0"]["k"], up["k>0"]["E"]) == pytest.approx((0.14, -0.074), abs=1e-3) and abs(up["k>0"]["D"] + 0.931) < 2e-3
    assert abs(lo["k<0"]["D"] + 0.428) < 2e-3 and abs(lo["k>0"]["D"] - 0.392) < 2e-3
    assert abs(np.nanmax(res.D) - 0.904) < 2e-3 and abs(np.nanmin(res.D) + 0.97) < 2e-3
    scanned = dc.analyze_dichroism(z["E"], z["k"], cd=z["dichroic"], sm=z["sumCPCM"], smooth_px=4, kmax=0.70, nk=281, k0=None)
    assert abs(scanned.k0 - 0.02) < 1e-9                   # after_scale_best_k0
