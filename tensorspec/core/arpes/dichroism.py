"""Circular dichroism of measured ARPES cuts (no Qt, no plotting).

Inputs are two 2-D maps on the same ``(E, k)`` grid: either the two helicities
``CP`` / ``CM`` or the already formed ``CD = CP - CM`` and ``SUM = CP + CM``. Everything is
resampled onto a k grid symmetric about a chosen origin ``k0`` so odd and even parts about
``k0`` are plain array reflections.

* :func:`fit_helicity_scale` — the one-parameter helicity normalization ``s`` of
  ``CD_s = CP - s*CM`` that minimizes the even part of the dichroism (a mirror-symmetric
  cut has a purely odd CD; a residual even part is mostly a helicity intensity mismatch).
* :func:`scan_k0` — the origin that minimizes the even part of CD (or the odd part of SUM).
* :func:`odd_even` / :func:`even_fraction` — the split and its figure of merit.
* :func:`normalized_asymmetry` / :func:`lobe_asymmetries` — ``D = CD / SUM`` where there is
  intensity, and the strongest lobe on each side of ``k0`` in energy windows.
* :func:`analyze_dichroism` — the whole chain with a :class:`DichroismResult`.

All maps are ``[n_E, n_k]`` (rows = energies); :func:`energy_k_arrays` brings a 2-D
:class:`~tensorspec.core.data_models.TensorData` into that layout from either axis order.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter


# ---------------------------------------------------------------------------
# layout helpers
# ---------------------------------------------------------------------------
def energy_k_arrays(tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(E, k, image[E, k])`` of a 2-D TensorData whatever its axis order: the energy axis is
    the one whose label contains "energy" (axis 1 when neither / both do)."""
    value = np.asarray(tensor.value, dtype=float)
    if value.ndim != 2:
        raise ValueError("dichroism needs 2-D (E, k) cuts")
    labels = [str(lab).casefold() for lab in tensor.labels]
    energy_first = "energy" in labels[0] and "energy" not in labels[1]
    if energy_first:
        return np.asarray(tensor.axes[0], float), np.asarray(tensor.axes[1], float), value
    return np.asarray(tensor.axes[1], float), np.asarray(tensor.axes[0], float), value.T


def ascending_energy(E, *maps):
    """Flip everything so ``E`` increases with the row index."""
    E = np.asarray(E, float)
    if E.size > 1 and E[0] > E[-1]:
        return (E[::-1],) + tuple(np.asarray(m, float)[::-1] for m in maps)
    return (E,) + tuple(np.asarray(m, float) for m in maps)


def symmetric_grid(k, *, k0: float = 0.0, kmax: float | None = None, nk: int | None = None) -> np.ndarray:
    """A k grid symmetric about 0 (relative to ``k0``) that stays inside the measured range."""
    k = np.asarray(k, float)
    reach = min(k0 - k.min(), k.max() - k0)
    if kmax is None or kmax <= 0 or kmax > reach:
        kmax = reach
    if nk is None:
        dk = float(np.median(np.abs(np.diff(k)))) or 1e-3
        nk = int(round(2 * kmax / dk)) + 1
    nk = max(int(nk) | 1, 3)                      # odd so that k = 0 is a grid point
    return np.linspace(-kmax, kmax, nk)


def regrid(a, k, kk, *, k0: float = 0.0) -> np.ndarray:
    """Resample ``a[E, k]`` onto ``kk`` measured from ``k0`` (NaN outside the data)."""
    f = interp1d(np.asarray(k, float) - k0, np.asarray(a, float), axis=1, bounds_error=False, fill_value=np.nan)
    return f(np.asarray(kk, float))


# ---------------------------------------------------------------------------
# symmetry parts
# ---------------------------------------------------------------------------
def odd_even(a) -> tuple[np.ndarray, np.ndarray]:
    """``(odd, even)`` parts of ``a[E, k]`` about the central column of a symmetric k grid."""
    a = np.asarray(a, float)
    r = a[:, ::-1]
    return (a - r) / 2, (a + r) / 2


def _frac(num, den) -> float:
    d = float(np.nansum(np.asarray(den, float) ** 2))
    return float(np.nansum(np.asarray(num, float) ** 2) / d) if d > 0 else float("nan")


def even_fraction(a) -> float:
    """Share of the power of ``a`` in its even part (0 for a purely odd map)."""
    return _frac(odd_even(a)[1], a)


def odd_fraction(a) -> float:
    return _frac(odd_even(a)[0], a)


def split_cp_cm(cd, sm) -> tuple[np.ndarray, np.ndarray]:
    """``CP = (SUM + CD) / 2``, ``CM = (SUM - CD) / 2``."""
    cd = np.asarray(cd, float)
    sm = np.asarray(sm, float)
    return (sm + cd) / 2, (sm - cd) / 2


# ---------------------------------------------------------------------------
# fits and scans
# ---------------------------------------------------------------------------
def fit_helicity_scale(cp, cm, k, *, k0: float = 0.0, kk=None, s_range=(0.8, 1.2), step: float = 0.005) -> dict:
    """Helicity scale ``s`` of ``CP - s*CM`` minimizing the even fraction (grid search).

    Returns ``{"s", "even_fraction", "scan_s", "scan_even"}``; ``cp`` / ``cm`` are ``[E, k]``
    maps (already windowed in energy) on the measured ``k``.
    """
    if kk is None:
        kk = symmetric_grid(k, k0=k0)
    CP = regrid(cp, k, kk, k0=k0)
    CM = regrid(cm, k, kk, k0=k0)
    grid = np.arange(float(s_range[0]), float(s_range[1]) + step / 2, step)
    ev = np.array([even_fraction(CP - s * CM) for s in grid])
    i = int(np.nanargmin(ev))
    return {"s": float(grid[i]), "even_fraction": float(ev[i]), "scan_s": grid, "scan_even": ev}


def scan_k0(a, k, *, part: str = "even", k0_range=(-0.06, 0.06), step: float = 0.004, kmax=None) -> dict:
    """Origin ``k0`` minimizing the ``part`` ("even" of CD or "odd" of SUM) fraction of ``a``.

    The symmetric grid is rebuilt for every trial origin so the comparison is fair.
    """
    grid = np.arange(float(k0_range[0]), float(k0_range[1]) + step / 2, step)
    fn = even_fraction if part == "even" else odd_fraction
    vals = []
    for k0 in grid:
        kk = symmetric_grid(k, k0=float(k0), kmax=kmax)
        vals.append(fn(regrid(a, k, kk, k0=float(k0))))
    vals = np.asarray(vals, float)
    i = int(np.nanargmin(vals))
    return {"k0": float(grid[i]), "fraction": float(vals[i]), "scan_k0": grid, "scan_fraction": vals}


def background_scale(cp, cm, E, k, *, window=(-1.6, -1.2), k0: float = 0.0, kk=None) -> float:
    """``s`` from a featureless deep-binding-energy window: ``sum(CP) / sum(CM)`` there."""
    E = np.asarray(E, float)
    m = (E > window[0]) & (E < window[1])
    if not m.any():
        return float("nan")
    if kk is None:
        kk = symmetric_grid(k, k0=k0)
    num = np.nansum(regrid(np.asarray(cp, float)[m], k, kk, k0=k0))
    den = np.nansum(regrid(np.asarray(cm, float)[m], k, kk, k0=k0))
    return float(num / den) if den else float("nan")


def normalized_asymmetry(cd, sm, *, threshold: float = 0.15) -> np.ndarray:
    """``D = CD / SUM`` where ``SUM`` exceeds ``threshold`` of its maximum, NaN elsewhere."""
    sm = np.asarray(sm, float)
    cd = np.asarray(cd, float)
    cut = threshold * np.nanmax(sm)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sm > cut, cd / sm, np.nan)


DEFAULT_LOBE_WINDOWS = {"upper": (-0.25, 0.0), "lower": (-0.75, -0.35)}


def lobe_asymmetries(cd, sm, kk, E, *, windows: dict | None = None) -> dict:
    """The strongest |CD| lobe for ``k < 0`` and ``k > 0`` in each energy window:
    ``{name: {"k<0": {k, E, CD, D}, "k>0": {...}}}`` with ``D = CD / SUM`` at the lobe."""
    windows = windows or DEFAULT_LOBE_WINDOWS
    cd = np.asarray(cd, float)
    sm = np.asarray(sm, float)
    kk = np.asarray(kk, float)
    E = np.asarray(E, float)
    out = {}
    for name, (e0, e1) in windows.items():
        m = (E > e0) & (E < e1)
        if not m.any():
            continue
        sub = cd[m]
        ssub = sm[m]
        Ew = E[m]
        entry = {}
        for side, mask in (("k<0", kk < 0), ("k>0", kk > 0)):
            weighted = np.abs(np.nan_to_num(sub)) * mask
            if not np.any(weighted > 0):
                continue
            j = np.unravel_index(int(np.argmax(weighted)), sub.shape)
            s_here = ssub[j]
            entry[side] = {
                "k": float(kk[j[1]]), "E": float(Ew[j[0]]), "CD": float(sub[j]),
                "D": float(sub[j] / s_here) if np.isfinite(s_here) and s_here else float("nan"),
            }
        out[name] = entry
    return out


# ---------------------------------------------------------------------------
# the whole chain
# ---------------------------------------------------------------------------
@dataclass
class DichroismResult:
    """Everything :func:`analyze_dichroism` produces, on the symmetric grid ``kk`` (relative
    to ``k0``) and the energy window ``E``."""

    kk: np.ndarray
    E: np.ndarray
    cd: np.ndarray                      # CP - s CM
    sm: np.ndarray                      # CP + CM
    odd: np.ndarray
    even: np.ndarray
    D: np.ndarray                       # CD / SUM where there is intensity
    s: float
    k0: float
    even_fraction_raw: float            # of CP - CM at the chosen k0, before the scale
    even_fraction: float                # of CP - s CM
    lobes: dict = field(default_factory=dict)
    details: dict = field(default_factory=dict)

    def summary(self) -> str:
        lines = [
            f"helicity scale s = {self.s:.3f}  (even fraction {self.even_fraction_raw:.3f} -> {self.even_fraction:.3f})",
            f"k origin k0 = {self.k0:+.3f} 1/Å",
        ]
        bg = self.details.get("s_background")
        if bg is not None and np.isfinite(bg):
            lines.append(f"s from the background window = {bg:.3f}")
        if "sum_k0" in self.details:
            lines.append(f"SUM is most even about k0 = {self.details['sum_k0']:+.3f} (odd fraction {self.details['sum_odd_fraction']:.4f})")
        for name, sides in self.lobes.items():
            parts = [f"{side}: k={v['k']:+.3f}, E={v['E']:+.3f}, D={v['D']:+.3f}" for side, v in sides.items()]
            lines.append(f"{name} lobes  " + " | ".join(parts))
        return "\n".join(lines)


def analyze_dichroism(
    E, k, *, cp=None, cm=None, cd=None, sm=None,
    e_window=(-1.0, 0.03), kmax: float | None = None, nk: int | None = None, smooth_px: float = 0.0,
    k0: float | None = 0.0, k0_range=(-0.06, 0.06), k0_step: float = 0.004,
    fit_scale: bool = True, s: float | None = None, s_range=(0.8, 1.2), s_step: float = 0.005,
    background_window=(-1.6, -1.2), threshold: float = 0.15, lobe_windows: dict | None = None,
) -> DichroismResult:
    """Dichroism analysis of one cut.

    Give either ``cp`` and ``cm`` or ``cd`` and ``sm`` (``[E, k]`` maps on ``E``, ``k``).
    ``k0=None`` scans the origin for the most odd CD (after a first scale fit); ``s=None``
    with ``fit_scale`` fits the helicity scale, otherwise ``s`` (default 1) is used as given.
    ``smooth_px`` Gaussian-smooths both helicities before everything else.
    """
    if cp is None or cm is None:
        if cd is None or sm is None:
            raise ValueError("give cp and cm, or cd and sm")
        cp, cm = split_cp_cm(np.nan_to_num(cd), np.nan_to_num(sm))
    E, cp, cm = ascending_energy(E, np.nan_to_num(cp), np.nan_to_num(cm))
    k = np.asarray(k, float)
    if smooth_px and smooth_px > 0:
        cp = gaussian_filter(cp, smooth_px)
        cm = gaussian_filter(cm, smooth_px)
    w = (E > e_window[0]) & (E < e_window[1])
    if not w.any():
        raise ValueError("the energy window holds no data")
    Ew = E[w]
    cpw, cmw = cp[w], cm[w]
    details: dict = {}

    origin = 0.0 if k0 is None else float(k0)
    scale = 1.0 if s is None else float(s)
    if s is None and fit_scale:
        scale = fit_helicity_scale(cpw, cmw, k, k0=origin, s_range=s_range, step=s_step)["s"]
    if k0 is None:
        scan = scan_k0(cpw - scale * cmw, k, part="even", k0_range=k0_range, step=k0_step, kmax=kmax)
        origin = scan["k0"]
        details["k0_scan"] = {"k0": scan["scan_k0"], "even_fraction": scan["scan_fraction"]}
        if s is None and fit_scale:            # refit the scale about the new origin
            scale = fit_helicity_scale(cpw, cmw, k, k0=origin, s_range=s_range, step=s_step)["s"]
    kk = symmetric_grid(k, k0=origin, kmax=kmax, nk=nk)
    CP = regrid(cpw, k, kk, k0=origin)
    CM = regrid(cmw, k, kk, k0=origin)
    C = CP - scale * CM
    S = CP + CM
    o, e = odd_even(C)
    sum_scan = scan_k0(cp[w] + cm[w], k, part="odd", k0_range=k0_range, step=k0_step, kmax=kmax)
    details["sum_k0"] = sum_scan["k0"]
    details["sum_odd_fraction"] = sum_scan["fraction"]
    details["s_background"] = background_scale(cp, cm, E, k, window=background_window, k0=origin, kk=kk)
    details["e_window"] = tuple(float(x) for x in e_window)
    details["smooth_px"] = float(smooth_px)
    return DichroismResult(
        kk=kk, E=Ew, cd=C, sm=S, odd=o, even=e, D=normalized_asymmetry(C, S, threshold=threshold),
        s=float(scale), k0=float(origin), even_fraction_raw=even_fraction(CP - CM), even_fraction=even_fraction(C),
        lobes=lobe_asymmetries(C, S, kk, Ew, windows=lobe_windows), details=details,
    )
