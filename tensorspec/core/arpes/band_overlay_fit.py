"""DFT band overlay on an ARPES cut with a free-knob fit to fitted peak positions (no Qt).

The knobs are a rigid energy shift ``dE``, a momentum origin ``k0``, a momentum scale ``ks``
and a bandwidth factor ``w``: a computed band ``E(k)`` is drawn at ``(ks*k + k0, w*E + dE)``.
Peaks are ``(k, E)`` points from the Peak-fit Explorer (MDC centres at their energies, EDC
centres at their momenta); the misfit of a peak is its distance to the nearest point of any
transformed band in the metric ``(SK, SE)`` (0.02 1/Å counts like 0.03 eV by default).

* :func:`segments_from_path` — the ``Γ-X`` / ``Γ-Y`` style pieces of a band-structure path,
  each as ``(k from the first node in 1/Å, E[n_band, n_k])``.
* :func:`peaks_from_peakfit_dataset` — the ``(k, E)`` points of a stored peak-fit product.
* :func:`fit_free_knobs` — coarse grid then robust least squares on the chosen knobs with 1σ
  errors from the Jacobian; :func:`fit_stages` runs the usual ladder of knob sets.
* :func:`curve_points` — the transformed band points (both signs of k and the repeated zone).
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

KNOBS = ("dE", "k0", "ks", "w")
DEFAULT_KNOBS = {"dE": 0.0, "k0": 0.0, "ks": 1.0, "w": 1.0}
BOUNDS_LO = {"dE": -0.4, "k0": -0.06, "ks": 0.75, "w": 0.75}
BOUNDS_HI = {"dE": 0.2, "k0": 0.06, "ks": 1.25, "w": 1.35}
COARSE_GRIDS = {
    "dE": np.arange(-0.30, 0.11, 0.02),
    "k0": [-0.02, 0.0, 0.02],
    "ks": [0.85, 0.95, 1.0, 1.1],
    "w": [0.9, 1.0, 1.15],
}
#: metric of the misfit: 0.02 1/Å in k counts like 0.03 eV in E
SK, SE = 0.02, 0.03
#: the usual ladder of knob sets, in the order they are reported
STAGES = [
    ("none", ()),
    ("E shift", ("dE",)),
    ("+ k origin", ("dE", "k0")),
    ("+ k scale", ("dE", "k0", "ks")),
    ("+ bandwidth", ("dE", "k0", "ks", "w")),
    ("bandwidth, no k scale", ("dE", "k0", "w")),
]


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------
def segments_from_path(k_dist, eigenvalues, node_pos, node_labels, *, k_factor: float = 1.0,
                       every: int = 1) -> dict:
    """Split a band-structure path at its nodes.

    ``k_dist[nk]`` is the path coordinate, ``eigenvalues[nk, nb]`` the bands (relative to
    E_F), ``node_pos`` the node coordinates on ``k_dist`` and ``node_labels`` their names.
    ``k_factor`` converts the path coordinate to 1/Å (``2π/alat`` for bands.x output).
    ``every=2`` keeps every second band (Kramers-degenerate spin-orbit runs).

    Returns ``{"A-B": (k_from_A[1/Å] >= 0, E[nb_kept, n]), ...}`` for every consecutive node
    pair, k measured from the node named Γ when one end is Γ (so both ``Γ-X`` and
    ``Y-Γ`` give k >= 0 away from Γ), otherwise from the first node.
    """
    k = np.asarray(k_dist, float)
    Eb = np.asarray(eigenvalues, float).T[::max(int(every), 1)]       # [nb, nk]
    node_pos = [float(p) for p in node_pos]
    node_labels = [str(l) for l in node_labels]
    if len(node_pos) != len(node_labels) or len(node_pos) < 2:
        raise ValueError("need at least two labelled nodes")
    out = {}
    for (pa, la), (pb, lb) in zip(zip(node_pos[:-1], node_labels[:-1]), zip(node_pos[1:], node_labels[1:])):
        sel = (k >= pa - 1e-9) & (k <= pb + 1e-9)
        if sel.sum() < 2:
            continue
        kk, EE = k[sel], Eb[:, sel]
        gamma_end = _is_gamma(lb) and not _is_gamma(la)
        if gamma_end:
            kk, EE = (pb - kk)[::-1], EE[:, ::-1]
            name = f"{lb}-{la}"
        else:
            kk = kk - pa
            name = f"{la}-{lb}"
        key = name
        n = 2
        while key in out:
            key = f"{name} ({n})"
            n += 1
        out[key] = (kk * float(k_factor), EE)
    return out


def _is_gamma(label: str) -> bool:
    return str(label).strip() in ("Γ", "G", "Gamma", "\\Gamma", "GAMMA")


def segments_from_band_structure(bs: dict, *, every: int = 1) -> dict:
    """:func:`segments_from_path` on a workspace band-structure dict (``k_dist``,
    ``eigenvalues``, ``node_pos`` / ``node_labels`` or ``node_idx`` / ``labels``, optional
    ``k_factor`` or ``alat`` with ``k_unit == "2pi/alat"``)."""
    k = np.asarray(bs["k_dist"], float)
    node_pos = bs.get("node_pos")
    labels = bs.get("node_labels") or bs.get("labels")
    if node_pos is None and bs.get("node_idx") is not None:
        node_pos = [k[int(i)] for i in bs["node_idx"]]
    if not node_pos or not labels:
        raise ValueError("this band structure carries no high-symmetry nodes")
    return segments_from_path(k, bs["eigenvalues"], node_pos, labels, k_factor=k_factor_of(bs), every=every)


def k_factor_of(bs: dict) -> float:
    """Path-coordinate -> 1/Å factor of a workspace band structure (1 when it is already 1/Å)."""
    if bs.get("k_factor"):
        return float(bs["k_factor"])
    if str(bs.get("k_unit", "")).replace(" ", "") in ("2pi/alat", "2π/alat") and bs.get("alat"):
        return 2 * np.pi / float(bs["alat"])
    return 1.0


def peaks_from_peakfit_dataset(ds, *, k_range=None, e_range=None, max_err=None, bands=None) -> dict:
    """``{"points": [n, 2] (k, E), "err": [n], "track": [n] str}`` of a peak-fit product.

    MDC fits give ``k = centre`` at ``E = position``; EDC fits ``E = centre`` at
    ``k = position``. Non-finite centres, centres whose error exceeds ``max_err`` and points
    outside ``k_range`` / ``e_range`` are dropped; ``bands`` restricts to band names.
    """
    direction = str(ds.attrs.get("direction", "mdc"))
    line_axis = str(ds.attrs["line_axis"])
    positions = np.asarray(ds.coords[line_axis].values, float)
    centres = np.asarray(ds["centre"].values, float)
    errs = np.asarray(ds["centre_err"].values, float) if "centre_err" in ds else np.full_like(centres, np.nan)
    names = [str(b) for b in ds.coords["band"].values]
    kind = str(ds.attrs.get("kind", direction))
    pts, errors, tracks = [], [], []
    for j, name in enumerate(names):
        if bands is not None and name not in bands:
            continue
        for i in range(positions.size):
            c = centres[i, j]
            if not np.isfinite(c):
                continue
            if max_err is not None and np.isfinite(errs[i, j]) and errs[i, j] > max_err:
                continue
            k, e = (c, positions[i]) if direction == "mdc" else (positions[i], c)
            if k_range is not None and not (k_range[0] <= k <= k_range[1]):
                continue
            if e_range is not None and not (e_range[0] <= e <= e_range[1]):
                continue
            pts.append((k, e))
            errors.append(errs[i, j])
            tracks.append(f"{kind}:{name}")
    return {"points": np.asarray(pts, float).reshape(-1, 2), "err": np.asarray(errors, float),
            "track": np.asarray(tracks, dtype=object)}


def merge_peaks(*peak_sets) -> dict:
    """Concatenate several :func:`peaks_from_peakfit_dataset` results."""
    sets = [p for p in peak_sets if p is not None and len(p["points"])]
    if not sets:
        return {"points": np.zeros((0, 2)), "err": np.zeros(0), "track": np.zeros(0, dtype=object)}
    return {k: np.concatenate([p[k] for p in sets]) for k in ("points", "err", "track")}


# ---------------------------------------------------------------------------
# the model
# ---------------------------------------------------------------------------
def curve_points(kk, EE, dE=0.0, k0=0.0, ks=1.0, w=1.0, *, e_window=(-1.8, 0.6), n: int = 600,
                 mirror: bool = True, repeat_zone: bool = True) -> np.ndarray:
    """Dense ``(k, E)`` points of all bands after the transformation, for ``±k`` and (with
    ``repeat_zone``) the bands folded back from the next zone (``G = 2 k_max``). Bands fully
    outside ``e_window`` before the transformation are left out."""
    kk = np.asarray(kk, float)
    EE = np.atleast_2d(np.asarray(EE, float))
    G = 2 * kk.max()
    kf = np.linspace(kk.min(), kk.max(), int(n))
    signs = [kf, -kf] if mirror else [kf]
    if repeat_zone:
        signs += [G - kf] + ([-(G - kf)] if mirror else [])
    pts = []
    for b in EE:
        if b.max() < e_window[0] or b.min() > e_window[1]:
            continue
        e = np.interp(kf, kk, b) * w + dE
        for kx in signs:
            pts.append(np.column_stack([ks * kx + k0, e]))
    if not pts:
        return np.zeros((0, 2))
    return np.vstack(pts)


def band_curves(kk, EE, params: dict | None = None, *, e_window=(-1.8, 0.6), mirror: bool = True,
                repeat_zone: bool = True) -> list:
    """``[(k, E, is_repeated_zone)]`` per band and sign, for drawing (no densification)."""
    p = dict(DEFAULT_KNOBS, **(params or {}))
    kk = np.asarray(kk, float)
    EE = np.atleast_2d(np.asarray(EE, float))
    G = 2 * kk.max()
    out = []
    for b in EE:
        if b.max() < e_window[0] or b.min() > e_window[1]:
            continue
        e = p["w"] * b + p["dE"]
        for kx in ([kk, -kk] if mirror else [kk]):
            out.append((p["ks"] * kx + p["k0"], e, False))
        if repeat_zone:
            for kx in ([G - kk, -(G - kk)] if mirror else [G - kk]):
                out.append((p["ks"] * kx + p["k0"], e, True))
    return out


def residuals(params, kk, EE, pk, *, sk: float = SK, se: float = SE, **curve_kw):
    """``(distance[n] in metric units, nearest band point[n, 2])`` for peaks ``pk[n, 2]``."""
    p = [params[n] for n in KNOBS] if isinstance(params, dict) else list(params)
    pts = curve_points(kk, EE, *p, **curve_kw)
    if not len(pts):
        return np.full(len(pk), np.inf), np.full((len(pk), 2), np.nan)
    tree = cKDTree(pts / [sk, se])
    dist, idx = tree.query(np.asarray(pk, float) / [sk, se])
    return dist, pts[idx]


def fit_free_knobs(kk, EE, pk, free, *, sk: float = SK, se: float = SE, bounds_lo=None, bounds_hi=None,
                   grids=None, start=None, f_scale: float = 1.5, **curve_kw) -> tuple[dict, dict]:
    """Fit the knobs named in ``free`` (others stay at ``start`` / defaults).

    A coarse grid over the free knobs picks the start of a bounded ``soft_l1`` least-squares
    refinement. Returns ``(params, errors)`` with 1σ errors from the Jacobian scaled by the
    residual variance (NaN when singular).
    """
    free = [n for n in KNOBS if n in set(free)]
    base = dict(DEFAULT_KNOBS, **(start or {}))
    if not free:
        return base, {}
    lo = dict(BOUNDS_LO, **(bounds_lo or {}))
    hi = dict(BOUNDS_HI, **(bounds_hi or {}))
    grids = dict(COARSE_GRIDS, **(grids or {}))
    pk = np.asarray(pk, float).reshape(-1, 2)
    if not len(pk):
        raise ValueError("no peaks to fit")

    def cost_of(p):
        return float(np.sum(np.minimum(residuals(p, kk, EE, pk, sk=sk, se=se, **curve_kw)[0], 3.0) ** 2))

    best = None
    for combo in itertools.product(*[np.clip(np.asarray(grids[n], float), lo[n], hi[n]) for n in free]):
        p = dict(base)
        p.update(dict(zip(free, (float(c) for c in combo))))
        c = cost_of(p)
        if best is None or c < best[0]:
            best = (c, p)
    p = best[1]

    def f(x):
        q = dict(p)
        q.update(dict(zip(free, x)))
        return residuals(q, kk, EE, pk, sk=sk, se=se, **curve_kw)[0]

    x0 = np.clip([p[n] for n in free], [lo[n] for n in free], [hi[n] for n in free])
    r = least_squares(f, x0, bounds=([lo[n] for n in free], [hi[n] for n in free]),
                      loss="soft_l1", f_scale=f_scale, diff_step=1e-3)
    p.update(dict(zip(free, (float(v) for v in r.x))))
    res = f(r.x)
    dof = max(len(res) - len(free), 1)
    try:
        cov = np.linalg.inv(r.jac.T @ r.jac) * float(np.sum(res ** 2)) / dof
        err = dict(zip(free, (float(v) for v in np.sqrt(np.diag(cov)))))
    except Exception:
        err = {n: float("nan") for n in free}
    return p, err


def stage_report(kk, EE, pk, params, *, sk: float = SK, se: float = SE, **curve_kw) -> dict:
    """``rms`` (metric units), ``rms_k`` (1/Å), ``rms_E`` (eV), ``n`` and per-peak residuals
    ``dk`` / ``dE`` of ``params`` against ``pk``."""
    pk = np.asarray(pk, float).reshape(-1, 2)
    dist, near = residuals(params, kk, EE, pk, sk=sk, se=se, **curve_kw)
    dk, dE = pk[:, 0] - near[:, 0], pk[:, 1] - near[:, 1]
    return {"rms": float(np.sqrt(np.mean(dist ** 2))), "rms_k": float(np.sqrt(np.mean(dk ** 2))),
            "rms_E": float(np.sqrt(np.mean(dE ** 2))), "n": int(len(pk)), "dk": dk, "dE": dE, "dist": dist}


def fit_stages(kk, EE, pk, *, stages=None, sk: float = SK, se: float = SE, **fit_kw) -> dict:
    """Run every ``(label, free knobs)`` stage (default :data:`STAGES`) and report
    ``{label: {"free", "params", "errors", "rms", "rms_k", "rms_E", "n"}}``."""
    out = {}
    curve_kw = {k: v for k, v in fit_kw.items() if k in ("e_window", "n", "mirror", "repeat_zone")}
    for label, free in (stages or STAGES):
        if free:
            params, errors = fit_free_knobs(kk, EE, pk, free, sk=sk, se=se, **fit_kw)
        else:
            params, errors = dict(DEFAULT_KNOBS), {}
        rep = stage_report(kk, EE, pk, params, sk=sk, se=se, **curve_kw)
        out[label] = {"free": list(free), "params": params, "errors": errors,
                      "rms": rep["rms"], "rms_k": rep["rms_k"], "rms_E": rep["rms_E"], "n": rep["n"]}
    return out


def describe_stage(label: str, entry: dict) -> str:
    p, err = entry["params"], entry.get("errors", {})
    knobs = "  ".join(f"{n}={p[n]:+.3f}" + (f"±{err[n]:.3f}" if n in err and np.isfinite(err[n]) else "") for n in KNOBS)
    return (f"{label:22s} rms {entry['rms']:5.2f} (k {1e3 * entry['rms_k']:5.1f} m/Å, "
            f"E {1e3 * entry['rms_E']:5.1f} meV)   {knobs}")


# ---------------------------------------------------------------------------
# workspace product
# ---------------------------------------------------------------------------
OVERLAY_KIND = "dft_overlay_fit"


def overlay_fit_dataset(stages_out: dict, *, peaks=None, attrs: dict | None = None):
    """An ``xarray.Dataset`` of :func:`fit_stages` output for ``/analysis/<node>``: ``params``
    and ``errors`` on ``(stage, knob)``, ``rms`` / ``rms_k`` / ``rms_E`` / ``n`` per stage, the
    fitted peaks on ``(peak, coord)`` and ``attrs`` (band structure, segment, k factor, …)."""
    import json

    import xarray as xr

    labels = list(stages_out)
    P = np.array([[stages_out[s]["params"][n] for n in KNOBS] for s in labels], float)
    Err = np.array([[stages_out[s].get("errors", {}).get(n, np.nan) for n in KNOBS] for s in labels], float)
    data = {
        "params": (("stage", "knob"), P),
        "errors": (("stage", "knob"), Err),
        "rms": (("stage",), np.array([stages_out[s]["rms"] for s in labels], float), {"units": "metric"}),
        "rms_k": (("stage",), np.array([stages_out[s]["rms_k"] for s in labels], float), {"units": "1/Å"}),
        "rms_E": (("stage",), np.array([stages_out[s]["rms_E"] for s in labels], float), {"units": "eV"}),
        "n_peaks": (("stage",), np.array([stages_out[s]["n"] for s in labels], int)),
    }
    coords = {"stage": np.array(labels, dtype=object), "knob": np.array(KNOBS, dtype=object)}
    if peaks is not None and len(peaks.get("points", [])):
        pts = np.asarray(peaks["points"], float)
        data["peaks"] = (("peak", "coord"), pts)
        data["peak_track"] = (("peak",), np.asarray(peaks.get("track", [""] * len(pts)), dtype=object))
        coords["coord"] = np.array(["k", "E"], dtype=object)
    out_attrs = {"kind": OVERLAY_KIND, "free": json.dumps({s: stages_out[s]["free"] for s in labels})}
    for k, v in (attrs or {}).items():
        out_attrs[k] = v if isinstance(v, (str, int, float)) else json.dumps(v, default=float)
    return xr.Dataset(data, coords=coords, attrs=out_attrs)
