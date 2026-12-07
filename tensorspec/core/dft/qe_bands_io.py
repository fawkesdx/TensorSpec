"""Parsers for the Quantum ESPRESSO band-structure chain (no Qt, no plotting).

* :func:`parse_bands_gnu`      ``bands.x`` ``<filband>.gnu`` -> k (1/alat units as written), E[nk, nb]
* :func:`parse_bands_dat`      ``bands.x`` ``<filband>`` (also ``<filband>.3`` written by ``lsigma(3)``)
* :func:`parse_scf_fermi`      ``the Fermi energy is`` from scf.out / nscf.out text
* :func:`parse_magnetization`  total / absolute magnetization and per-site moments from pw.x output
* :func:`parse_projwfc_states` the ``state #`` table of projwfc.out (atom, species, wfc, l, j, m_j / m)
* :func:`stream_atomic_proj`   streaming reader of ``atomic_proj.xml(.gz)`` (0.2-2 GB files)
* :func:`parse_projwfc_filproj`  ``filproj`` text written by projwfc.x (weights |<phi|psi>|^2)
* :func:`group_weights`        fat-band weights by element / l / atom / layer
* :func:`job_done`             restart helper: ``JOB DONE`` in a pw.x / post-processing output
"""
from __future__ import annotations

import gzip
import os
import re
from typing import Callable, Iterable, Sequence

import numpy as np

RY_TO_EV = 13.605693123


def _open_text(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rt")
    return open(path, "r", errors="ignore")


def job_done(path: str) -> bool:
    """True when ``path`` exists and contains ``JOB DONE`` (pw.x / bands.x / projwfc.x)."""
    if not os.path.isfile(path):
        return False
    with _open_text(path) as f:
        for line in f:
            if "JOB DONE" in line:
                return True
    return False


# ----------------------------------------------------------------------------- bands.x
def parse_bands_gnu(path: str) -> tuple[np.ndarray, np.ndarray]:
    """``<filband>.gnu``: blocks of ``k  E`` separated where k restarts at the first value.

    Returns ``k[nk]`` (bands.x units: 2pi/alat along the path) and ``E[nk, nbnd]`` in eV.
    """
    raw = np.loadtxt(path)
    if raw.ndim != 2 or raw.shape[1] < 2:
        raise ValueError(f"Unexpected .gnu layout in {path}")
    k_all = raw[:, 0]
    starts = np.where(np.diff(k_all) < 0)[0] + 1
    blocks = np.split(raw, starts)
    nk = len(blocks[0])
    if any(len(b) != nk for b in blocks):
        raise ValueError("Band blocks in .gnu file have different lengths")
    k = blocks[0][:, 0].copy()
    e = np.array([b[:, 1] for b in blocks]).T  # [nk, nbnd]
    return k, e


def parse_bands_dat(path: str) -> tuple[np.ndarray, np.ndarray]:
    """``bands.x`` ``filband`` (and ``filband.3`` from ``lsigma``): header ``&plot nbnd=, nks=``,
    then per k-point one coordinate line and the values in rows of 10.

    Returns ``kpts[nks, 3]`` (cartesian, 2pi/alat) and ``values[nks, nbnd]``.
    """
    with _open_text(path) as f:
        text = f.read()
    m = re.search(r"&plot\s+nbnd\s*=\s*(\d+)\s*,\s*nks\s*=\s*(\d+)", text)
    if not m:
        raise ValueError(f"No '&plot nbnd=..., nks=...' header in {path}")
    nbnd, nks = int(m.group(1)), int(m.group(2))
    body = text[m.end():].replace("/", " ")
    nums = np.array(body.split(), dtype=float)
    per_k = 3 + nbnd
    if nums.size < nks * per_k:
        raise ValueError(f"{path}: expected {nks * per_k} numbers, found {nums.size}")
    arr = nums[: nks * per_k].reshape(nks, per_k)
    return arr[:, :3].copy(), arr[:, 3:].copy()


def kpath_distance(kpts: np.ndarray) -> np.ndarray:
    """Cumulative |dk| along a list of k-points (same units as the input)."""
    kpts = np.asarray(kpts, dtype=float)
    if len(kpts) == 0:
        return np.zeros(0)
    d = np.linalg.norm(np.diff(kpts, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(d)])


# ----------------------------------------------------------------------------- scf.out
def parse_scf_fermi(text: str) -> float | None:
    """Last ``the Fermi energy is X ev`` in a pw.x output (None when absent)."""
    found = re.findall(r"the Fermi energy is\s+([-\d.]+)\s*ev", text)
    if found:
        return float(found[-1])
    found = re.findall(r"highest occupied(?:, lowest unoccupied)? level[^:]*:\s+([-\d.]+)", text)
    return float(found[-1]) if found else None


def parse_magnetization(text: str) -> dict:
    """Magnetic readout of a pw.x run.

    Returns ``{"total": float|None, "absolute": float|None, "sites": [{"atom", "charge",
    "magn"}]}``. ``total`` / ``absolute`` are the last printed values (Bohr mag/cell);
    noncollinear runs print three components for ``total`` (returned as a list).
    ``sites`` comes from the last ``Magnetic moment per site`` block (``magn=`` scalar or
    three components).
    """
    out: dict = {"total": None, "absolute": None, "sites": []}
    tot = re.findall(r"total magnetization\s*=\s*([-\d.\s]+?)\s*Bohr mag/cell", text)
    if tot:
        vals = [float(x) for x in tot[-1].split()]
        out["total"] = vals[0] if len(vals) == 1 else vals
    ab = re.findall(r"absolute magnetization\s*=\s*([-\d.]+)\s*Bohr mag/cell", text)
    if ab:
        out["absolute"] = float(ab[-1])
    blocks = re.findall(
        r"Magnetic moment per site[^\n]*\n((?:\s*atom[^\n]*\n)+)", text
    )
    if blocks:
        sites = []
        for line in blocks[-1].strip().splitlines():
            m = re.search(r"atom:\s*(\d+)\s+charge:\s*([-\d.]+)\s+magn:\s*([-\d.\s]+?)\s*(?:constr|$)", line.strip())
            if not m:
                continue
            magn = [float(x) for x in m.group(3).split()]
            sites.append(
                {
                    "atom": int(m.group(1)),
                    "charge": float(m.group(2)),
                    "magn": magn[0] if len(magn) == 1 else magn,
                }
            )
        out["sites"] = sites
    return out


def magnetization_summary(mag: dict) -> str:
    """Human-readable lines for :func:`parse_magnetization` output."""
    if mag.get("total") is None and not mag.get("sites"):
        return "No magnetization printed (non-magnetic run)."
    lines = []
    tot = mag.get("total")
    if isinstance(tot, list):
        lines.append("total magnetization = (" + ", ".join(f"{v:.3f}" for v in tot) + ") μB/cell")
    elif tot is not None:
        lines.append(f"total magnetization = {tot:.3f} μB/cell")
    if mag.get("absolute") is not None:
        lines.append(f"absolute magnetization = {mag['absolute']:.3f} μB/cell")
    for s in mag.get("sites", []):
        m = s["magn"]
        m_txt = f"({', '.join(f'{v:.3f}' for v in m)})" if isinstance(m, list) else f"{m:.3f}"
        lines.append(f"  atom {s['atom']}: charge {s['charge']:.3f}  moment {m_txt} μB")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- projwfc
_STATE_RE = re.compile(
    r"state #\s*(\d+):\s*atom\s+(\d+)\s*\((\w+)\s*\),\s*wfc\s+(\d+)\s*\(([^)]*)\)"
)


def parse_projwfc_states(text: str) -> list[dict]:
    """``state #   1: atom   1 (Te ), wfc  1 (l=2 j=2.5 m_j=-2.5)`` lines of projwfc.out.

    Returns one dict per state: ``index`` (1-based), ``atom`` (1-based), ``species``, ``wfc``,
    ``l``, ``j`` (None for scalar runs), ``m_j`` or ``m``.
    """
    states = []
    for m in _STATE_RE.finditer(text):
        qn = m.group(5)
        d = {
            "index": int(m.group(1)),
            "atom": int(m.group(2)),
            "species": m.group(3),
            "wfc": int(m.group(4)),
            "l": None,
            "j": None,
            "m_j": None,
            "m": None,
        }
        for key, val in re.findall(r"(\w+)\s*=\s*([-\d.]+)", qn):
            if key == "l":
                d["l"] = int(float(val))
            elif key == "j":
                d["j"] = float(val)
            elif key == "m_j":
                d["m_j"] = float(val)
            elif key == "m":
                d["m"] = int(float(val))
        states.append(d)
    return states


def stream_atomic_proj(
    path: str,
    *,
    progress: Callable[[int, int], None] | None = None,
    k_indices: Iterable[int] | None = None,
) -> dict:
    """Line-by-line reader of ``atomic_proj.xml`` (plain or ``.gz``).

    Returns ``{"k": [nk, 3] (cartesian 2pi/alat), "E": [nk, nbnd] eV (absolute, not shifted),
    "proj": [nk, nwfc, nbnd] complex, "fermi": eV, "nbnd", "nk", "nwfc", "nelec"}``.
    ``k_indices`` restricts the k-points kept (0-based); the file is still read once.
    The header values are Rydberg in the file; everything returned is in eV.
    """
    keep = None if k_indices is None else set(int(i) for i in k_indices)
    ks: list[np.ndarray] = []
    es: list[np.ndarray] = []
    projs: list[np.ndarray] = []
    nb = nk = nw = 0
    ef = 0.0
    nelec = 0.0
    with _open_text(path) as f:
        head = ""
        for line in f:
            head += line
            if "<EIGENSTATES>" in line:
                break
        h = re.search(
            r'NUMBER_OF_BANDS="(\d+)"\s+NUMBER_OF_K-POINTS="(\d+)".*?NUMBER_OF_ATOMIC_WFC="(\d+)"'
            r'.*?NUMBER_OF_ELECTRONS="([-\d.Ee+]+)".*?FERMI_ENERGY="([-\d.Ee+]+)"',
            head,
            re.S,
        )
        if not h:
            raise ValueError(f"No PROJECTIONS header in {path}")
        nb, nk, nw = int(h.group(1)), int(h.group(2)), int(h.group(3))
        nelec, ef = float(h.group(4)), float(h.group(5)) * RY_TO_EV
        mode = None
        buf: list[str] = []
        cur = None
        iw = 0
        ik = -1
        this_keep = True
        for line in f:
            s = line.strip()
            if s.startswith("<K-POINT"):
                mode, buf = "k", []
                ik += 1
                this_keep = keep is None or ik in keep
                if progress is not None:
                    progress(ik, nk)
                continue
            if s.startswith("</K-POINT"):
                if this_keep:
                    ks.append(np.array(" ".join(buf).split(), float))
                mode = None
                continue
            if s == "<E>":
                mode, buf = "e", []
                continue
            if s == "</E>":
                if this_keep:
                    es.append(np.array(" ".join(buf).split(), float) * RY_TO_EV)
                    cur = np.zeros((nw, nb), complex)
                mode = None
                iw = 0
                continue
            if s.startswith("<ATOMIC_WFC"):
                mode, buf = "w", []
                continue
            if s.startswith("</ATOMIC_WFC"):
                if this_keep:
                    a = np.array(" ".join(buf).split(), float).reshape(nb, 2)
                    cur[iw] = a[:, 0] + 1j * a[:, 1]
                iw += 1
                mode = None
                if iw == nw and this_keep:
                    projs.append(cur)
                continue
            if s.startswith("</EIGENSTATES"):
                break
            if mode and this_keep:
                buf.append(s)
    return {
        "k": np.array(ks),
        "E": np.array(es),
        "proj": np.array(projs),
        "fermi": ef,
        "nbnd": nb,
        "nk": nk,
        "nwfc": nw,
        "nelec": nelec,
    }


def parse_projwfc_filproj(path: str) -> dict:
    """``filproj`` (``<filproj>.projwfc_up``) written by projwfc.x.

    Layout: FFT header lines, cell, ``natomwfc nkstot nbnd`` ... then for each state a
    line ``istate iatom species wfc_label l m`` (noncollinear: ``l j m_j``) followed by
    ``ik ibnd weight`` rows. Returns ``{"weights": [nk, nwfc, nbnd], "states": [...]}``.
    """
    with _open_text(path) as f:
        lines = f.read().splitlines()
    # the line "natomwfc nkstot nbnd" is the first line with exactly three ints after the cell
    i0 = None
    for i, line in enumerate(lines[:40]):
        p = line.split()
        if len(p) == 3 and all(re.fullmatch(r"\d+", x) for x in p):
            i0 = i
            break
    if i0 is None:
        raise ValueError(f"No 'natomwfc nkstot nbnd' line found in {path}")
    nw, nk, nb = (int(x) for x in lines[i0].split())
    # skip the 'noncolin lspinorb' line, ntyp species lines, nat position lines, k lines
    idx = i0 + 1
    states = []
    weights = np.zeros((nk, nw, nb))
    n_rows = nk * nb
    while idx < len(lines) and len(states) < nw:
        p = lines[idx].split()
        if len(p) >= 5 and p[0].isdigit() and p[1].isdigit() and int(p[0]) == len(states) + 1 and not _is_float_row(p):
            st = {"index": int(p[0]), "atom": int(p[1]), "species": p[2], "label": p[3]}
            rest = p[4:]  # n l j m_j (noncollinear) or n l m (scalar)
            try:
                if len(rest) >= 4:
                    st["n"], st["l"], st["j"], st["m_j"] = int(rest[0]), int(rest[1]), float(rest[2]), float(rest[3])
                elif len(rest) == 3:
                    st["n"], st["l"], st["m"] = int(rest[0]), int(rest[1]), int(rest[2])
            except ValueError:
                pass
            states.append(st)
            block = lines[idx + 1: idx + 1 + n_rows]
            arr = np.array([r.split() for r in block], dtype=float)
            weights[arr[:, 0].astype(int) - 1, len(states) - 1, arr[:, 1].astype(int) - 1] = arr[:, 2]
            idx += 1 + n_rows
        else:
            idx += 1
    return {"weights": weights, "states": states}


def _is_float_row(parts: Sequence[str]) -> bool:
    return len(parts) == 3 and "." in parts[2] and parts[0].isdigit() and parts[1].isdigit()


# ----------------------------------------------------------------------------- grouping
def layer_of_sites(z_frac: Sequence[float], groups: Sequence[Sequence[int]] | None = None) -> list[int]:
    """Layer index per site: user groups (lists of 1-based atom indices) or above/below the median z."""
    z = np.asarray(z_frac, float)
    if groups:
        out = [0] * len(z)
        for gi, g in enumerate(groups, start=1):
            for a in g:
                out[int(a) - 1] = gi
        return out
    med = float(np.median(z))
    return [2 if zz > med + 1e-6 else 1 for zz in z]


def group_weights(
    weights: np.ndarray,
    states: Sequence[dict],
    by: str,
    *,
    z_frac: Sequence[float] | None = None,
    layer_groups: Sequence[Sequence[int]] | None = None,
) -> dict[str, np.ndarray]:
    """Sum ``weights[nk, nwfc, nbnd]`` into groups: ``element`` | ``l`` | ``atom`` | ``layer``.

    Returns ``{label: W[nk, nbnd]}``. ``layer`` needs ``z_frac`` (fractional z per atom,
    1-based ``atom`` in states) and optional explicit groups.
    """
    if weights.shape[1] != len(states):
        raise ValueError(f"{weights.shape[1]} projections but {len(states)} states")
    keys: list[str] = []
    if by == "element":
        keys = [s["species"] for s in states]
    elif by == "l":
        keys = [f"{s['species']} {'spdf'[s['l']] if s.get('l') is not None else '?'}" for s in states]
    elif by == "atom":
        keys = [f"{s['species']}{s['atom']}" for s in states]
    elif by == "layer":
        if z_frac is None:
            raise ValueError("layer grouping needs z_frac")
        layer = layer_of_sites(z_frac, layer_groups)
        keys = [f"layer {layer[s['atom'] - 1]}" for s in states]
    else:
        raise ValueError(f"unknown grouping {by!r}")
    out: dict[str, np.ndarray] = {}
    for i, key in enumerate(keys):
        out.setdefault(key, np.zeros(weights.shape[::2]))
        out[key] += weights[:, i, :]
    return out


def proj_to_weights(proj: np.ndarray) -> np.ndarray:
    """|<phi_i|psi_n>|^2 from the complex projections ``[nk, nwfc, nbnd]``."""
    return np.abs(np.asarray(proj)) ** 2


# ----------------------------------------------------------------------------- convenience
def load_qe_band_run(
    out_dir: str,
    prefix: str = "tensorspec_run",
    *,
    filband: str | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> dict:
    """Collect everything the ab-initio band plot needs from a finished run directory.

    Returns ``{"k_dist", "E" (eV, absolute), "fermi", "sigma_z" | None, "states" | None,
    "weights" | None, "magnetization", "sources"}``. Projection weights come from
    ``out/<prefix>.save/atomic_proj.xml(.gz)`` or a copy in ``out_dir``; the states table
    from ``projwfc.out``; the Fermi level from scf.out (fallback: atomic_proj header).
    """
    filband = filband or f"{prefix}_bands.dat"
    sources: dict = {}
    gnu = os.path.join(out_dir, filband + ".gnu")
    if os.path.isfile(gnu):
        k_dist, e = parse_bands_gnu(gnu)
        sources["bands"] = gnu
    else:
        dat = os.path.join(out_dir, filband)
        if not os.path.isfile(dat):
            raise FileNotFoundError(f"No {filband}.gnu or {filband} in {out_dir}")
        kpts, e = parse_bands_dat(dat)
        k_dist = kpath_distance(kpts)
        sources["bands"] = dat
    sigma = None
    sig_path = os.path.join(out_dir, filband + ".3")
    if os.path.isfile(sig_path):
        _, sigma = parse_bands_dat(sig_path)
        sources["sigma_z"] = sig_path

    fermi = None
    for name in ("scf.out", "nscf.out"):
        p = os.path.join(out_dir, name)
        if os.path.isfile(p):
            with _open_text(p) as f:
                fermi = parse_scf_fermi(f.read())
            if fermi is not None:
                sources["fermi"] = p
                break
    magnetization = {"total": None, "absolute": None, "sites": []}
    scf = os.path.join(out_dir, "scf.out")
    if os.path.isfile(scf):
        with _open_text(scf) as f:
            magnetization = parse_magnetization(f.read())

    states = None
    for name in ("projwfc.out", "projwfc.out.gz"):
        p = os.path.join(out_dir, name)
        if os.path.isfile(p):
            with _open_text(p) as f:
                states = parse_projwfc_states(f.read()) or None
            if states:
                sources["states"] = p
            break

    weights = None
    for cand in (
        os.path.join(out_dir, "out", f"{prefix}.save", "atomic_proj.xml"),
        os.path.join(out_dir, "out", f"{prefix}.save", "atomic_proj.xml.gz"),
        os.path.join(out_dir, "atomic_proj.xml"),
        os.path.join(out_dir, "atomic_proj.xml.gz"),
    ):
        if os.path.isfile(cand):
            data = stream_atomic_proj(cand, progress=progress)
            weights = proj_to_weights(data["proj"])
            if fermi is None:
                fermi = data["fermi"]
                sources["fermi"] = cand
            if weights.shape[0] != e.shape[0] or weights.shape[2] != e.shape[1]:
                # band run and projwfc run differ: keep bands, drop weights
                weights = None
            else:
                sources["weights"] = cand
            break
    return {
        "k_dist": np.asarray(k_dist, float),
        "E": np.asarray(e, float),
        "fermi": fermi,
        "sigma_z": sigma,
        "states": states,
        "weights": weights,
        "magnetization": magnetization,
        "sources": sources,
    }
