"""Commensurate supercells for heterostructures of *different* lattices (no Qt).

Given a reference layer (kept unstrained) and an overlayer, search small integer
supercells of both whose in-plane cells can be matched by straining the overlayer only:

1. every sublattice of index <= N is enumerated once through its Hermite normal form
   ``[[a, 0], [b, c]]`` (rows, ``a c = N``, ``0 <= b < a``);
2. each supercell basis is Gauss-reduced to its two shortest vectors, so symmetry-equivalent
   sublattices collapse to one shape;
3. for every (reference, overlayer) pair with compatible areas the deformation ``D`` that
   maps the overlayer basis onto the reference basis (``M_over @ D = M_ref``, rows = lattice
   vectors) is polar-decomposed, ``D = P R``: ``P`` is the symmetric stretch applied to the
   overlayer in its own frame (strain tensor ``P - I``), ``R`` the residual twist.

Results are ranked by atom count and maximal principal strain. ``build_commensurate_stack``
then tiles both layers, strains the overlayer onto the reference supercell and stacks them
at a face-to-face gap, ready for the DFT suite.

Validation (tests): 1T'-WTe2 (3.4979 x 6.3383 A) + graphene (2.467 A) gives the 5x2 WTe2 /
7x3 rectangular-graphene cell of the reference build (+1.28 % / -1.11 % graphene strain).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from pymatgen.core import Structure


# --------------------------------------------------------------------------- lattices
def hnf_matrices_2d(max_det: int) -> list[np.ndarray]:
    """All 2D sublattice bases (rows) in Hermite normal form with index 1..max_det."""
    out = []
    for n in range(1, int(max_det) + 1):
        for a in range(1, n + 1):
            if n % a:
                continue
            c = n // a
            for b in range(a):
                out.append(np.array([[a, 0], [b, c]], dtype=int))
    return out


def reduce_basis_2d(M) -> tuple[np.ndarray, np.ndarray]:
    """Gauss (Lagrange) reduction of a 2D basis (rows). Returns ``(M_red, U)`` with
    ``M_red = U @ M``, ``U`` integer unimodular, ``|a1| <= |a2|``, ``|a1.a2| <= |a1|^2 / 2``,
    right-handed."""
    M = np.asarray(M, dtype=float)
    a1, a2 = M[0].copy(), M[1].copy()
    u1, u2 = np.array([1, 0]), np.array([0, 1])
    for _ in range(200):
        if a1 @ a1 > a2 @ a2:
            a1, a2, u1, u2 = a2, a1, u2, u1
        mu = int(round((a1 @ a2) / (a1 @ a1)))
        if mu == 0:
            break
        a2 = a2 - mu * a1
        u2 = u2 - mu * u1
    if a1[0] * a2[1] - a1[1] * a2[0] < 0:
        a2, u2 = -a2, -u2
    return np.vstack([a1, a2]), np.vstack([u1, u2]).astype(int)


def _unimodular_variants() -> list[np.ndarray]:
    """Integer 2x2 matrices with entries in {-1, 0, 1} and det +1 (basis re-pairings that keep
    the lattice and its handedness)."""
    out = []
    for p in range(-1, 2):
        for q in range(-1, 2):
            for r in range(-1, 2):
                for s in range(-1, 2):
                    if p * s - q * r == 1:
                        out.append(np.array([[p, q], [r, s]], dtype=int))
    return out


_VARIANTS = _unimodular_variants()


def _shape_key(M_red, ndigits=4):
    a1, a2 = M_red
    l1, l2 = np.linalg.norm(a1), np.linalg.norm(a2)
    cosg = float(a1 @ a2) / (l1 * l2)
    return (round(float(l1), ndigits), round(float(l2), ndigits), round(cosg, ndigits))


def enumerate_supercells(ab, max_det: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Distinct supercell *shapes* of the 2x2 in-plane lattice ``ab`` (rows) up to ``max_det``:
    list of ``(S, M_red)`` with ``S`` the integer supercell matrix (``M_red = S @ ab``)."""
    ab = np.asarray(ab, dtype=float)
    seen = {}
    for H in hnf_matrices_2d(max_det):
        M_red, U = reduce_basis_2d(H @ ab)
        key = (int(round(abs(np.linalg.det(H)))),) + _shape_key(M_red)
        if key not in seen:
            seen[key] = (U @ H, M_red)
    return list(seen.values())


def polar_2d(D):
    """``D = P @ R`` with ``P`` symmetric positive definite and ``R`` a rotation.
    Returns ``(P, R, principal_stretches, twist_deg)``."""
    D = np.asarray(D, dtype=float)
    G = D @ D.T
    tr, det = float(np.trace(G)), float(np.linalg.det(G))
    sdet = math.sqrt(max(det, 0.0))
    P = (G + sdet * np.eye(2)) / math.sqrt(max(tr + 2 * sdet, 1e-300))
    R = np.linalg.solve(P, D)
    disc = max(tr * tr - 4 * det, 0.0)
    e1, e2 = 0.5 * (tr + math.sqrt(disc)), 0.5 * (tr - math.sqrt(disc))
    stretches = (math.sqrt(max(e1, 0.0)), math.sqrt(max(e2, 0.0)))
    twist = math.degrees(math.atan2(R[0, 1], R[0, 0]))
    return P, R, stretches, twist


# --------------------------------------------------------------------------- search
@dataclass
class CommensurateMatch:
    sc_ref: np.ndarray  # integer 2x2 supercell matrix of the reference layer (rows)
    sc_over: np.ndarray  # integer 2x2 supercell matrix of the overlayer (rows), re-paired
    det_ref: int
    det_over: int
    n_atoms: int
    strain_principal_pct: tuple  # (e1, e2) principal strains of the overlayer, %
    strain_tensor_pct: np.ndarray  # P - I in the overlayer's own cartesian frame, %
    twist_deg: float
    cell: tuple  # (|a|, |b|, gamma_deg) of the common supercell

    @property
    def max_strain_pct(self) -> float:
        return max(abs(self.strain_principal_pct[0]), abs(self.strain_principal_pct[1]))

    def describe(self) -> str:
        e = self.strain_tensor_pct
        return (
            f"ref x{self.det_ref} + over x{self.det_over} = {self.n_atoms} atoms; "
            f"overlayer strain exx {e[0, 0]:+.2f} %, eyy {e[1, 1]:+.2f} %, exy {e[0, 1]:+.2f} % "
            f"(principal {self.strain_principal_pct[0]:+.2f} / {self.strain_principal_pct[1]:+.2f} %), "
            f"twist {self.twist_deg:+.1f} deg; cell {self.cell[0]:.2f} x {self.cell[1]:.2f} A, "
            f"gamma {self.cell[2]:.1f} deg"
        )


def inplane_2x2(struct: Structure) -> np.ndarray:
    return np.asarray(struct.lattice.matrix[:2, :2], dtype=float)


def find_commensurate_supercells(
    ref: Structure,
    over: Structure,
    *,
    max_strain_pct: float = 3.0,
    max_atoms: int = 600,
    max_det_ref: int = 12,
    max_det_over: int = 60,
    top: int = 30,
) -> list[CommensurateMatch]:
    """Search integer supercells of ``ref`` (unstrained) and ``over`` (strained) that share
    an in-plane cell within ``max_strain_pct``. Sorted by atom count, then strain."""
    ab_r, ab_o = inplane_2x2(ref), inplane_2x2(over)
    n_r, n_o = len(ref), len(over)
    area_r, area_o = abs(np.linalg.det(ab_r)), abs(np.linalg.det(ab_o))
    s = max_strain_pct / 100.0
    ratio_lo, ratio_hi = (1 - s) ** 2, (1 + s) ** 2
    refs = enumerate_supercells(ab_r, max_det_ref)
    overs = enumerate_supercells(ab_o, max_det_over)
    results = []
    seen = set()
    for S_r, M_r in refs:
        det_r = int(round(abs(np.linalg.det(S_r))))
        for S_o, M_o in overs:
            det_o = int(round(abs(np.linalg.det(S_o))))
            n_atoms = n_r * det_r + n_o * det_o
            if n_atoms > max_atoms:
                continue
            ratio = (det_r * area_r) / (det_o * area_o)
            if not (ratio_lo <= ratio <= ratio_hi):
                continue
            best = None
            for V in _VARIANTS:
                Mo = V @ M_o
                D = np.linalg.solve(Mo, M_r)  # Mo @ D = M_r
                P, R, (s1, s2), twist = polar_2d(D)
                score = max(abs(s1 - 1), abs(s2 - 1))
                if best is None or score < best[0] - 1e-12:
                    best = (score, V, P, s1, s2, twist)
            score, V, P, s1, s2, twist = best
            if score > s:
                continue
            a1, a2 = M_r
            l1, l2 = np.linalg.norm(a1), np.linalg.norm(a2)
            gamma = math.degrees(math.acos(float(a1 @ a2) / (l1 * l2)))
            key = (det_r, det_o, round(100 * (s1 - 1), 2), round(100 * (s2 - 1), 2))
            if key in seen:
                continue
            seen.add(key)
            results.append(
                CommensurateMatch(
                    sc_ref=S_r.astype(int),
                    sc_over=(V @ S_o).astype(int),
                    det_ref=det_r,
                    det_over=det_o,
                    n_atoms=n_atoms,
                    strain_principal_pct=(100 * (s1 - 1), 100 * (s2 - 1)),
                    strain_tensor_pct=100 * (P - np.eye(2)),
                    twist_deg=twist,
                    cell=(float(l1), float(l2), float(gamma)),
                )
            )
    results.sort(key=lambda m: (m.n_atoms, m.max_strain_pct))
    return results[:top]


# --------------------------------------------------------------------------- stacking
def layer_thickness(struct: Structure) -> float:
    z = struct.cart_coords[:, 2]
    return float(z.max() - z.min()) if len(z) else 0.0


def _supercell(struct: Structure, S) -> Structure:
    S = np.asarray(S, dtype=int)
    sc = struct.copy()
    sc.make_supercell([[int(S[0, 0]), int(S[0, 1]), 0], [int(S[1, 0]), int(S[1, 1]), 0], [0, 0, 1]])
    return sc


def build_commensurate_stack(
    ref: Structure,
    over: Structure,
    match: CommensurateMatch,
    *,
    gap_ang: float = 3.4,
    vacuum_ang: float = 20.0,
    tags: tuple = ("L1", "L2"),
) -> Structure:
    """Tile both layers per ``match``, strain the overlayer onto the reference supercell and
    place it ``gap_ang`` above the reference's top face. The slab is centred in a cell with
    ``vacuum_ang`` of vacuum; sites carry ``layer_tag`` = ``<El>_<tag>``."""
    from tensorspec.core.crystallography import CrystalEngine

    ref_sc = _supercell(ref, match.sc_ref)
    over_sc = _supercell(over, match.sc_over)
    ab = np.asarray(ref_sc.lattice.matrix[:2, :2], dtype=float)
    species, carts, tag_list = [], [], []
    zr = ref_sc.cart_coords[:, 2]
    z_top = float(zr.max())
    for site in ref_sc:
        species.append(site.specie.symbol)
        carts.append([float(site.coords[0]), float(site.coords[1]), float(site.coords[2])])
        tag_list.append(f"{site.specie.symbol}_{tags[0]}")
    zo = over_sc.cart_coords[:, 2]
    z_over_centre = z_top + float(gap_ang) + 0.5 * float(zo.max() - zo.min())
    z_mean = float(zo.mean()) if len(zo) else 0.0
    z_off = z_over_centre - 0.5 * float(zo.max() + zo.min()) if len(zo) else 0.0
    for site in over_sc:
        frac_xy = np.asarray(site.frac_coords[:2], dtype=float)
        frac_xy = frac_xy - np.floor(frac_xy + 1e-12)
        xy = frac_xy @ ab
        species.append(site.specie.symbol)
        carts.append([float(xy[0]), float(xy[1]), float(site.coords[2]) + z_off])
        tag_list.append(f"{site.specie.symbol}_{tags[1]}")
    del z_mean
    return CrystalEngine._finalize_slab_structure(ab, species, carts, tag_list, vacuum_ang)


def rigid_layer_centres(thicknesses, gap: float, *, mode: str = "face", z0: float = 0.0) -> list[float]:
    """Layer-centre z values for a rigid stack: ``mode='face'`` keeps ``gap`` between adjacent
    faces (centre separation = gap + half thicknesses), ``mode='centre'`` uses ``gap`` as the
    centre-to-centre separation. The first layer stays at ``z0``."""
    t = [float(x) for x in thicknesses]
    out = [float(z0)]
    for i in range(1, len(t)):
        if mode == "centre":
            out.append(out[-1] + float(gap))
        else:
            out.append(out[-1] + 0.5 * t[i - 1] + 0.5 * t[i] + float(gap))
    return out
