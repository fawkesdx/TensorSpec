"""Polarization-resolved ARPES from Quantum ESPRESSO orbital projections ("ARPES from QE", B2).

Initial state   psi_nk = sum_i c_i(nk) phi_i with c_i = <phi_i|psi_nk> from projwfc.x
                (``atomic_proj.xml``), phi_i the QE atomic functions on each atom.
                Spin-orbit runs: |l j m_j> spinors in QE order (atoms, chi's, m = -l-1..l),
                    j = l+1/2 : up Y_{l,m} sqrt((l+m+1)/(2l+1)),  down Y_{l,m+1} sqrt((l-m)/(2l+1))
                    j = l-1/2 : up Y_{l,m-1} sqrt((l-m+1)/(2l+1)), down Y_{l,m} -sqrt((l+m)/(2l+1))
                with complex Y_lm (Condon-Shortley) and the i^l of QE's G-space atomic functions
                taken as (-1)^l in the amplitude (QE 7.5 upflib/spinor.f90, ylmr2.f90,
                Modules/atomic_wfc_mod.f90). Scalar runs use QE's real harmonics (m = 0, +1, -1, ...)
                re-expressed in complex Y_lm (unverified against a ±k test: documented limit).
-k states       by time reversal Theta = i sigma_y K:
                    B[-m, up] = (-1)^m conj(A[m, down]),  B[-m, down] = -(-1)^m conj(A[m, up]);
                Kramers pairs are kept whole in the band window.
Dipole          length gauge eps.r about each atom with Gaunt coefficients (l -> l +- 1); atoms
                phased by exp(-i k_f . tau) and damped by exp(-depth / 2 lambda) from the emitting face.
Final states    "pw"   plane wave, radial integral with j_l' (optional phase shifts per l');
                "atom" partial waves of the screened neutral atom built from the same UPF
                       (V_loc + V_H[rho_val] + V_xc^LDA, nonlocal projectors j-averaged), optional
                       muffin-tin cut r_MT;
                "ss"   plane-wave single scattering of the "atom" wave by neighbours within r_max
                       (f(theta) from muffin-tin phase shifts up to l_max, path phase k R (1 - cos),
                       attenuation), optional extra scatterer layer averaged over registry / twist.
Geometry        slit axis in-plane at an azimuth from +x; light in the plane perpendicular to the
                slit, incidence angle from the normal, side +/-; flake turned over = C2 about the
                slit axis (emission through the -z face with the polarizations rotated).
Checks          with a mirror perpendicular to the cut LH / LV are even in k and CD odd (~1e-9);
                the no-scattering limit of "ss" equals "atom"; CP + CM = LH + LV.
Known limits    the CD sign of the top band depends on the emitter r_MT (not robust); no multiple
                scattering; pseudo-wavefunctions are smooth near the core; DFT+U projections are
                unverified until the +-k test passes.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy.linalg import solve_banded
from scipy.special import eval_legendre, factorial, lpmv, spherical_jn, spherical_yn

RY = 13.605693123
BOHR = 0.529177210903
KF2_PER_EV = 0.262468  # (1/A)^2 per eV of kinetic energy (2 m_e / hbar^2)


# ----------------------------------------------------------------------------- angular parts
def ylm(l: int, m: int, th, ph):
    """Complex spherical harmonics with the Condon-Shortley phase."""
    am = abs(m)
    norm = math.sqrt((2 * l + 1) / (4 * math.pi) * factorial(l - am) / factorial(l + am))
    y = norm * lpmv(am, l, np.cos(th)) * np.exp(1j * am * np.asarray(ph))
    return y if m >= 0 else (-1) ** am * np.conj(y)


@lru_cache(maxsize=4)
def gaunt_dipole(lmax: int = 3):
    """G[c][(l', m', l, m)] = int Y*_{l'm'} r_hat_c Y_{lm} dOmega for c = x, y, z (quadrature)."""
    x, w = np.polynomial.legendre.leggauss(40)
    nph = 80
    ph = np.linspace(0, 2 * np.pi, nph, endpoint=False)
    TH, PH = np.meshgrid(np.arccos(x), ph, indexing="ij")
    W = np.outer(w, np.full(nph, 2 * np.pi / nph))
    rhat = [np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)]
    G = [dict(), dict(), dict()]
    for l in range(lmax + 1):
        for m in range(-l, l + 1):
            Y = ylm(l, m, TH, PH)
            for lp in (l - 1, l + 1):
                if lp < 0:
                    continue
                for mp in range(-lp, lp + 1):
                    Yp = np.conj(ylm(lp, mp, TH, PH))
                    for c in range(3):
                        v = np.sum(W * Yp * rhat[c] * Y)
                        if abs(v) > 1e-10:
                            G[c][(lp, mp, l, m)] = complex(v)
    return G


# ----------------------------------------------------------------------------- UPF radial data
def _upf_array(text: str, tag: str) -> np.ndarray:
    m = re.search(rf"<{tag}(?:\s[^>]*)?>(.*?)</{tag}>", text, re.S)
    if m is None:
        raise ValueError(f"UPF: <{tag}> not found")
    return np.array(m.group(1).split(), float)


def read_upf_radial(path: str) -> dict:
    """Radial mesh and pseudo-wavefunctions chi(r) = r R(r) with their l (and j for FR files).

    Returns ``{"r": r_bohr, "chis": [{"l", "j", "label", "chi"}], "relativistic": bool}``.
    """
    t = open(path).read()
    r = _upf_array(t, "PP_R")
    rel = {}
    for m in re.finditer(r"<PP_RELWFC\.(\d+)([^>]*)/?>", t):
        attrs = m.group(2)
        l = re.search(r'lchi="(\d+)"', attrs)
        j = re.search(r'jchi="([\d.Ee+-]+)"', attrs)
        if l and j:
            rel[int(m.group(1))] = (int(l.group(1)), float(j.group(1)))
    chis = []
    for m in re.finditer(r"<PP_CHI\.(\d+)([^>]*)>(.*?)</PP_CHI\.\d+>", t, re.S):
        i = int(m.group(1))
        attrs = m.group(2)
        lm = re.search(r'\bl="\s*(\d+)"', attrs)
        if lm is None:
            raise ValueError(f"UPF {path}: PP_CHI.{i} has no l attribute")
        l = int(lm.group(1))
        lab = re.search(r'label="\s*([^"]*?)\s*"', attrs)
        j = rel.get(i, (l, None))[1]
        chis.append(dict(l=l, j=j, label=lab.group(1) if lab else f"chi{i}", chi=np.array(m.group(3).split(), float)))
    return {"r": r, "chis": chis, "relativistic": bool(rel)}


# ----------------------------------------------------------------------------- basis bookkeeping
def build_basis(species_of_atom, chis_by_species, *, spinor: bool = True) -> list[dict]:
    """projwfc state order -> components [(spin, m_l, coefficient)] in the complex Y_lm basis.

    Spinor (lspinorb) runs: atoms, chi's, m_j - 1/2 = -l-1..l as in QE. Scalar runs: atoms, chi's,
    QE real harmonics (m = 0, +1, -1, +2, -2, ...) with one spin channel.
    """
    states = []
    for ia, sp in enumerate(species_of_atom):
        for ic, c in enumerate(chis_by_species[sp]):
            l, j = c["l"], c["j"]
            if spinor:
                if j is None:
                    raise ValueError(f"{sp}: spinor basis needs a fully relativistic UPF (PP_RELWFC)")
                den = 1.0 / (2 * l + 1)
                for m in range(-l - 1, l + 1):
                    if abs(j - l - 0.5) < 1e-8:  # j = l + 1/2: up Y_{l,m}, down Y_{l,m+1}
                        comp = [(0, m, math.sqrt((l + m + 1) * den)), (1, m + 1, math.sqrt((l - m) * den))]
                    else:  # j = l - 1/2: up Y_{l,m-1}, down Y_{l,m}
                        if m < -l + 1:
                            continue
                        comp = [(0, m - 1, math.sqrt((l - m + 1) * den)), (1, m, -math.sqrt((l + m) * den))]
                    comp = [(s, ml, cf) for s, ml, cf in comp if abs(cf) > 1e-8 and abs(ml) <= l]
                    if comp:
                        states.append(dict(atom=ia, sp=sp, ichi=ic, l=l, j=j, comp=comp))
            else:
                # QE ylmr2 order: m = 0, then (+m cos, -m sin) for m = 1..l; real harmonics in terms
                # of complex ones (Condon-Shortley included in both): cos -> (Y_lm + (-1)^m Y_l,-m)/sqrt2,
                # sin -> (Y_lm - (-1)^m Y_l,-m)/(i sqrt2)
                states.append(dict(atom=ia, sp=sp, ichi=ic, l=l, j=None, comp=[(0, 0, 1.0)]))
                for m in range(1, l + 1):
                    sgn = (-1) ** m
                    states.append(dict(atom=ia, sp=sp, ichi=ic, l=l, j=None,
                                       comp=[(0, m, 1 / math.sqrt(2)), (0, -m, sgn / math.sqrt(2))]))
                    states.append(dict(atom=ia, sp=sp, ichi=ic, l=l, j=None,
                                       comp=[(0, m, -1j / math.sqrt(2)), (0, -m, 1j * sgn / math.sqrt(2))]))
    return states


def to_lms(c, states, nat: int, nchi_max: int, lmax: int = 2):
    """state coefficients c[..., istate] -> A[..., atom, ichi, m_l + lmax, spin]."""
    c = np.asarray(c)
    A = np.zeros(c.shape[:-1] + (nat, nchi_max, 2 * lmax + 1, 2), complex)
    for i, s in enumerate(states):
        for spin, ml, cf in s["comp"]:
            A[..., s["atom"], s["ichi"], ml + lmax, spin] += cf * c[..., i]
    return A


def time_reverse(A, lmax: int = 2):
    """Coefficients of Theta psi_k = i sigma_y K psi_k (a state at -k) in the same (l m spin) basis."""
    B = np.zeros_like(A)
    for ml in range(-lmax, lmax + 1):
        sgn = (-1) ** abs(ml)  # Y*_{lm} = (-1)^m Y_{l,-m}
        B[..., -ml + lmax, 0] = sgn * np.conj(A[..., ml + lmax, 1])
        B[..., -ml + lmax, 1] = -sgn * np.conj(A[..., ml + lmax, 0])
    return B


def kramers_whole(band_indices, nbnd: int):
    """Extend a band index list so Kramers pairs (2n, 2n+1) are never split."""
    b = sorted(set(int(i) for i in band_indices))
    if not b:
        return b
    if b[0] % 2:
        b = [b[0] - 1] + b
    if len(b) % 2 or (b[-1] % 2 == 0):
        if b[-1] + 1 < nbnd:
            b = b + [b[-1] + 1]
    return sorted(set(b))


# ----------------------------------------------------------------------------- screened atom continuum
def vxc_pz(rho):
    """LDA exchange-correlation potential (Perdew-Zunger 81), Ry, rho in e/bohr^3."""
    rho = np.maximum(rho, 1e-30)
    rs = (3.0 / (4 * np.pi * rho)) ** (1 / 3)
    vx = -2.0 * (3.0 * rho / np.pi) ** (1 / 3)
    g, b1, b2 = -0.1423, 1.0529, 0.3334
    A, B, C, D = 0.0311, -0.048, 0.0020, -0.0116
    hi = rs >= 1
    ec = np.where(hi, g / (1 + b1 * np.sqrt(rs) + b2 * rs), A * np.log(rs) + B + C * rs * np.log(rs) + D * rs)
    vc = np.where(
        hi,
        ec * (1 + 7 / 6 * b1 * np.sqrt(rs) + 4 / 3 * b2 * rs) / (1 + b1 * np.sqrt(rs) + b2 * rs),
        A * np.log(rs) + (B - A / 3) + 2 / 3 * C * rs * np.log(rs) + (2 * D - C) / 3 * rs,
    )
    return vx + 2.0 * vc


class AtomContinuum:
    """Continuum partial waves of the screened neutral atom built from a UPF file (linear mesh)."""

    def __init__(self, upf_path: str):
        t = open(upf_path).read()
        self.r = r = _upf_array(t, "PP_R")
        h = np.diff(r)
        if h.size and (h.max() - h.min()) > 1e-6 * h.max():
            raise ValueError(f"{upf_path}: atomic final state needs a linear radial mesh (ONCVPSP / PseudoDojo UPF)")
        self.h = float(r[1] - r[0])
        vloc = _upf_array(t, "PP_LOCAL")
        rho4 = _upf_array(t, "PP_RHOATOM")
        try:
            core = _upf_array(t, "PP_NLCC")
        except ValueError:
            core = np.zeros_like(r)
        q_in = np.cumsum(rho4) * self.h
        with np.errstate(divide="ignore", invalid="ignore"):
            vh = 2.0 * (q_in / r + (np.cumsum((rho4 / r)[::-1])[::-1] * self.h - rho4 / r * self.h))
            rho = rho4 / (4 * np.pi * r ** 2)
        vh[0] = vh[1]
        rho[0] = rho[1]
        self.vscr = vloc + vh + vxc_pz(rho + core) - vxc_pz(np.full_like(rho, 1e-30))
        self.zval = float(q_in[-1])
        nb = len(re.findall(r"<PP_BETA\.\d+", t))
        rel = {}
        for m in re.finditer(r"<PP_RELBETA\.(\d+)([^>]*)/?>", t):
            l = re.search(r'lll="(\d+)"', m.group(2))
            j = re.search(r'jjj="([\d.]+)"', m.group(2))
            if l and j:
                rel[int(m.group(1))] = (int(l.group(1)), float(j.group(1)))
        self.beta, self.lj = [], []
        for i in range(1, nb + 1):
            blk = re.search(rf"<PP_BETA\.{i}([^>]*)>(.*?)</PP_BETA\.{i}>", t, re.S)
            v = np.array(blk.group(2).split(), float)
            b = np.zeros_like(r)
            b[: len(v)] = v
            self.beta.append(b)
            if i in rel:
                self.lj.append(rel[i])
            else:
                lm = re.search(r'angular_momentum="\s*(\d+)"', blk.group(1))
                l = int(lm.group(1)) if lm else 0
                self.lj.append((l, l + 0.5))
        self.D = _upf_array(t, "PP_DIJ").reshape(nb, nb) if nb else np.zeros((0, 0))

    def solve(self, l: int, ekin_eV: float, *, local_only: bool = False, free: bool = False, rmt: float | None = None):
        """Regular solution at ``ekin_eV``: ``(delta_l, u(r))`` with u -> sin(kr - l pi/2 + delta)."""
        r, h = self.r, self.h
        e = ekin_eV / RY
        k = math.sqrt(e)
        n = len(r)
        V = np.zeros(n) if free else self.vscr.copy()
        if rmt is not None:
            V[r > rmt / BOHR] = 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            veff = V + l * (l + 1) / r ** 2
        N = n - 2
        ab = np.zeros((3, N))
        ab[0, 1:] = -1 / h ** 2
        ab[2, :-1] = -1 / h ** 2
        ab[1] = 2 / h ** 2 + veff[1:-1] - e

        def lin(rhs):
            return solve_banded((1, 1), ab, rhs)

        rhs0 = np.zeros(N)
        rhs0[-1] = 1 / h ** 2
        u = np.zeros(n)
        u[-1] = 1.0
        u[1:-1] = lin(rhs0)
        idx = [] if (local_only or free) else [i for i, (ll, _) in enumerate(self.lj) if ll == l]
        if idx:
            wj = np.array([(2 * self.lj[i][1] + 1) / (2 * (2 * l + 1)) for i in idx])
            Bm = np.array([self.beta[i] for i in idx])
            Dm = self.D[np.ix_(idx, idx)] * wj[:, None]
            W = np.array([np.concatenate([[0], lin(-(Dm[:, a] @ Bm)[1:-1]), [0]]) for a in range(len(idx))])
            ov0 = Bm @ u * h
            ovW = Bm @ W.T * h
            c = np.linalg.solve(np.eye(len(idx)) - ovW, ov0)
            u = u + c @ W
        if u[3] < 0:
            u = -u
        i1, i2 = n - 60, n - 5
        x1, x2 = k * r[i1], k * r[i2]
        Mx = np.array([[x1 * spherical_jn(l, x1), -x1 * spherical_yn(l, x1)],
                       [x2 * spherical_jn(l, x2), -x2 * spherical_yn(l, x2)]])
        a, b = np.linalg.solve(Mx, [u[i1], u[i2]])
        amp = math.hypot(a, b)
        return math.atan2(b, a), u / amp


# ----------------------------------------------------------------------------- geometry
def polarizations(theta_deg: float = 55.0, side: int = +1, slit_azimuth_deg: float = 0.0):
    """Polarization vectors in the crystal frame (x, y in plane, z = surface normal).

    The slit lies in plane at ``slit_azimuth_deg`` from +x; light travels in the plane spanned by the
    normal and the in-plane direction perpendicular to the slit, ``theta_deg`` from the normal, coming
    from the ``side`` (+1 / -1) of that direction. LV = along the slit (s), LH = in the plane of
    incidence (p), CP / CM = (s +/- i p) / sqrt2. Returns ``({name: eps}, q_hat)``.
    """
    t = math.radians(theta_deg)
    a = math.radians(slit_azimuth_deg)
    s_hat = np.array([math.cos(a), math.sin(a), 0.0])
    p_in = np.array([-math.sin(a), math.cos(a), 0.0])  # z_hat x s_hat
    q = -side * math.sin(t) * p_in - math.cos(t) * np.array([0.0, 0.0, 1.0])
    es = s_hat.astype(complex)
    ep = np.cross(q, s_hat).astype(complex)
    return {"LH": ep, "LV": es, "CP": (es + 1j * ep) / math.sqrt(2), "CM": (es - 1j * ep) / math.sqrt(2)}, q


def rotate_c2_about_slit(pols: dict, slit_azimuth_deg: float = 0.0) -> dict:
    """Polarizations in the frame of a flake turned over by a C2 rotation about the slit axis."""
    a = math.radians(slit_azimuth_deg)
    s = np.array([math.cos(a), math.sin(a), 0.0])
    R = 2.0 * np.outer(s, s) - np.eye(3)
    return {p: R @ e for p, e in pols.items()}


# ----------------------------------------------------------------------------- simulator
@dataclass
class FinalStateOptions:
    kind: str = "pw"  # "pw" | "atom" | "ss"
    v0_eV: float = 0.0  # inner potential added to the kinetic energy inside the solid (atom / ss)
    rmt_emitter: dict = field(default_factory=dict)  # species -> r_MT (A) for the emitter wave; {} = none
    rmt_scatterer: dict = field(default_factory=dict)  # species -> r_MT (A) for scattering phase shifts
    phase_shifts_deg: dict = field(default_factory=dict)  # l' -> delta (deg), plane-wave final state only
    lmax_scatter: int = 14
    r_max: float = 6.0  # neighbour radius (A) for single scattering
    extra_atoms: list = field(default_factory=list)  # [(species, cart xyz A)] extra scatterers


class QEProjARPES:
    """Photoemission amplitudes from QE projections for one structure.

    ``structure``: pymatgen Structure of the run (positions in A); ``upf``: {species: UPF path}.
    """

    def __init__(self, structure, upf: dict, *, hv: float = 75.0, work: float = 4.5, mfp: float = 5.0,
                 lmax: int = 2, spinor: bool = True, final: FinalStateOptions | None = None):
        self.structure = structure
        self.lattice = np.asarray(structure.lattice.matrix, float)
        self.tau = np.asarray(structure.cart_coords, float)
        self.species = [site.specie.symbol for site in structure]
        self.upf = dict(upf)
        self.hv, self.work, self.mfp, self.lmax = float(hv), float(work), float(mfp), int(lmax)
        self.rad = {sp: read_upf_radial(p) for sp, p in upf.items()}
        self.chis = {sp: self.rad[sp]["chis"] for sp in upf}
        self.spinor = spinor
        self.states = build_basis(self.species, self.chis, spinor=spinor)
        self.G = gaunt_dipole(lmax + 1)
        self.nchi = max(len(v) for v in self.chis.values())
        self.final = final or FinalStateOptions()
        self._cache = {}
        self.cont = {}
        if self.final.kind in ("atom", "ss"):
            self.cont = {sp: AtomContinuum(p) for sp, p in upf.items()}

    # --- radial channels -------------------------------------------------------------------
    def _radial_pw(self, sp, ichi, lp, k_inv_ang):
        r = self.rad[sp]["r"]
        chi = self.chis[sp][ichi]["chi"]
        m = r < 12.0
        return np.trapezoid(r[m] ** 2 * spherical_jn(lp, k_inv_ang * r[m] * BOHR) * chi[m], r[m])

    def channel(self, sp, ichi, lp, kn):
        """Complex radial factor of one outgoing channel l' at |k_f| = kn (1/A)."""
        if self.final.kind == "pw":
            d = math.radians(self.final.phase_shifts_deg.get(lp, 0.0))
            return self._radial_pw(sp, ichi, lp, kn) * np.exp(1j * d)
        kb = kn * BOHR
        e = round((kb ** 2 * RY + self.final.v0_eV) * 4) / 4  # eV, cached on a 0.25 eV grid
        key = (sp, lp, e)
        if key not in self._cache:
            self._cache[key] = self.cont[sp].solve(lp, e, rmt=self.final.rmt_emitter.get(sp))
        d, u = self._cache[key]
        r = self.rad[sp]["r"]
        chi = self.chis[sp][ichi]["chi"]
        k = math.sqrt(e / RY)
        return np.trapezoid(r[1:] ** 2 * u[1:] / (k * r[1:]) * chi[1:], r[1:]) * np.exp(1j * d)

    # --- emitter amplitudes ----------------------------------------------------------------
    def T_dirs(self, sp, kn, dirs):
        """T[cart, ndir, ichi, m]: amplitude per polarization component into unit directions ``dirs``."""
        dirs = np.atleast_2d(dirs)
        th = np.arccos(np.clip(dirs[:, 2], -1, 1))
        ph = np.arctan2(dirs[:, 1], dirs[:, 0])
        out = np.zeros((3, len(dirs), self.nchi, 2 * self.lmax + 1), complex)
        for ic, c in enumerate(self.chis[sp]):
            l = c["l"]
            for lp in (l - 1, l + 1):
                if lp < 0:
                    continue
                Bc = self.channel(sp, ic, lp, kn) * (-1j) ** lp
                for mp in range(-lp, lp + 1):
                    Yk = ylm(lp, mp, th, ph)
                    for m in range(-l, l + 1):
                        for cc in range(3):
                            g = self.G[cc].get((lp, mp, l, m), 0.0)
                            if g != 0:
                                out[cc, :, ic, m + self.lmax] += 4 * np.pi * Bc * Yk * g
            out[:, :, ic] *= (-1) ** l  # QE atomic functions carry i^l in G space
        return out

    def _kf(self, kpar, ekin, face):
        kz2 = KF2_PER_EV * ekin - kpar[0] ** 2 - kpar[1] ** 2
        if kz2 <= 0:
            return None
        return np.array([kpar[0], kpar[1], face * math.sqrt(kz2)])

    def _damping(self, face):
        z = self.tau[:, 2]
        depth = (z.max() - z) if face > 0 else (z - z.min())
        return np.exp(-depth / (2 * self.mfp))

    def amplitudes(self, A, kpar, Eb, pols: dict, *, face: int = +1):
        """Direct (no scattering) M[pol, band, spin] for A[band, atom, ichi, m, spin] at in-plane kpar (1/A)."""
        names = list(pols)
        EPS = np.array([pols[p] for p in names])
        ekin = self.hv - self.work + np.asarray(Eb, float)
        out = np.zeros((len(names), len(Eb), 2), complex)
        damp = self._damping(face)
        for n in range(len(Eb)):
            kf = self._kf(kpar, ekin[n], face)
            if kf is None:
                continue
            kn = float(np.linalg.norm(kf))
            kh = kf / kn
            phase = np.exp(-1j * self.tau @ kf) * damp
            for ia, sp in enumerate(self.species):
                T = self.T_dirs(sp, kn, kh[None])[:, 0]  # [3, ichi, m]
                out[:, n] += phase[ia] * np.einsum("pc,cim,ims->ps", EPS, T, A[n, ia])
        return out

    # --- single scattering -----------------------------------------------------------------
    def _neighbours(self):
        if "neigh" in self._cache:
            return self._cache["neigh"]
        tau, nat = self.tau, len(self.tau)
        a1, a2 = self.lattice[0], self.lattice[1]
        rmax = self.final.r_max
        n1 = int(math.ceil(rmax / max(np.linalg.norm(a1), 1e-6))) + 1
        n2 = int(math.ceil(rmax / max(np.linalg.norm(a2), 1e-6))) + 1
        neigh = []
        for j in range(nat):
            lst = []
            for i in range(nat):
                for nx in range(-n1, n1 + 1):
                    for ny in range(-n2, n2 + 1):
                        R = tau[i] + nx * a1 + ny * a2 - tau[j]
                        d = np.linalg.norm(R)
                        if 0.1 < d < rmax:
                            lst.append((self.species[i], R))
            for sp, pos in self.final.extra_atoms:
                R = np.asarray(pos, float) - tau[j]
                if np.linalg.norm(R) < rmax:
                    lst.append((sp, R))
            neigh.append(lst)
        self._cache["neigh"] = neigh
        return neigh

    def _scatter_f(self, sp, e_eV, cth):
        key = ("f", sp, round(e_eV * 4) / 4)
        if key not in self._cache:
            if sp not in self.cont:
                self.cont[sp] = AtomContinuum(self.upf[sp])
            k = math.sqrt(key[2] / RY) / BOHR
            lmax = self.final.lmax_scatter
            rmt = self.final.rmt_scatterer.get(sp, self.final.rmt_emitter.get(sp))
            d = np.array([self.cont[sp].solve(l, key[2], rmt=rmt)[0] for l in range(lmax + 1)])
            self._cache[key] = (k, (2 * np.arange(lmax + 1) + 1) * (np.exp(2j * d) - 1) / (2j * k))
        k, c = self._cache[key]
        return sum(c[l] * eval_legendre(l, cth) for l in range(len(c)))

    def amplitudes_ss(self, A, kpar, Eb, pols: dict, *, face: int = +1, scatter: bool = True):
        """M[pol, band, spin] with plane-wave single scattering by the neighbours of each emitter."""
        names = list(pols)
        EPS = np.array([pols[p] for p in names])
        ekin = self.hv - self.work + np.asarray(Eb, float)
        out = np.zeros((len(names), len(Eb), 2), complex)
        damp = self._damping(face)
        neigh = self._neighbours() if scatter else [[] for _ in self.species]
        for n in range(len(Eb)):
            kf = self._kf(kpar, ekin[n], face)
            if kf is None:
                continue
            kn = float(np.linalg.norm(kf))
            kh = kf / kn
            e = (kn * BOHR) ** 2 * RY + self.final.v0_eV
            for j, sp in enumerate(self.species):
                nb = neigh[j]
                dirs = np.vstack([kh] + [R / np.linalg.norm(R) for _, R in nb]) if nb else kh[None]
                T = self.T_dirs(sp, kn, dirs)
                a = np.einsum("pc,cdim,ims->pds", EPS, T, A[n, j])
                Mj = a[:, 0].copy()
                for s_i, (ssp, R) in enumerate(nb):
                    d = float(np.linalg.norm(R))
                    cth = float(np.dot(R, kh) / d)
                    F = self._scatter_f(ssp, e, cth) * np.exp(1j * kn * d * (1 - cth)) * np.exp(-d / (2 * self.mfp)) / d
                    Mj += a[:, 1 + s_i] * F
                out[:, n] += np.exp(-1j * np.dot(self.tau[j], kf)) * damp[j] * Mj
        return out

    def run_amplitudes(self, A, kpar, Eb, pols, *, face=+1):
        if self.final.kind == "ss":
            return self.amplitudes_ss(A, kpar, Eb, pols, face=face, scatter=True)
        return self.amplitudes(A, kpar, Eb, pols, face=face)


# ----------------------------------------------------------------------------- driver
def k_cart_to_inv_ang(k_2pi_alat, alat_ang: float):
    """QE cartesian k (units 2 pi / alat) -> 1/A."""
    return np.asarray(k_2pi_alat, float) * 2 * np.pi / float(alat_ang)


@dataclass
class CutResult:
    k: np.ndarray  # signed |k| along the cut (1/A), length 2*nk when both signs are used
    E: np.ndarray  # band energies [len(k), nb] (eV, relative to E_F)
    I: dict  # pol name -> [len(k), nb] intensities
    bands: np.ndarray  # band indices used
    checks: dict  # symmetry / consistency numbers

    def cd(self):
        return self.I["CP"] - self.I["CM"]


def simulate_cut(
    sim: QEProjARPES,
    proj: np.ndarray,
    E_rel: np.ndarray,
    k_inv_ang: np.ndarray,
    k_indices,
    *,
    pols: dict,
    face: int = +1,
    band_window=(-2.0, 0.5),
    time_reversal: bool = True,
    progress=None,
) -> CutResult:
    """Intensities for the chosen k-points (and their time-reversed partners at -k).

    ``proj[k, iwfc, band]`` complex, ``E_rel[k, band]`` in eV relative to E_F, ``k_inv_ang[k, 3]``.
    """
    k_indices = list(k_indices)
    nb_all = E_rel.shape[1]
    sel = np.where((E_rel[k_indices].max(0) > band_window[0]) & (E_rel[k_indices].min(0) < band_window[1]))[0]
    bands = np.array(kramers_whole(sel, nb_all) if sim.spinor else sorted(sel), int)
    if len(bands) == 0:
        raise ValueError("no bands in the energy window")
    names = list(pols)
    nat = len(sim.species)
    rows_k, rows_E, rows_I = [], [], {p: [] for p in names}
    for i, ik in enumerate(k_indices):
        kpar = k_inv_ang[ik, :2]
        Ap = to_lms(proj[ik][:, bands].T, sim.states, nat, sim.nchi, sim.lmax)
        variants = [(Ap, +1)]
        if time_reversal:
            variants.append((time_reverse(Ap, sim.lmax), -1))
        for A, sg in variants:
            M = sim.run_amplitudes(A, sg * kpar, E_rel[ik, bands], pols, face=face)
            I = (np.abs(M) ** 2).sum(-1)  # [pol, band]
            rows_k.append(sg * float(np.linalg.norm(kpar)) if sg > 0 or np.linalg.norm(kpar) > 0 else 0.0)
            rows_E.append(E_rel[ik, bands])
            for ip, p in enumerate(names):
                rows_I[p].append(I[ip])
        if progress is not None:
            progress(i + 1, len(k_indices))
    order = np.argsort(rows_k, kind="stable")
    k = np.array(rows_k)[order]
    E = np.array(rows_E)[order]
    I = {p: np.array(v)[order] for p, v in rows_I.items()}
    return CutResult(k=k, E=E, I=I, bands=bands, checks=consistency_checks(k, I))


def consistency_checks(k, I: dict) -> dict:
    """CP + CM = LH + LV, and evenness / oddness about k = 0 when both signs are present."""
    out = {}
    if all(p in I for p in ("LH", "LV", "CP", "CM")):
        s1 = I["CP"] + I["CM"]
        s2 = I["LH"] + I["LV"]
        out["cp_cm_vs_lh_lv"] = float(np.abs(s1 - s2).max() / max(np.abs(s2).max(), 1e-300))
    k = np.asarray(k)
    neg = np.where(k < 0)[0]
    if neg.size:
        pos_of = {}
        for i, kv in enumerate(k):
            pos_of.setdefault(round(abs(float(kv)), 9), {})[np.sign(kv) >= 0] = i
        pairs = [(d[True], d[False]) for d in pos_of.values() if True in d and False in d]
        if pairs:
            ip = np.array([a for a, _ in pairs])
            im = np.array([b for _, b in pairs])
            for p in ("LH", "LV"):
                if p in I:
                    v = I[p]
                    out[f"{p}_even_residual"] = float(np.abs(v[ip] - v[im]).max() / max(np.abs(v).max(), 1e-300))
            if "CP" in I and "CM" in I:
                cd = I["CP"] - I["CM"]
                out["CD_odd_residual"] = float(np.abs(cd[ip] + cd[im]).max() / max(np.abs(cd).max(), 1e-300))
    return out


def broaden_cut(
    res: CutResult,
    E_grid: np.ndarray,
    *,
    gauss_sigma_eV: float = 0.03,
    lorentz_gamma_eV: float = 0.03,
    temperature_K: float = 20.0,
    energy_shift_eV: float = 0.0,
    k_scale: float = 1.0,
    k_origin: float = 0.0,
    pols=None,
) -> dict:
    """Per-band intensities -> I(E, k) maps: Lorentzian (band) * Gaussian (resolution) * Fermi cutoff.

    Returns ``{"k": k_axis, "E": E_grid, "maps": {pol: I[nE, nk]}}``; the rigid shift moves bands by
    ``energy_shift_eV``, the k axis is ``k_origin + k_scale * k``.
    """
    pols = pols or list(res.I)
    E_grid = np.asarray(E_grid, float)
    dE = float(np.median(np.diff(E_grid))) if E_grid.size > 1 else 0.01
    k_axis = k_origin + k_scale * res.k
    kT = 8.617333262e-5 * max(temperature_K, 1e-3)
    fermi = 1.0 / (1.0 + np.exp(np.clip(E_grid / kT, -200, 200)))
    g = max(lorentz_gamma_eV, 1e-4)
    maps = {}
    # Gaussian kernel in grid units
    sig = max(gauss_sigma_eV, 1e-6)
    nker = int(min(4 * sig / dE, E_grid.size // 2)) if dE > 0 else 0
    if nker > 0:
        xk = np.arange(-nker, nker + 1) * dE
        ker = np.exp(-0.5 * (xk / sig) ** 2)
        ker /= ker.sum()
    else:
        ker = None
    for p in pols:
        out = np.zeros((E_grid.size, len(res.k)))
        for ik in range(len(res.k)):
            e0 = res.E[ik] + energy_shift_eV
            w = res.I[p][ik]
            out[:, ik] = np.sum(w[None, :] * (g / np.pi) / ((E_grid[:, None] - e0[None, :]) ** 2 + g ** 2), axis=1)
        out *= fermi[:, None]
        if ker is not None:
            out = np.apply_along_axis(lambda col: np.convolve(col, ker, mode="same"), 0, out)
        maps[p] = out
    return {"k": k_axis, "E": E_grid, "maps": maps}
