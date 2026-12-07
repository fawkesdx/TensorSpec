"""Work function from a QE slab run and a two-sheet charge-transfer estimate (no Qt).

Work function
-------------
``pp.x`` with ``plot_num = 11`` writes the electrostatic potential (ionic + Hartree);
``average.x`` planar-averages it along z into ``avg.dat`` (columns: z [bohr], planar
average [Ry], macroscopic average [Ry]). The work function is

    WF = V_vacuum - E_F

With ``assume_isolated = '2D'`` the Coulomb cutoff pins the vacuum level to zero between
the slab and the cutoff plane (the cell boundary), beyond which ``pp.x`` shows an
unphysical rise. So the vacuum level is read midway between the slab faces and the cell
boundaries (c/4 and 3c/4 for a slab centred at c/2). Without the cutoff the vacuum level
is the plateau of the macroscopic average farthest from the slab.

Charge transfer between two sheets
----------------------------------
Two sheets with work functions WF_A < WF_B exchange ``n`` electrons per unit area (from
A to B) until the Fermi levels line up:

    dWF = WF_B - WF_A = dmu_A(n) + dmu_B(n) + e n d / (eps0 eps_r)

where each sheet's chemical-potential shift is either Dirac-like (graphene,
``hbar v_F sqrt(pi n)``) or linear in a density of states (``n / D(E_F)``), and the last
term is the interlayer capacitor. ``solve_charge_transfer`` solves this by bisection and
also reports the interlayer field ``e n / (eps0 eps_r)``.
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass

import numpy as np

RY_TO_EV = 13.605693123
BOHR_TO_ANG = 0.529177210903
HBAR_EV_S = 6.582119569e-16  # eV s
E_CHARGE = 1.602176634e-19  # C
EPS0 = 8.8541878128e-12  # F/m


# --------------------------------------------------------------------------- parsing
def parse_average_dat(path: str):
    """Return ``(z_bohr, v_planar_ry, v_macro_ry)`` from an ``average.x`` output file."""
    data = np.loadtxt(path)
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError(f"{path}: expected columns z, V_planar[, V_macro]")
    z = data[:, 0]
    v = data[:, 1]
    vm = data[:, 2] if data.shape[1] >= 3 else v.copy()
    return z, v, vm


def read_assume_isolated(scf_in_path: str) -> bool | None:
    """True / False if ``assume_isolated`` is set to 2D / something else; None if absent or unreadable."""
    try:
        text = open(scf_in_path).read()
    except OSError:
        return None
    m = re.search(r"assume_isolated\s*=\s*'([^']*)'", text, re.IGNORECASE)
    if not m:
        return False
    return m.group(1).strip().lower() == "2d"


def read_fermi(out_path: str) -> float | None:
    try:
        text = open(out_path).read()
    except OSError:
        return None
    hits = re.findall(r"the Fermi energy is\s+([-\d.]+)\s*ev", text)
    return float(hits[-1]) if hits else None


# --------------------------------------------------------------------------- vacuum level
def _window_mask(z, centre, half_width):
    """Periodic window |z - centre| < half_width on a grid spanning [0, L)."""
    L = float(z.max())
    d = np.abs((z - centre + 0.5 * L) % L - 0.5 * L)
    return d < half_width


def vacuum_level(
    z,
    v,
    *,
    assume_2d: bool = True,
    slab_range=None,
    window: float = 0.03,
):
    """Vacuum level (same units as ``v``) and its flatness over the sampling window.

    ``slab_range`` is the slab's fractional (z_min, z_max) in the cell; when omitted the
    slab is taken to be centred at c/2 (the sampling windows then sit at c/4 and 3c/4).
    For ``assume_2d`` both gaps between slab and cell boundary are sampled; otherwise the
    middle of the (periodic) vacuum gap is used. Returns ``(value, flatness, mask)``.
    """
    z = np.asarray(z, float)
    v = np.asarray(v, float)
    L = float(z.max())
    if slab_range is None:
        lo, hi = 0.5, 0.5  # slab centred at c/2 -> windows at c/4 and 3c/4
    else:
        lo, hi = float(slab_range[0]), float(slab_range[1])
    half = window * L
    if assume_2d:
        # midpoints between slab faces and the cell boundaries (cutoff planes)
        mask = _window_mask(z, 0.5 * lo * L, half) | _window_mask(z, 0.5 * (hi + 1.0) * L, half)
    else:
        gap_mid = (hi + (lo + 1.0)) / 2.0  # middle of the periodic vacuum gap above the slab
        mask = _window_mask(z, (gap_mid % 1.0) * L, half)
    if not mask.any():
        raise ValueError("vacuum window is empty; check slab_range / window")
    return float(np.mean(v[mask])), float(np.ptp(v[mask])), mask


@dataclass
class WorkFunctionResult:
    fermi_ev: float
    vacuum_ev: float
    flatness_ev: float
    assume_2d: bool
    z_ang: np.ndarray
    v_ev: np.ndarray
    v_macro_ev: np.ndarray
    sources: dict

    @property
    def work_function_ev(self) -> float:
        return self.vacuum_ev - self.fermi_ev

    def summary(self) -> str:
        mode = "2D cutoff (vacuum pinned to 0)" if self.assume_2d else "periodic slab (plateau)"
        return (
            f"Work function = {self.work_function_ev:.3f} eV\n"
            f"E_F = {self.fermi_ev:.4f} eV, vacuum level = {self.vacuum_ev:.4f} eV "
            f"(flat to {1000 * self.flatness_ev:.0f} meV), {mode}"
        )


def work_function(
    out_dir: str,
    *,
    avg_file: str = "avg.dat",
    scf_out: str = "scf.out",
    scf_in: str = "scf.in",
    assume_2d: bool | None = None,
    slab_range=None,
    fermi_ev: float | None = None,
) -> WorkFunctionResult:
    """Read ``avg.dat`` + ``scf.out`` from a run folder and return the work function."""
    avg_path = os.path.join(out_dir, avg_file)
    if not os.path.isfile(avg_path):
        raise FileNotFoundError(f"{avg_path} not found (run pp.x plot_num=11 and average.x first)")
    z, v, vm = parse_average_dat(avg_path)
    if fermi_ev is None:
        fermi_ev = read_fermi(os.path.join(out_dir, scf_out))
    if fermi_ev is None:
        raise ValueError(f"no Fermi energy in {os.path.join(out_dir, scf_out)}")
    if assume_2d is None:
        flag = read_assume_isolated(os.path.join(out_dir, scf_in))
        assume_2d = bool(flag)
    v_ev = v * RY_TO_EV
    vm_ev = vm * RY_TO_EV
    vac, flat, _ = vacuum_level(z, vm_ev if not assume_2d else v_ev, assume_2d=assume_2d, slab_range=slab_range)
    return WorkFunctionResult(
        fermi_ev=float(fermi_ev),
        vacuum_ev=vac,
        flatness_ev=flat,
        assume_2d=assume_2d,
        z_ang=z * BOHR_TO_ANG,
        v_ev=v_ev,
        v_macro_ev=vm_ev,
        sources={"avg": avg_path, "scf_out": os.path.join(out_dir, scf_out)},
    )


# --------------------------------------------------------------------------- charge transfer
@dataclass
class SheetModel:
    """Chemical-potential shift of one sheet for ``n`` added electrons per cm².

    ``v_fermi_m_s``: Dirac cone (graphene ~1e6 m/s) -> dmu = hbar v_F sqrt(pi n).
    ``dos_per_ev_cm2``: linear -> dmu = n / D(E_F).  Both None -> metallic (no shift).
    """

    v_fermi_m_s: float | None = None
    dos_per_ev_cm2: float | None = None
    label: str = "sheet"

    def shift_ev(self, n_cm2: float) -> float:
        n = abs(float(n_cm2))
        out = 0.0
        if self.v_fermi_m_s:
            n_m2 = n * 1e4
            out += HBAR_EV_S * self.v_fermi_m_s * math.sqrt(math.pi * n_m2)
        if self.dos_per_ev_cm2:
            out += n / self.dos_per_ev_cm2
        return out


@dataclass
class ChargeTransferResult:
    n_cm2: float
    donor: str
    acceptor: str
    shift_donor_ev: float
    shift_acceptor_ev: float
    field_v_per_nm: float
    capacitor_ev: float
    delta_wf_ev: float
    residual_ev: float

    def summary(self) -> str:
        return (
            f"dWF = {self.delta_wf_ev:.3f} eV -> n = {self.n_cm2:.3g} e/cm² transferred "
            f"from {self.donor} to {self.acceptor}\n"
            f"shift {self.donor}: {1000 * self.shift_donor_ev:.1f} meV, shift {self.acceptor}: "
            f"{1000 * self.shift_acceptor_ev:.1f} meV, capacitor: {1000 * self.capacitor_ev:.1f} meV\n"
            f"interlayer field: {self.field_v_per_nm:.3f} V/nm (residual {1000 * self.residual_ev:.2g} meV)"
        )


def solve_charge_transfer(
    wf_a_ev: float,
    wf_b_ev: float,
    sheet_a: SheetModel,
    sheet_b: SheetModel,
    *,
    d_nm: float,
    eps_r: float = 1.0,
    n_max_cm2: float = 1e15,
    tol_ev: float = 1e-9,
) -> ChargeTransferResult:
    """Electrons per cm² moving from the lower-WF sheet to the higher-WF sheet."""
    delta = float(wf_b_ev - wf_a_ev)
    if delta >= 0:
        donor, acceptor = sheet_a, sheet_b
    else:
        donor, acceptor = sheet_b, sheet_a
    dwf = abs(delta)
    d_m = float(d_nm) * 1e-9
    cap_coef = E_CHARGE * d_m / (EPS0 * float(eps_r))  # eV per (electron/m²)

    def total(n):
        return donor.shift_ev(n) + acceptor.shift_ev(n) + cap_coef * n * 1e4

    lo, hi = 0.0, float(n_max_cm2)
    if total(hi) < dwf:
        raise ValueError("dWF not reachable below n_max; increase n_max_cm2 or check inputs")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if total(mid) < dwf:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12 * max(hi, 1.0) or abs(total(mid) - dwf) < tol_ev:
            break
    n = 0.5 * (lo + hi)
    return ChargeTransferResult(
        n_cm2=n,
        donor=donor.label,
        acceptor=acceptor.label,
        shift_donor_ev=donor.shift_ev(n),
        shift_acceptor_ev=acceptor.shift_ev(n),
        field_v_per_nm=E_CHARGE * n * 1e4 / (EPS0 * float(eps_r)) * 1e-9,
        capacitor_ev=cap_coef * n * 1e4,
        delta_wf_ev=delta,
        residual_ev=total(n) - dwf,
    )
