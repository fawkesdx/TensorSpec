"""Extra pw.x options for slabs: 2D Coulomb cutoff, DFT+U, gate doping, UPF helpers.

Pure Python (no Qt). Everything here is material-agnostic; the values are read from the
structure and from the UPF files in the pseudopotential directory.

QE 7.x facts used here (INPUT_PW):
  * ``assume_isolated = '2D'`` lives in &SYSTEM and needs the slab centred at z = c/2 with
    vacuum above and below (c > 2 x slab thickness is the usual rule of thumb).
  * ``gate`` is a &CONTROL flag; ``tot_charge``, ``zgate`` (fraction of c, in ]0,1[),
    ``relaxz`` and ``block`` are &SYSTEM variables. ``tot_charge > 0`` means electrons were
    removed from the cell.
  * The ``HUBBARD {ortho-atomic}`` card takes rows ``U <species>-<manifold> <value eV>`` with
    the manifold written as principal quantum number + l letter (``5d``), which pw.x matches
    against the ``label`` of a ``PP_CHI`` wavefunction in the UPF file.
  * With fully relativistic pseudopotentials and Hubbard U, pw.x stops in ``average_pp``
    unless ``lspinorb = .true.``; :func:`check_hubbard_pseudos` enforces that.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from pymatgen.core import Structure

L_LETTER = {0: "s", 1: "p", 2: "d", 3: "f"}
L_OF_LETTER = {v: k for k, v in L_LETTER.items()}
_CM2_PER_A2 = 1e-16  # 1 Å^2 = 1e-16 cm^2


# --------------------------------------------------------------------------- UPF helpers
def _read_head(path: str, n_bytes: int = 400_000) -> str:
    with open(path, "r", errors="ignore") as f:
        return f.read(n_bytes)


def upf_is_fully_relativistic(path: str) -> bool:
    """True when the UPF header says ``relativistic="full"`` (or the name says FR / REL)."""
    head = _read_head(path, 60_000)
    m = re.search(r'relativistic\s*=\s*"\s*(\w+)', head)
    if m:
        return m.group(1).lower().startswith("full")
    name = os.path.basename(path).upper()
    return "FR" in name or "REL" in name


def upf_z_valence(path: str) -> float:
    """Valence charge of the pseudopotential (``z_valence`` in PP_HEADER)."""
    head = _read_head(path, 60_000)
    m = re.search(r'z_valence\s*=\s*"\s*([-\d.Ee+]+)', head)
    if not m:
        m = re.search(r"([-\d.Ee+]+)\s+Z valence", head)
    if not m:
        raise ValueError(f"No z_valence in {path}")
    return float(m.group(1))


def upf_chi_labels(path: str) -> list[dict]:
    """``PP_CHI`` wavefunctions of a UPF file: ``[{index, label, l, n, j}]``.

    Labels like ``5D`` come from the UPF when present (pslibrary / GBRV); ONCVPSP files
    carry no label, so one is built from ``PP_RELWFC`` (``nn``, ``lchi``) or from the
    ONCVPSP input configuration in PP_INFO.
    """
    text = open(path, "r", errors="ignore").read()
    chis: list[dict] = []
    for m in re.finditer(r"<PP_CHI\.(\d+)([^>]*)>", text):
        idx = int(m.group(1))
        attrs = m.group(2)
        lab = re.search(r'label\s*=\s*"(\w+)"', attrs)
        l_m = re.search(r'\bl\s*=\s*"(\d+)"', attrs)
        n_m = re.search(r'\bn\s*=\s*"(\d+)"', attrs)
        chis.append(
            {
                "index": idx,
                "label": lab.group(1) if lab else "",
                "l": int(l_m.group(1)) if l_m else None,
                "n": int(n_m.group(1)) if n_m else None,
                "j": None,
            }
        )
    rel = {
        int(i): (int(l), float(j), int(nn))
        for i, l, j, nn in re.findall(
            r'<PP_RELWFC\.\d+[^>]*index="(\d+)"[^>]*lchi="(\d+)"[^>]*jchi="([\d.Ee+-]+)"[^>]*nn="(\d+)"',
            text,
        )
    }
    # ONCVPSP input block: valence shells in order (n l f ...) after the core shells
    valence_shells: list[tuple[int, int]] = []
    m_cfg = re.search(r"# atsym\s+z\s+nc\s+nv.*?\n(.*?)\n#\s*\n#\s*n\s+l\s+f.*?\n(.*?)\n#", text, re.S)
    if m_cfg:
        try:
            nc = int(m_cfg.group(1).split()[2])
            rows = [r.split() for r in m_cfg.group(2).splitlines() if r.strip()]
            shells = [(int(r[0]), int(r[1])) for r in rows if len(r) >= 3]
            valence_shells = shells[nc:]
        except (ValueError, IndexError):
            valence_shells = []
    for c in chis:
        if c["index"] in rel:
            l, j, nn = rel[c["index"]]
            c["l"] = l if c["l"] is None else c["l"]
            c["j"] = j
            if c["n"] is None:
                c["n"] = nn
        if not c["label"]:
            # ONCVPSP: PP_RELWFC nn is the ordinal of the valence shell in the input
            # configuration (W: 5s=1, 5p=2, 5d=3, 6s=4)
            n_pr = None
            if valence_shells and c["n"] is not None and 0 < c["n"] <= len(valence_shells):
                n_pr, l_cfg = valence_shells[c["n"] - 1]
                if c["l"] is not None and l_cfg != c["l"]:
                    n_pr = None
            if n_pr is not None and c["l"] is not None:
                c["label"] = f"{n_pr}{L_LETTER.get(c['l'], '?').upper()}"
            elif c["l"] is not None:
                c["label"] = L_LETTER.get(c["l"], "?").upper()
    return chis


def upf_cutoff_hint(path: str) -> dict | None:
    """Cutoff hint (Ry) stored in the UPF, if any.

    pslibrary / SSSP style files print ``Suggested minimum cutoff for wavefunctions``;
    ONCVPSP (PseudoDojo) files carry no in-file hint, so a sidecar JSON
    ``pseudo_hints.json`` in the same directory (``{"W_FR.upf": {"normal": 74}}``,
    values in Ry; keys ``low`` / ``normal`` / ``high``) is consulted instead.
    """
    head = _read_head(path, 120_000)
    m = re.search(r"Suggested minimum cutoff for wavefunctions:\s*([\d.]+)\s*Ry", head)
    out: dict = {}
    if m:
        out["normal"] = float(m.group(1))
        m2 = re.search(r"Suggested minimum cutoff for charge density:\s*([\d.]+)\s*Ry", head)
        if m2:
            out["ecutrho"] = float(m2.group(1))
        out["source"] = "UPF header"
        return out
    import json

    sidecars = [
        (os.path.join(os.path.dirname(os.path.abspath(path)), "pseudo_hints.json"), "pseudo_hints.json"),
        (os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "pseudo_hints.json"), "bundled table"),
    ]
    for sidecar, source in sidecars:
        if not os.path.isfile(sidecar):
            continue
        try:
            with open(sidecar, encoding="utf-8") as f:
                table = json.load(f)
        except (OSError, ValueError):
            continue
        entry = table.get(os.path.basename(path))
        if isinstance(entry, dict):
            out = {k: float(v) for k, v in entry.items() if k in ("low", "normal", "high", "ecutrho")}
            if out:
                out["source"] = source
                return out
        elif isinstance(entry, (int, float)):
            return {"normal": float(entry), "source": source}
    return None


def cutoff_hint_summary(pseudo_files: dict[str, str], ecutwfc: float) -> str:
    """One line per species: ``W: 74 Ry (normal)``; flags cutoffs below the hint."""
    lines = []
    for sym, path in pseudo_files.items():
        hint = upf_cutoff_hint(path)
        if not hint:
            lines.append(f"{sym}: no cutoff hint in {os.path.basename(path)}")
            continue
        ref = hint.get("normal") or hint.get("low") or hint.get("high")
        flag = "  <-- below hint" if ref and ecutwfc < ref - 1e-9 else ""
        parts = [f"{k} {hint[k]:.0f}" for k in ("low", "normal", "high") if k in hint]
        lines.append(f"{sym}: {', '.join(parts)} Ry ({hint.get('source', '')}){flag}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- slab geometry
def slab_geometry(structure: Structure) -> dict:
    """Thickness / vacuum along c (Å) and whether the cell looks like an isolated slab."""
    c = float(structure.lattice.c)
    z = sorted(float(s.coords[2]) for s in structure)
    thickness = z[-1] - z[0] if len(z) > 1 else 0.0
    vacuum = c - thickness
    centre_frac = 0.5 * (z[0] + z[-1]) / c if c else 0.5
    return {
        "c": c,
        "thickness": thickness,
        "vacuum": vacuum,
        "centre_frac": centre_frac,
        "z_min_frac": z[0] / c if c else 0.0,
        "z_max_frac": z[-1] / c if c else 0.0,
    }


def suggest_2d_cutoff(structure: Structure, *, min_c: float = 12.0, min_vacuum: float = 8.0) -> bool:
    """Auto-suggest ``assume_isolated='2D'``: long c and a real vacuum gap."""
    g = slab_geometry(structure)
    return g["c"] > min_c and g["vacuum"] > min_vacuum


def check_2d_cell(structure: Structure, pad: float = 2.0) -> str | None:
    """Warning text when c < 2 x (slab thickness + pad), else None."""
    g = slab_geometry(structure)
    need = 2.0 * (g["thickness"] + pad)
    if g["c"] < need:
        return (
            f"assume_isolated='2D' wants c > 2 x (slab thickness + ~{pad:.0f} Å) = {need:.1f} Å; "
            f"this cell has c = {g['c']:.1f} Å (slab {g['thickness']:.1f} Å). "
            "Enlarge the vacuum in the Crystal suite Stack tab."
        )
    if abs(g["centre_frac"] - 0.5) > 0.1:
        return (
            f"Slab centre is at z = {g['centre_frac']:.2f} c; the 2D cutoff assumes the slab "
            "sits at c/2 with vacuum on both sides."
        )
    return None


# --------------------------------------------------------------------------- DFT+U
@dataclass
class HubbardU:
    species: str  # QE type label (``W`` or ``Fe_up``)
    manifold: str  # ``5d``
    u_ev: float

    def row(self) -> str:
        return f"U {self.species}-{self.manifold.lower()} {float(self.u_ev):g}"


def hubbard_card(entries: Sequence[HubbardU], projector: str = "ortho-atomic") -> str:
    """``HUBBARD {ortho-atomic}`` card text (empty string when no entries)."""
    rows = [e.row() for e in entries if e is not None and float(e.u_ev) != 0.0]
    if not rows:
        return ""
    return f"HUBBARD {{{projector}}}\n" + "\n".join(rows) + "\n"


def resolve_hubbard_manifold(upf_path: str, manifold: str) -> str:
    """Match ``manifold`` (``5d`` / ``5D`` / ``d``) to a PP_CHI label case-insensitively.

    Returns the manifold in QE spelling (``5d``). Raises ValueError listing the available
    labels when there is no match.
    """
    chis = upf_chi_labels(upf_path)
    labels = [c["label"] for c in chis if c["label"]]
    want = manifold.strip().lower()
    for lab in labels:
        if lab.lower() == want:
            return lab.lower()
    # letter only: pick the highest shell of that l
    if want in L_OF_LETTER:
        cands = [lab for lab in labels if lab.lower().endswith(want) and lab[:-1].isdigit()]
        if cands:
            return max(cands, key=lambda s: int(s[:-1])).lower()
    raise ValueError(
        f"Manifold '{manifold}' not in {os.path.basename(upf_path)} "
        f"(PP_CHI labels: {', '.join(labels) or 'none'})"
    )


def default_hubbard_manifold(upf_path: str) -> str | None:
    """Highest d (else f, else p) shell of the pseudopotential, as a manifold label."""
    chis = upf_chi_labels(upf_path)
    for l in (2, 3, 1):
        cands = [c["label"] for c in chis if c["l"] == l and c["label"] and c["label"][:-1].isdigit()]
        if cands:
            return max(cands, key=lambda s: int(s[:-1])).lower()
    return None


def check_hubbard_pseudos(
    entries: Sequence[HubbardU],
    pseudo_files: dict[str, str],
    *,
    lspinorb: bool,
) -> None:
    """Refuse DFT+U with fully relativistic UPFs unless the run is a spin-orbit one.

    pw.x (``average_pp``) stops with "Fully relativistic PPs, need spin-orbit calc." in that
    case, for relax.in as well as scf.in.
    """
    if not any(float(e.u_ev) != 0.0 for e in entries):
        return
    if lspinorb:
        return
    fr = [os.path.basename(p) for p in pseudo_files.values() if upf_is_fully_relativistic(p)]
    if fr:
        raise ValueError(
            "DFT+U with fully relativistic pseudopotentials needs lspinorb = .true. "
            f"(pw.x stops in average_pp otherwise). FR files: {', '.join(fr)}. "
            "Switch the magnetic mode to 'Noncollinear + SOC' or use scalar-relativistic UPFs."
        )


# --------------------------------------------------------------------------- gate doping
@dataclass
class GateSpec:
    """Charged-plate (gate) doping of a slab.

    ``carrier_density_cm2`` > 0 adds electrons (n-type); the plate carries the opposite
    charge. ``plate`` is ``above`` (between slab top and the cell top) or ``below``.
    """

    carrier_density_cm2: float
    plate: str = "above"
    relaxz: bool = False
    block: bool = False

    def tot_charge(self, structure: Structure) -> float:
        """``tot_charge`` per cell: electrons added -> negative total charge."""
        area_a2 = float(abs(structure.lattice.matrix[0][0] * structure.lattice.matrix[1][1]
                            - structure.lattice.matrix[0][1] * structure.lattice.matrix[1][0]))
        return -float(self.carrier_density_cm2) * area_a2 * _CM2_PER_A2

    def zgate(self, structure: Structure) -> float:
        """Plate position (fraction of c) halfway between the slab face and the cell boundary."""
        g = slab_geometry(structure)
        if self.plate == "below":
            z = 0.5 * g["z_min_frac"]
        else:
            z = 0.5 * (g["z_max_frac"] + 1.0)
        return min(max(z, 0.02), 0.98)

    def control_flags(self) -> str:
        return "\n  gate = .true."

    def system_flags(self, structure: Structure) -> str:
        return (
            f"\n  tot_charge = {self.tot_charge(structure):.6f}"
            f"\n  zgate = {self.zgate(structure):.4f}"
            f"\n  relaxz = {'.true.' if self.relaxz else '.false.'}"
            f"\n  block = {'.true.' if self.block else '.false.'}"
        )


# --------------------------------------------------------------------------- bundle
@dataclass
class QEExtras:
    """Options added to every pw.x input of a run (scf / relax / nscf / bands)."""

    assume_isolated_2d: bool = False
    hubbard: list[HubbardU] = field(default_factory=list)
    hubbard_projector: str = "ortho-atomic"
    gate: GateSpec | None = None

    def system_flags(self, structure: Structure) -> str:
        out = ""
        if self.assume_isolated_2d:
            out += "\n  assume_isolated = '2D'"
        if self.gate is not None:
            out += self.gate.system_flags(structure)
        return out

    def control_flags(self) -> str:
        return self.gate.control_flags() if self.gate is not None else ""

    def cards(self) -> str:
        return hubbard_card(self.hubbard, self.hubbard_projector)

    def to_meta(self) -> dict:
        return {
            "assume_isolated_2d": bool(self.assume_isolated_2d),
            "hubbard": [
                {"species": h.species, "manifold": h.manifold, "u_ev": float(h.u_ev)}
                for h in self.hubbard
            ],
            "hubbard_projector": self.hubbard_projector,
            "gate": (
                {
                    "carrier_density_cm2": float(self.gate.carrier_density_cm2),
                    "plate": self.gate.plate,
                    "relaxz": bool(self.gate.relaxz),
                    "block": bool(self.gate.block),
                }
                if self.gate is not None
                else None
            ),
        }

    @classmethod
    def from_meta(cls, meta: dict | None) -> "QEExtras":
        meta = meta or {}
        gate = meta.get("gate")
        return cls(
            assume_isolated_2d=bool(meta.get("assume_isolated_2d", False)),
            hubbard=[HubbardU(h["species"], h["manifold"], float(h["u_ev"])) for h in meta.get("hubbard", [])],
            hubbard_projector=meta.get("hubbard_projector", "ortho-atomic"),
            gate=GateSpec(
                float(gate["carrier_density_cm2"]),
                gate.get("plate", "above"),
                bool(gate.get("relaxz", False)),
                bool(gate.get("block", False)),
            )
            if gate
            else None,
        )


# --------------------------------------------------------------------------- nbnd
def valence_electrons(structure: Structure, pseudo_files: dict[str, str]) -> float:
    """Total valence electrons of the cell from the UPF ``z_valence`` of each species."""
    total = 0.0
    for site in structure:
        sym = site.specie.symbol
        if sym not in pseudo_files:
            raise KeyError(f"No pseudopotential file for {sym}")
        total += upf_z_valence(pseudo_files[sym])
    return total


def nbnd_suggestion(n_electrons: float, *, spinor: bool, margin: float = 0.2, extra: int = 4) -> int:
    """Bands to compute: occupied (``N_e`` spinor bands with SOC, ``N_e/2`` otherwise) plus
    a 20 % margin and a few extra for smearing / unoccupied states."""
    occ = n_electrons if spinor else n_electrons / 2.0
    return int(round(occ * (1.0 + margin))) + extra


def pseudo_files_for(structure: Structure, pseudo_dir: str, pick) -> dict[str, str]:
    """Map species symbol -> UPF path using a picker ``pick(symbol) -> filename``."""
    out = {}
    for el in structure.composition.elements:
        out[el.symbol] = os.path.join(pseudo_dir, pick(el.symbol))
    return out
