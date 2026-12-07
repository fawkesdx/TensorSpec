import os
import re
import shutil
from pymatgen.core import Structure

from tensorspec.core.dft.magnetic_spec import MagneticSpec
from tensorspec.core.dft.qe_options import QEExtras, check_hubbard_pseudos

IF_POS_FREE = (1, 1, 1)
IF_POS_FIXED = (0, 0, 0)
IF_POS_Z_ONLY = (0, 0, 1)

#: Selective-dynamics modes understood by :func:`build_if_pos_mask`.
IF_POS_MODES = (
    "none",
    "fix_reference",
    "fix_bottom",
    "fix_species",
    "z_only",
    "z_only_species",
    "z_only_layer",
)


def _resolve_magnetic(magnetic: MagneticSpec | None, use_soc: bool) -> MagneticSpec:
    if magnetic is not None:
        return magnetic
    return MagneticSpec.from_use_soc(use_soc)


def _layer_mask(structure: Structure, layer: int) -> list[bool]:
    tags = structure.site_properties.get("layer_tag")
    if not tags:
        raise ValueError("Structure lacks layer_tag site properties.")
    suffix = f"_L{layer}"
    return [str(tag).endswith(suffix) for tag in tags]


def build_if_pos_mask(
    structure: Structure,
    mode: str,
    *,
    ref_layer: int = 1,
    z_tol: float = 0.02,
    species: str | None = None,
) -> list[tuple[int, int, int]] | None:
    """Build QE selective-dynamics if_pos list (one triple per site).

    mode:
      ``none``            all atoms free
      ``fix_reference``   stack layer ``ref_layer`` (``layer_tag`` ``_L<n>``) fixed
      ``fix_bottom``      atoms at the minimum fractional z fixed
      ``fix_species``     every atom of ``species`` fixed
      ``z_only``          every atom moves along z only (0 0 1)
      ``z_only_species``  atoms of ``species`` move along z only, the rest are free
      ``z_only_layer``    atoms of stack layer ``ref_layer`` move along z only
    """
    if mode in (None, "", "none"):
        return None
    if mode == "fix_bottom":
        z_vals = [float(site.frac_coords[2]) for site in structure]
        z_min = min(z_vals)
        return [
            IF_POS_FIXED if abs(z - z_min) <= z_tol else IF_POS_FREE for z in z_vals
        ]
    if mode == "fix_reference":
        sel = _layer_mask(structure, ref_layer)
        return [IF_POS_FIXED if s else IF_POS_FREE for s in sel]
    if mode == "z_only_layer":
        sel = _layer_mask(structure, ref_layer)
        return [IF_POS_Z_ONLY if s else IF_POS_FREE for s in sel]
    if mode == "z_only":
        return [IF_POS_Z_ONLY for _ in structure]
    if mode in ("fix_species", "z_only_species"):
        if not species:
            raise ValueError(f"if_pos mode {mode!r} needs a species symbol.")
        flag = IF_POS_FIXED if mode == "fix_species" else IF_POS_Z_ONLY
        return [
            flag if site.specie.symbol == species else IF_POS_FREE for site in structure
        ]
    raise ValueError(f"Unknown if_pos mode: {mode!r}")


class QEInputGenerator:
    """
    Core physics/math engine for generating Quantum Espresso (pw.x) and Wannier90 inputs.
    Zero GUI dependencies. Operates entirely independently of local executables.
    """
    def __init__(self, structure: Structure):
        self.structure = structure
        self.prefix = "tensorspec_run"
        self.app_pseudo_dir = "./pseudo"

    def apply_structure(self, structure: Structure) -> None:
        """Replace the working structure (e.g. after ionic relaxation)."""
        self.structure = structure

    def _pick_pseudo(self, base_symbol: str, *, use_fr: bool) -> str:
        pattern = re.compile(rf"^{base_symbol}[._].*\.upf$", re.IGNORECASE)
        element_files = [f for f in os.listdir(self.app_pseudo_dir) if pattern.match(f)]
        if not element_files:
            raise FileNotFoundError(
                f"Missing pseudopotential for {base_symbol}! "
                f"Please place a {base_symbol} UPF file in '{self.app_pseudo_dir}'."
            )
        if use_fr:
            for f in element_files:
                if "FR" in f.upper() or "REL" in f.upper():
                    return f
            raise ValueError(
                f"SOC is enabled, but no FR or REL pseudopotential found for {base_symbol}!"
            )
        for f in element_files:
            if "FR" not in f.upper() and "REL" not in f.upper():
                return f
        return element_files[0]

    def pseudo_files(self, magnetic: MagneticSpec | None = None, use_soc: bool = False) -> dict[str, str]:
        """Species symbol -> UPF path that the inputs will use (no copy)."""
        mag = _resolve_magnetic(magnetic, use_soc)
        out = {}
        for el in self.structure.composition.elements:
            out[el.symbol] = os.path.join(
                self.app_pseudo_dir, self._pick_pseudo(el.symbol, use_fr=mag.uses_fr_pseudos)
            )
        return out

    def _generate_atomic_species(
        self,
        out_dir: str,
        use_soc: bool = False,
        magnetic: MagneticSpec | None = None,
    ) -> str:
        """Unique QE types → UPF. AFM may emit Fe_up / Fe_dn sharing one Fe UPF."""
        mag = _resolve_magnetic(magnetic, use_soc)
        species_lines = []
        os.makedirs(self.app_pseudo_dir, exist_ok=True)
        run_pseudo_dir = os.path.join(out_dir, "pseudo")
        os.makedirs(run_pseudo_dir, exist_ok=True)

        type_labels = mag.unique_types(self.structure)

        mass_by_sym = {el.symbol: float(el.atomic_mass) for el in self.structure.composition.elements}
        for label in type_labels:
            base = mag.base_symbol(label)
            mass = mass_by_sym.get(base)
            if mass is None:
                # rare: label base not in composition (should not happen)
                from pymatgen.core import Element

                mass = float(Element(base).atomic_mass)
            pseudo_name = self._pick_pseudo(base, use_fr=mag.uses_fr_pseudos)
            src = os.path.join(self.app_pseudo_dir, pseudo_name)
            dst = os.path.join(run_pseudo_dir, pseudo_name)
            if os.path.abspath(src) != os.path.abspath(dst):
                shutil.copy2(src, dst)
            species_lines.append(f" {label}  {mass:.4f}  {pseudo_name}")

        return "\n".join(species_lines)

    def _generate_explicit_kpoints(self, kmesh: tuple) -> list:
        """Generates the full unreduced k-point grid to 10 decimal places."""
        kpts = []
        for x in range(kmesh[0]):
            for y in range(kmesh[1]):
                for z in range(kmesh[2]):
                    kpts.append(f"  {x/kmesh[0]:.10f}  {y/kmesh[1]:.10f}  {z/kmesh[2]:.10f}")
        return kpts

    def _vdw_system_flag(self, vdw_dft_d3: bool) -> str:
        """Optional DFT-D3 correction for layered vdW systems."""
        return "\n  vdw_corr = 'dft-d3'" if vdw_dft_d3 else ""

    def _extras_blocks(self, extras: QEExtras | None, mag: MagneticSpec) -> tuple[str, str, str]:
        """(&CONTROL lines, &SYSTEM lines, trailing cards) from :class:`QEExtras`.

        Also enforces the FR-pseudopotential + Hubbard rule (pw.x stops in ``average_pp``
        otherwise), for every pw.x input including relax.in.
        """
        if extras is None:
            return "", "", ""
        if extras.hubbard:
            try:
                files = self.pseudo_files(mag)
            except (FileNotFoundError, ValueError):
                files = {}
            check_hubbard_pseudos(extras.hubbard, files, lspinorb=mag.use_soc)
        return extras.control_flags(), extras.system_flags(self.structure), extras.cards()

    # NOTE: GPU builds of pw.x use the GPU automatically; there is no ``use_gpu`` input
    # variable in INPUT_PW (QE 7.x). ``use_gpu`` is accepted for API compatibility and
    # only influences the run script (CUDA_VISIBLE_DEVICES), never the namelists.

    def write_scf_input(
        self,
        out_dir: str,
        ecutwfc: float = 60.0,
        ecutrho: float = 240.0,
        kmesh: tuple = (6, 6, 6),
        use_soc: bool = False,
        use_gpu: bool = False,
        vdw_dft_d3: bool = False,
        magnetic: MagneticSpec | None = None,
        extras: QEExtras | None = None,
        nbnd: int | None = None,
    ):
        """Generates the main self-consistent field (SCF) input file."""
        os.makedirs(out_dir, exist_ok=True)
        scf_path = os.path.join(out_dir, "scf.in")
        mag = _resolve_magnetic(magnetic, use_soc)

        ibrav = 0
        nat = len(self.structure)
        type_labels = mag.unique_types(self.structure)
        ntyp = len(type_labels)

        atomic_species_str = self._generate_atomic_species(out_dir, use_soc, magnetic=mag)
        mag_flags = mag.system_flags(type_labels)
        vdw_flags = self._vdw_system_flag(vdw_dft_d3)
        ctrl_extra, sys_extra, cards = self._extras_blocks(extras, mag)
        nbnd_flag = f"\n  nbnd = {int(nbnd)}" if nbnd else ""
        # Magnetic Mn SCF diverges at the non-magnetic mixing_beta = 0.7.
        mixing_beta = 0.3 if mag.mode in ("collinear", "afm") else 0.7

        scf_content = f"""&CONTROL
  calculation = 'scf'
  prefix = '{self.prefix}'
  outdir = './out/'
  pseudo_dir = './pseudo/'
  wf_collect = .true.{ctrl_extra}
/
&SYSTEM
  ibrav = {ibrav}
  nat = {nat}
  ntyp = {ntyp}{nbnd_flag}
  ecutwfc = {ecutwfc}
  ecutrho = {ecutrho}
  occupations = 'smearing'
  smearing = 'marzari-vanderbilt'
  degauss = 0.01{mag_flags}{vdw_flags}{sys_extra}
/
&ELECTRONS
  conv_thr = 1.0d-8
  mixing_beta = {mixing_beta}
/
ATOMIC_SPECIES
{atomic_species_str}

{self._generate_cell_parameters()}

{self._generate_atomic_positions(magnetic=mag)}

K_POINTS {{automatic}}
  {kmesh[0]} {kmesh[1]} {kmesh[2]}  0 0 0
{cards}"""
        with open(scf_path, "w") as f:
            f.write(scf_content)
        return scf_path

    def write_relax_input(
        self,
        out_dir: str,
        *,
        ecutwfc: float = 60.0,
        ecutrho: float = 240.0,
        kmesh: tuple = (6, 6, 6),
        use_soc: bool = False,
        use_gpu: bool = False,
        vdw_dft_d3: bool = False,
        calculation: str = "relax",
        if_pos=None,
        magnetic: MagneticSpec | None = None,
        extras: QEExtras | None = None,
    ) -> str:
        """Generates ionic or variable-cell relaxation input (relax.in)."""
        os.makedirs(out_dir, exist_ok=True)
        relax_path = os.path.join(out_dir, "relax.in")
        mag = _resolve_magnetic(magnetic, use_soc)

        ibrav = 0
        nat = len(self.structure)
        type_labels = mag.unique_types(self.structure)
        ntyp = len(type_labels)

        atomic_species_str = self._generate_atomic_species(out_dir, use_soc, magnetic=mag)
        mag_flags = mag.system_flags(type_labels)
        vdw_flags = self._vdw_system_flag(vdw_dft_d3)
        ctrl_extra, sys_extra, cards = self._extras_blocks(extras, mag)

        cell_block = ""
        if calculation == "vc-relax":
            cell_block = """&CELL
  cell_dynamics = 'bfgs'
  press = 0.0
/
"""

        # forc_conv_thr lives in &CONTROL (QE INPUT_PW), not &IONS.
        relax_content = f"""&CONTROL
  calculation = '{calculation}'
  prefix = '{self.prefix}'
  outdir = './out/'
  pseudo_dir = './pseudo/'
  wf_collect = .true.
  forc_conv_thr = 1.0d-3{ctrl_extra}
/
&SYSTEM
  ibrav = {ibrav}
  nat = {nat}
  ntyp = {ntyp}
  ecutwfc = {ecutwfc}
  ecutrho = {ecutrho}
  occupations = 'smearing'
  smearing = 'marzari-vanderbilt'
  degauss = 0.01{mag_flags}{vdw_flags}{sys_extra}
/
&ELECTRONS
  conv_thr = 1.0d-8
  mixing_beta = 0.7
/
&IONS
  ion_dynamics = 'bfgs'
/
{cell_block}ATOMIC_SPECIES
{atomic_species_str}

{self._generate_cell_parameters()}

{self._generate_atomic_positions(if_pos=if_pos, magnetic=mag)}

K_POINTS {{automatic}}
  {kmesh[0]} {kmesh[1]} {kmesh[2]}  0 0 0
{cards}"""
        with open(relax_path, "w") as f:
            f.write(relax_content)
        return relax_path

    def write_nscf_input(
        self,
        out_dir: str,
        ecutwfc: float = 60.0,
        ecutrho: float = 240.0,
        kmesh: tuple = (6, 6, 6),
        nbnd: int = 12,
        use_soc: bool = False,
        use_gpu: bool = False,
        vdw_dft_d3: bool = False,
        magnetic: MagneticSpec | None = None,
        extras: QEExtras | None = None,
    ):
        """Generates the non-self-consistent field (NSCF) input file with explicit k-points."""
        nscf_path = os.path.join(out_dir, "nscf.in")
        mag = _resolve_magnetic(magnetic, use_soc)

        ibrav = 0
        nat = len(self.structure)
        type_labels = mag.unique_types(self.structure)
        ntyp = len(type_labels)

        atomic_species_str = self._generate_atomic_species(out_dir, use_soc, magnetic=mag)
        kpts = self._generate_explicit_kpoints(kmesh)
        kpts_qe = "\n".join([f"{k}  1.0" for k in kpts])
        mag_flags = mag.system_flags(type_labels)
        vdw_flags = self._vdw_system_flag(vdw_dft_d3)
        ctrl_extra, sys_extra, cards = self._extras_blocks(extras, mag)

        nscf_content = f"""&CONTROL
  calculation = 'nscf'
  prefix = '{self.prefix}'
  outdir = './out/'
  pseudo_dir = './pseudo/'
  wf_collect = .true.{ctrl_extra}
/
&SYSTEM
  ibrav = {ibrav}
  nat = {nat}
  ntyp = {ntyp}
  nbnd = {nbnd}
  nosym = .true.
  noinv = .true.
  ecutwfc = {ecutwfc}
  ecutrho = {ecutrho}
  occupations = 'smearing'
  smearing = 'marzari-vanderbilt'
  degauss = 0.01{mag_flags}{vdw_flags}{sys_extra}
/
&ELECTRONS
  conv_thr = 1.0d-8
  mixing_beta = 0.7
/
ATOMIC_SPECIES
{atomic_species_str}

{self._generate_cell_parameters()}

{self._generate_atomic_positions(magnetic=mag)}

K_POINTS {{crystal}}
{len(kpts)}
{kpts_qe}
{cards}"""
        with open(nscf_path, "w") as f:
            f.write(nscf_content)
        return nscf_path

    # ------------------------------------------------------------------ band structure
    def write_bands_input(
        self,
        out_dir: str,
        kpath_pts,
        labels,
        *,
        ecutwfc: float = 60.0,
        ecutrho: float = 240.0,
        nbnd: int = 12,
        points_per_segment: int = 60,
        use_soc: bool = False,
        vdw_dft_d3: bool = False,
        magnetic: MagneticSpec | None = None,
        extras: QEExtras | None = None,
    ) -> str:
        """``calculation = 'bands'`` on a high-symmetry path (``K_POINTS {crystal_b}``).

        ``kpath_pts`` are fractional reciprocal coordinates of the path nodes (as returned
        by the DFT suite k-path generator); the last node gets weight 1.
        """
        bands_path = os.path.join(out_dir, "bands.in")
        mag = _resolve_magnetic(magnetic, use_soc)

        nat = len(self.structure)
        type_labels = mag.unique_types(self.structure)
        ntyp = len(type_labels)
        atomic_species_str = self._generate_atomic_species(out_dir, use_soc, magnetic=mag)
        mag_flags = mag.system_flags(type_labels)
        vdw_flags = self._vdw_system_flag(vdw_dft_d3)
        ctrl_extra, sys_extra, cards = self._extras_blocks(extras, mag)

        pts = [list(map(float, p)) for p in kpath_pts]
        labs = list(labels) if labels is not None else [""] * len(pts)
        k_lines = []
        for i, p in enumerate(pts):
            n = int(points_per_segment) if i < len(pts) - 1 else 1
            lab = str(labs[i]).replace("$", "").replace("\\", "") if i < len(labs) else ""
            k_lines.append(f"  {p[0]:.8f} {p[1]:.8f} {p[2]:.8f} {n}   ! {lab}")

        content = f"""&CONTROL
  calculation = 'bands'
  prefix = '{self.prefix}'
  outdir = './out/'
  pseudo_dir = './pseudo/'
  verbosity = 'high'{ctrl_extra}
/
&SYSTEM
  ibrav = 0
  nat = {nat}
  ntyp = {ntyp}
  nbnd = {nbnd}
  ecutwfc = {ecutwfc}
  ecutrho = {ecutrho}
  occupations = 'smearing'
  smearing = 'marzari-vanderbilt'
  degauss = 0.01{mag_flags}{vdw_flags}{sys_extra}
/
&ELECTRONS
  conv_thr = 1.0d-8
  mixing_beta = 0.7
/
ATOMIC_SPECIES
{atomic_species_str}

{self._generate_cell_parameters()}

{self._generate_atomic_positions(magnetic=mag)}

K_POINTS {{crystal_b}}
{len(pts)}
{chr(10).join(k_lines)}
{cards}"""
        with open(bands_path, "w") as f:
            f.write(content)
        return bands_path

    def write_bandsx_input(self, out_dir: str, *, filband: str | None = None, lsigma: bool = False) -> str:
        """``bands.x`` post-processing input (``bandsx.in``) -> ``<prefix>_bands.dat(.gnu)``.

        ``lsigma`` adds ``lsigma(3) = .true.`` (spin-z expectation per band, noncollinear
        runs) written to ``<filband>.3``.
        """
        path = os.path.join(out_dir, "bandsx.in")
        filband = filband or f"{self.prefix}_bands.dat"
        sigma = "\n  lsigma(3) = .true." if lsigma else ""
        content = f"""&BANDS
  prefix = '{self.prefix}'
  outdir = './out/'
  filband = '{filband}'
  lsym = .false.{sigma}
/
"""
        with open(path, "w") as f:
            f.write(content)
        return path

    def write_projwfc_input(
        self,
        out_dir: str,
        *,
        filproj: str | None = None,
        degauss: float = 0.003,
        delta_e: float = 0.02,
    ) -> str:
        """``projwfc.x`` input (``projwfc.in``). Keeps ``out/<prefix>.save/atomic_proj.xml``."""
        path = os.path.join(out_dir, "projwfc.in")
        filproj = filproj or f"{self.prefix}_proj"
        content = f"""&PROJWFC
  prefix = '{self.prefix}'
  outdir = './out/'
  filproj = '{filproj}'
  filpdos = '{self.prefix}_pdos'
  lsym = .false.
  DeltaE = {delta_e}
  degauss = {degauss}
/
"""
        with open(path, "w") as f:
            f.write(content)
        return path

    # ------------------------------------------------------------------ work function
    def write_pp_potential_input(self, out_dir: str, *, filplot: str = "pot.dat") -> str:
        """``pp.x`` input: electrostatic potential (``plot_num = 11``) -> ``filplot``."""
        path = os.path.join(out_dir, "pp.in")
        content = f"""&INPUTPP
  prefix = '{self.prefix}'
  outdir = './out/'
  filplot = '{filplot}'
  plot_num = 11
/
"""
        with open(path, "w") as f:
            f.write(content)
        return path

    def write_average_input(
        self,
        out_dir: str,
        *,
        filplot: str = "pot.dat",
        npts: int = 600,
        window_bohr: float = 3.0,
    ) -> str:
        """``average.x`` stdin file: planar average along z of ``filplot`` -> ``avg.dat``."""
        path = os.path.join(out_dir, "avg.in")
        content = f"1\n{filplot}\n1.0\n{int(npts)}\n3\n{float(window_bohr)}\n"
        with open(path, "w") as f:
            f.write(content)
        return path

    def write_wannier90_input(
        self,
        out_dir: str,
        kmesh: tuple = (6, 6, 6),
        num_wann: int = 12,
        use_soc: bool = False,
        mlwf_mode: bool = False,
        magnetic: MagneticSpec | None = None,
    ):
        """Generates a base wannier90.win file for extracting the tight binding Hamiltonian."""
        win_path = os.path.join(out_dir, "wannier90.win")
        mag = _resolve_magnetic(magnetic, use_soc)

        kpts = self._generate_explicit_kpoints(kmesh)
        kpts_win = "\n".join(kpts)
        iterations = 100 if mlwf_mode else 0

        proj_lines = []
        for el in self.structure.composition.elements:
            if el.is_transition_metal or el.number > 30:
                proj_lines.append(f"{el.symbol}:s;p;d")
            else:
                proj_lines.append(f"{el.symbol}:s;p")
        proj_string = "\n".join(proj_lines)
        spinor_str = "spinors = true\n" if mag.spinors_wannier else ""
        atoms_frac = "\n".join(
            f" {mag.label_for_site(self.structure, i)}  "
            f"{site.frac_coords[0]:.6f}  {site.frac_coords[1]:.6f}  {site.frac_coords[2]:.6f}"
            for i, site in enumerate(self.structure)
        )

        win_content = f"""num_wann = {num_wann}
num_iter = {iterations}
num_print_cycles = 10

write_hr = true
write_xyz = true
# MDRS Fourier (W90 v3 default). TensorSpec TB/ARPES remaps hr.dat the same way
# via wsvec.dat (or computed MDRS) — keep true for any material, not just graphene.
use_ws_distance = true
{spinor_str}
begin projections
{proj_string}
end projections

begin unit_cell_cart
{chr(10).join(["  " + "  ".join([f"{v:.6f}" for v in row]) for row in self.structure.lattice.matrix])}
end unit_cell_cart

begin atoms_frac
{atoms_frac}
end atoms_frac

mp_grid = {kmesh[0]} {kmesh[1]} {kmesh[2]}

begin kpoints
{kpts_win}
end kpoints
"""
        from pymatgen.symmetry.bandstructure import HighSymmKpath
        try:
            kpath_obj = HighSymmKpath(self.structure)
            kpts_dict = kpath_obj.kpath['kpoints']
            path_segments = kpath_obj.kpath['path']

            path_lines = []
            for segment in path_segments:
                for i in range(len(segment) - 1):
                    l1, l2 = segment[i], segment[i+1]
                    p1, p2 = kpts_dict[l1], kpts_dict[l2]
                    l1_str = "G" if "Gamma" in l1 or l1 == "\\Gamma" else l1
                    l2_str = "G" if "Gamma" in l2 or l2 == "\\Gamma" else l2
                    path_lines.append(f"{l1_str} {p1[0]:.5f} {p1[1]:.5f} {p1[2]:.5f}  {l2_str} {p2[0]:.5f} {p2[1]:.5f} {p2[2]:.5f}")

            win_content += "\nbands_plot = true\n"
            win_content += "bands_num_points = 100\n"
            win_content += "begin kpoint_path\n"
            win_content += "\n".join(path_lines)
            win_content += "\nend kpoint_path\n"
        except Exception as e:
            print(f"Could not auto-generate W90 k-path: {e}")

        with open(win_path, "w") as f:
            f.write(win_content)
        return win_path

    def write_pw2wan_input(self, out_dir: str):
        """Generates the bridge input file for pw2wannier90.x."""
        pw2wan_path = os.path.join(out_dir, "pw2wan.in")
        abs_out = os.path.abspath(os.path.join(out_dir, "out")) + "/"

        content = f"""&inputpp
  outdir = './out/'
  prefix = '{self.prefix}'
  seedname = 'wannier90'
  write_mmn = .true.
  write_amn = .true.
  write_unk = .false.
/
"""
        with open(pw2wan_path, "w") as f:
            f.write(content)
        return pw2wan_path

    def _generate_cell_parameters(self) -> str:
        """Extracts the lattice matrix."""
        params = ["CELL_PARAMETERS {angstrom}"]
        for row in self.structure.lattice.matrix:
            params.append("  " + "  ".join([f"{v:.6f}" for v in row]))
        return "\n".join(params)

    def _generate_atomic_positions(self, if_pos=None, magnetic: MagneticSpec | None = None) -> str:
        """Converts PyMatgen fractional coordinates to QE format.

        When ``if_pos`` is provided, append QE selective-dynamics flags per site
        (0 = fixed, 1 = free along each axis). AFM may use split type labels.
        """
        mag = magnetic or MagneticSpec.off()
        positions = ["ATOMIC_POSITIONS {crystal}"]
        for i, site in enumerate(self.structure):
            coords = "  ".join([f"{c:.6f}" for c in site.frac_coords])
            label = mag.label_for_site(self.structure, i)
            line = f" {label}  {coords}"
            if if_pos is not None:
                flags = if_pos[i]
                line += f"  {flags[0]}  {flags[1]}  {flags[2]}"
            positions.append(line)
        return "\n".join(positions)

    def resolve_if_pos(
        self, mode: str, *, ref_layer: int = 1, z_tol: float = 0.02, species: str | None = None
    ):
        """Convenience wrapper around :func:`build_if_pos_mask` for this structure."""
        return build_if_pos_mask(
            self.structure, mode, ref_layer=ref_layer, z_tol=z_tol, species=species
        )

    def _detect_soc(self) -> bool:
        """Detects if any provided pseudopotential is fully relativistic (SOC)."""
        for el in self.structure.composition.elements:
            symbol = el.symbol
            pattern = re.compile(rf"^{symbol}[._].*\.upf$", re.IGNORECASE)
            for file in os.listdir(self.app_pseudo_dir):
                if pattern.match(file):
                    if "rel" in file.lower() or "fr" in file.lower():
                        return True
        return False
