"""Part 1 of the QE/ARPES handoff: 2D cutoff, DFT+U, gate doping, relax masks, no use_gpu."""
import json
import os

import pytest
from pymatgen.core import Lattice, Structure

from tensorspec.core.dft.magnetic_spec import MagneticSpec
from tensorspec.core.dft.qe_generator import (
    IF_POS_FIXED,
    IF_POS_FREE,
    IF_POS_Z_ONLY,
    QEInputGenerator,
    build_if_pos_mask,
)
from tensorspec.core.dft.qe_options import (
    GateSpec,
    HubbardU,
    QEExtras,
    check_2d_cell,
    check_hubbard_pseudos,
    cutoff_hint_summary,
    default_hubbard_manifold,
    nbnd_suggestion,
    resolve_hubbard_manifold,
    suggest_2d_cutoff,
    upf_chi_labels,
    upf_cutoff_hint,
    upf_is_fully_relativistic,
    upf_z_valence,
    valence_electrons,
)

FR_UPF = """<UPF version="2.0.1">
<PP_INFO>
<PP_INPUTFILE>
# ATOM AND REFERENCE CONFIGURATION
# atsym  z   nc   nv     iexc    psfile
W 74.00   2    3       4      both
#
#   n    l    f        energy (Ha)
1    0    2.00
2    0    2.00
5    0    2.00
5    1    6.00
5    2    4.00
#
# PSEUDOPOTENTIAL AND OPTIMIZATION
</PP_INPUTFILE>
</PP_INFO>
<PP_HEADER
pseudo_type="NC"
relativistic="full"
z_valence="   14.00"
number_of_wfc="3"/>
<PP_CHI.1 index="1" l="0"> 0 </PP_CHI.1>
<PP_CHI.2 index="2" l="1"> 0 </PP_CHI.2>
<PP_CHI.3 index="3" l="2"> 0 </PP_CHI.3>
<PP_RELWFC.1  index="1"  lchi="0" jchi="0.5" nn="1"/>
<PP_RELWFC.2  index="2"  lchi="1" jchi="1.5" nn="2"/>
<PP_RELWFC.3  index="3"  lchi="2" jchi="2.5" nn="3"/>
</UPF>
"""

SR_UPF = """<UPF version="2.0.1">
<PP_INFO>
    Suggested minimum cutoff for wavefunctions:  32. Ry
    Suggested minimum cutoff for charge density: 151. Ry
</PP_INFO>
<PP_HEADER pseudo_type="US" relativistic="scalar" z_valence="    6.00" number_of_wfc="2"/>
<PP_CHI.1 index="1" label="5S" l="0" n="1"> 0 </PP_CHI.1>
<PP_CHI.2 index="2" label="5P" l="1" n="2"> 0 </PP_CHI.2>
</UPF>
"""


def _slab(c=20.0):
    lat = Lattice.orthorhombic(3.5, 6.3, c)
    return Structure(
        lat,
        ["W", "Te", "Te"],
        [[0.0, 0.0, 0.5], [0.5, 0.3, 0.5 + 1.8 / c], [0.5, 0.7, 0.5 - 1.8 / c]],
    )


@pytest.fixture
def pseudo_dir(tmp_path):
    d = tmp_path / "pseudo"
    d.mkdir()
    (d / "W_FR.upf").write_text(FR_UPF)
    (d / "Te_FR.upf").write_text(FR_UPF.replace("W 74.00", "Te 52.00"))
    (d / "Te.us.pbe.upf").write_text(SR_UPF)
    (d / "W.nc.pbe.upf").write_text(SR_UPF.replace('label="5S"', 'label="5D"').replace('l="0"', 'l="2"'))
    return str(d)


# --- UPF helpers ----------------------------------------------------------------------
def test_upf_helpers(pseudo_dir):
    fr = os.path.join(pseudo_dir, "W_FR.upf")
    sr = os.path.join(pseudo_dir, "Te.us.pbe.upf")
    assert upf_is_fully_relativistic(fr) and not upf_is_fully_relativistic(sr)
    assert upf_z_valence(fr) == 14.0
    labels = [c["label"] for c in upf_chi_labels(fr)]
    assert labels == ["5S", "5P", "5D"]  # built from the ONCVPSP valence configuration
    assert [c["label"] for c in upf_chi_labels(sr)] == ["5S", "5P"]
    assert resolve_hubbard_manifold(fr, "5D") == "5d"
    assert resolve_hubbard_manifold(fr, "d") == "5d"
    with pytest.raises(ValueError, match="PP_CHI labels"):
        resolve_hubbard_manifold(fr, "4f")
    assert default_hubbard_manifold(fr) == "5d"
    assert upf_cutoff_hint(sr) == {"normal": 32.0, "ecutrho": 151.0, "source": "UPF header"}
    other = os.path.join(pseudo_dir, "Xx_FR.upf")
    with open(other, "w") as f:
        f.write(FR_UPF)
    assert upf_cutoff_hint(other) is None  # no in-file hint, no sidecar, not in the bundled table
    assert upf_cutoff_hint(fr)["source"] == "bundled table"  # W_FR.upf: PseudoDojo normal hint


def test_cutoff_hint_sidecar_and_summary(pseudo_dir):
    with open(os.path.join(pseudo_dir, "pseudo_hints.json"), "w") as f:
        json.dump({"W_FR.upf": {"normal": 74, "low": 68}}, f)
    hint = upf_cutoff_hint(os.path.join(pseudo_dir, "W_FR.upf"))
    assert hint["normal"] == 74 and hint["source"] == "pseudo_hints.json"
    text = cutoff_hint_summary({"W": os.path.join(pseudo_dir, "W_FR.upf")}, 60.0)
    assert "below hint" in text
    text = cutoff_hint_summary({"W": os.path.join(pseudo_dir, "W_FR.upf")}, 80.0)
    assert "below hint" not in text


def test_bundled_hint_table_covers_pseudodojo_fr_set():
    here = os.path.dirname(os.path.abspath(__file__))
    table = os.path.join(here, "..", "tensorspec", "core", "dft", "data", "pseudo_hints.json")
    with open(table) as f:
        data = json.load(f)
    assert data["W_FR.upf"]["normal"] == 74
    assert data["Te_FR.upf"]["normal"] == 80
    assert data["C_FR.upf"]["normal"] == 82


# --- slab geometry ----------------------------------------------------------------------
def test_2d_suggestion_and_warning():
    assert suggest_2d_cutoff(_slab(20.0))
    assert not suggest_2d_cutoff(_slab(8.0))
    assert check_2d_cell(_slab(20.0)) is None
    warn = check_2d_cell(_slab(9.0))
    assert warn and "c > 2 x" in warn


# --- Hubbard ----------------------------------------------------------------------------
def test_hubbard_card_and_fr_rule(pseudo_dir):
    extras = QEExtras(hubbard=[HubbardU("W", "5d", 2.5)])
    assert extras.cards() == "HUBBARD {ortho-atomic}\nU W-5d 2.5\n"
    files = {"W": os.path.join(pseudo_dir, "W_FR.upf")}
    with pytest.raises(ValueError, match="lspinorb"):
        check_hubbard_pseudos(extras.hubbard, files, lspinorb=False)
    check_hubbard_pseudos(extras.hubbard, files, lspinorb=True)  # ok
    check_hubbard_pseudos(extras.hubbard, {"W": os.path.join(pseudo_dir, "W.nc.pbe.upf")}, lspinorb=False)


def test_generator_writes_hubbard_2d_gate_and_no_use_gpu(tmp_path, pseudo_dir):
    s = _slab()
    gen = QEInputGenerator(s)
    gen.app_pseudo_dir = pseudo_dir
    extras = QEExtras(
        assume_isolated_2d=True,
        hubbard=[HubbardU("W", "5d", 2.0)],
        gate=GateSpec(carrier_density_cm2=1e13, plate="above"),
    )
    mag = MagneticSpec(mode="soc")
    for writer in ("write_scf_input", "write_relax_input", "write_nscf_input"):
        path = getattr(gen, writer)(str(tmp_path), kmesh=(4, 2, 1), use_gpu=True, magnetic=mag, extras=extras)
        text = open(path).read()
        assert "use_gpu" not in text
        assert "assume_isolated = '2D'" in text
        assert "HUBBARD {ortho-atomic}" in text and "U W-5d 2" in text
        assert "gate = .true." in text.split("&SYSTEM")[0]
        system = text.split("&SYSTEM", 1)[1].split("/", 1)[0]
        assert "tot_charge = -0.022050" in system  # -1e13 e/cm^2 x 22.05 A^2 x 1e-16 cm^2/A^2
        assert "zgate = 0.7" in system and "relaxz = .false." in system and "block = .false." in system
        assert "lspinorb = .true." in system
    # scalar run picks the scalar UPFs when they exist -> allowed
    gen.write_relax_input(str(tmp_path), kmesh=(4, 2, 1), magnetic=MagneticSpec.off(), extras=extras)
    # only FR UPFs available + U + scalar run is refused, relax.in included
    fr_only = tmp_path / "fr_only"
    fr_only.mkdir()
    for name in ("W_FR.upf", "Te_FR.upf"):
        (fr_only / name).write_text(open(os.path.join(pseudo_dir, name)).read())
    gen.app_pseudo_dir = str(fr_only)
    with pytest.raises(ValueError, match="average_pp"):
        gen.write_relax_input(str(tmp_path), kmesh=(4, 2, 1), magnetic=MagneticSpec.off(), extras=extras)


def test_gate_charge_sign_and_plate_side():
    s = _slab()
    g_above = GateSpec(1e13, "above")
    g_below = GateSpec(-1e13, "below")
    assert g_above.tot_charge(s) < 0  # electrons added
    assert g_below.tot_charge(s) > 0
    assert g_above.zgate(s) > 0.5 > g_below.zgate(s)


def test_extras_meta_roundtrip():
    extras = QEExtras(True, [HubbardU("Fe_up", "3d", 4.0)], gate=GateSpec(2e12, "below", relaxz=True))
    back = QEExtras.from_meta(json.loads(json.dumps(extras.to_meta())))
    assert back.assume_isolated_2d
    assert back.hubbard[0].row() == "U Fe_up-3d 4"
    assert back.gate.plate == "below" and back.gate.relaxz and back.gate.carrier_density_cm2 == 2e12
    assert QEExtras.from_meta(None).cards() == ""


# --- masks ------------------------------------------------------------------------------
def test_if_pos_species_and_z_only_masks():
    s = _slab()
    assert build_if_pos_mask(s, "z_only") == [IF_POS_Z_ONLY] * 3
    assert build_if_pos_mask(s, "z_only_species", species="Te") == [IF_POS_FREE, IF_POS_Z_ONLY, IF_POS_Z_ONLY]
    assert build_if_pos_mask(s, "fix_species", species="W") == [IF_POS_FIXED, IF_POS_FREE, IF_POS_FREE]
    with pytest.raises(ValueError):
        build_if_pos_mask(s, "z_only_species")
    tagged = s.copy()
    tagged.add_site_property("layer_tag", ["W_L1", "Te_L1", "Te_L2"])
    assert build_if_pos_mask(tagged, "z_only_layer", ref_layer=2) == [IF_POS_FREE, IF_POS_FREE, IF_POS_Z_ONLY]
    assert build_if_pos_mask(tagged, "fix_reference", ref_layer=2) == [IF_POS_FREE, IF_POS_FREE, IF_POS_FIXED]


# --- nbnd -------------------------------------------------------------------------------
def test_nbnd_suggestion(pseudo_dir):
    s = _slab()
    files = {"W": os.path.join(pseudo_dir, "W_FR.upf"), "Te": os.path.join(pseudo_dir, "Te_FR.upf")}
    n_e = valence_electrons(s, files)
    assert n_e == 42.0
    assert nbnd_suggestion(n_e, spinor=True) == round(42 * 1.2) + 4
    assert nbnd_suggestion(n_e, spinor=False) == round(21 * 1.2) + 4


# --- sync after relax keeps the extras ------------------------------------------------
def test_sync_after_relax_keeps_extras(tmp_path, pseudo_dir):
    from tensorspec.core.dft.sync_after_relax import sync_after_relax

    s = _slab()
    s.to(filename=str(tmp_path / "structure_template.cif"), fmt="cif")
    meta = {
        "ecutwfc": 40, "ecutrho": 160, "kmesh": [4, 2, 1], "nbnd": 60, "use_soc": True,
        "use_gpu": False, "vdw_dft_d3": False, "mlwf": False, "calculation": "relax",
        "extras": QEExtras(True, [HubbardU("W", "5d", 2.0)]).to_meta(),
        "magnetic": {"mode": "soc", "starting_magnetization": {}, "site_labels": None, "tot_magnetization": None},
        "bands": {"kpath_pts": [[0, 0.5, 0], [0, 0, 0], [0.5, 0, 0]], "labels": ["Y", "G", "X"], "points_per_segment": 10},
    }
    (tmp_path / "tensorspec_relax_meta.json").write_text(json.dumps(meta))
    (tmp_path / "relax.out").write_text(
        "ATOMIC_POSITIONS (crystal)\nW 0 0 0.5\nTe 0.5 0.3 0.59\nTe 0.5 0.7 0.41\nEnd final coordinates\n"
    )
    sync_after_relax(str(tmp_path), pseudo_dir=pseudo_dir)
    scf = (tmp_path / "scf.in").read_text()
    assert "assume_isolated = '2D'" in scf and "U W-5d 2" in scf and "lspinorb = .true." in scf
    bands = (tmp_path / "bands.in").read_text()
    assert "K_POINTS {crystal_b}" in bands and "0.00000000 0.50000000 0.00000000 10" in bands
    assert "0.50000000 0.00000000 0.00000000 1 " in bands
