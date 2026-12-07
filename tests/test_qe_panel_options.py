"""Headless checks of the QE panel slab / DFT+U / gate / mask controls."""
import os

from PySide6.QtWidgets import QTableWidgetItem
from pymatgen.core import Lattice, Structure

from tensorspec.gui.components.qe_generator_panel import QEGeneratorPanel


class _Engine:
    def __init__(self, struct):
        self.crystal_structure = struct


def _slab():
    lat = Lattice.orthorhombic(3.5, 6.3, 20.0)
    s = Structure(lat, ["W", "Te", "Te"], [[0, 0, 0.5], [0.5, 0.3, 0.59], [0.5, 0.7, 0.41]])
    s.add_site_property("layer_tag", ["W_L1", "Te_L1", "Te_L2"])
    return s


def test_panel_extras_and_masks(qapp, tmp_path, monkeypatch):
    panel = QEGeneratorPanel(_Engine(_slab()))
    panel.refresh_for_structure()
    assert panel.chk_2d.isChecked()  # c = 20 A slab with vacuum -> auto-suggested
    # gate readout
    panel.chk_gate.setChecked(True)
    panel.spin_gate_density.setValue(10.0)  # 1e13 e/cm^2
    assert "tot_charge = -0.0221" in panel.lbl_gate_charge.text()
    # Hubbard table -> extras (no UPF files in this tmp dir: manifold kept as typed)
    panel.table_hubbard.insertRow(0)
    for c, v in enumerate(("W", "5D", "2.5")):
        panel.table_hubbard.setItem(0, c, QTableWidgetItem(v))
    monkeypatch.setattr(panel, "_pseudo_files_safe", lambda: {})
    extras = panel._build_extras(panel._build_magnetic_spec())
    assert extras.assume_isolated_2d and extras.gate is not None
    assert extras.cards() == "HUBBARD {ortho-atomic}\nU W-5d 2.5\n"
    # masks: species / layer pickers appear for the right modes
    panel.combo_selective.setCurrentIndex(panel.combo_selective.findData("z_only_species"))
    assert not panel.combo_selective_species.isHidden()
    assert [panel.combo_selective_species.itemText(i) for i in range(panel.combo_selective_species.count())] == ["W", "Te"]
    panel.combo_selective.setCurrentIndex(panel.combo_selective.findData("z_only_layer"))
    assert not panel.spin_selective_layer.isHidden()
    # no use_gpu in tooltips / pipeline
    assert "use_gpu=.true." not in panel.combo_pw_backend.toolTip()


def test_panel_sidecar_has_extras(qapp, tmp_path, monkeypatch):
    panel = QEGeneratorPanel(_Engine(_slab()))
    panel.chk_2d.setChecked(True)
    monkeypatch.setattr(panel, "_pseudo_files_safe", lambda: {})
    extras = panel._build_extras(panel._build_magnetic_spec())
    panel._write_relax_sidecar_files(
        str(tmp_path), ecut=40, kmesh=(4, 2, 1), nbnd=12, is_soc_enabled=False, use_gpu=False,
        vdw_dft_d3=False, is_mlwf=False, geometry="relax_ions", extras=extras,
        magnetic=panel._build_magnetic_spec(),
    )
    import json

    meta = json.load(open(os.path.join(tmp_path, "tensorspec_relax_meta.json")))
    assert meta["extras"]["assume_isolated_2d"] is True
    assert meta["magnetic"]["mode"] == "off"
