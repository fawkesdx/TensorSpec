"""Part 4 (GUI): Stack-tab commensurate search / build, rigid spacing, relax round trip (headless)."""
from unittest import mock

import pytest
from pymatgen.core import Lattice, Structure
from PySide6.QtWidgets import QInputDialog, QMessageBox

from tensorspec.core.workspace import global_workspace


def _wte2():
    return Structure(
        Lattice.orthorhombic(3.497941, 6.338274, 20.0), ["W", "W", "Te", "Te", "Te", "Te"],
        [[0, 0, 0.5], [0.5, 0.5, 0.5], [0, 0.25, 0.57], [0.5, 0.75, 0.57], [0, 0.75, 0.43], [0.5, 0.25, 0.43]],
    )


def _graphene():
    return Structure(Lattice.hexagonal(2.467, 20.0), ["C", "C"], [[0, 0, 0.5], [1 / 3, 2 / 3, 0.5]])


@pytest.fixture
def suite(qapp, monkeypatch):
    # The PyVista Qt interactor segfaults offscreen; swap it for the Matplotlib backend.
    import types

    import tensorspec.plotting.backends.pyvista_engine as pve
    from tensorspec.plotting.backends.matplotlib_engine import MatplotlibCrystalBackend

    class _FakeGPU(MatplotlibCrystalBackend):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.plotter.iren = types.SimpleNamespace(add_observer=lambda *a, **k: None)

    monkeypatch.setattr(pve, "PyVistaCrystalBackend", _FakeGPU)
    import tensorspec.gui.suites.crystal_suite as cs

    monkeypatch.setattr(cs, "ActiveCrystalBackend", MatplotlibCrystalBackend, raising=False)
    s = cs.CrystalViewerSuite()
    s.append_stack_layer("WTe2", _wte2())
    s.append_stack_layer("graphene", _graphene())
    return s


def test_search_build_and_rigid_spacing(suite):
    s = suite
    assert s.combo_comm_ref.count() == 2 and s.combo_comm_over.currentData() == 1
    s.spin_comm_strain.setValue(1.5)
    s.spin_comm_atoms.setValue(200)
    s.handle_commensurate_search()
    assert s.table_comm.rowCount() >= 1
    hits = [i for i, m in enumerate(s._comm_results) if m.det_ref == 10 and m.det_over == 42]
    assert hits
    s.table_comm.selectRow(hits[0])
    s.spin_comm_gap.setValue(3.45)
    s.handle_build_commensurate()
    assert s.current_structure is s._commensurate_stack and len(s.current_structure) == 144
    assert "144 atoms" in s.lbl_comm.text()
    z0 = s.stack_layer_rows[0].spin_z.value()
    s.spin_rigid_gap.setValue(3.4)
    s.handle_rigid_spacing()
    z = [r.spin_z.value() for r in s.stack_layer_rows]
    assert z[0] == z0 and abs(z[1] - (z0 + 0.5 * 2.8 + 3.4)) < 1e-6


def test_relax_round_trip(suite):
    s = suite
    s.spin_comm_strain.setValue(1.5)
    s.spin_comm_atoms.setValue(200)
    s.handle_commensurate_search()
    s.handle_build_commensurate()
    with mock.patch.object(QInputDialog, "getText", return_value=("stack_relax_test", True)), \
            mock.patch.object(QMessageBox, "information", return_value=None):
        s.handle_relax_in_dft()
    assert global_workspace.crystal_structure_meta("stack_relax_test") == {"relax": True}
    assert len(global_workspace.pull_crystal_structure("stack_relax_test")) == 144
    assert s._push_meta is None
    global_workspace.push_crystal_structure("qe_relaxed_stack_test", _wte2())
    assert global_workspace.crystal_structure_meta("qe_relaxed_stack_test") == {}
    with mock.patch.object(QInputDialog, "getItem", return_value=("qe_relaxed_stack_test", True)):
        s.handle_load_relaxed()
    assert s.current_filename == "qe_relaxed_stack_test" and len(s.stack_layer_rows) == 3
    assert s._commensurate_stack is None


def test_dft_suite_presets_relax_from_meta(qapp):
    from tensorspec.gui.suites.dft_suite import DFTSuite

    global_workspace.push_crystal_structure("relax_me_test", _wte2(), meta={"relax": True})
    d = DFTSuite()
    d.refresh_workspace_list()
    d.ws_combo.setCurrentText("relax_me_test")
    idx_scf = d.qe_panel.combo_geometry.findData("scf_only")
    d.qe_panel.combo_geometry.setCurrentIndex(idx_scf)
    with mock.patch.object(QMessageBox, "information", return_value=None):
        d.load_workspace_structure()
    assert d.qe_panel.combo_geometry.currentData() == "relax_ions"
