"""Part 5 (GUI): the DFT-suite tab "ARPES from QE (B2)" — result handling, canvas draw, workspace push."""
from unittest import mock

import numpy as np
from PySide6.QtWidgets import QInputDialog, QMessageBox

from tensorspec.core.data_models import TensorData
from tensorspec.core.workspace import global_workspace


def _fake_result():
    k = np.linspace(-0.4, 0.4, 9)
    E = np.linspace(-1.5, 0.3, 50)
    maps = {p: np.random.default_rng(1).random((50, 9)) for p in ("LH", "LV", "CP", "CM")}
    maps["CD"] = maps["CP"] - maps["CM"]
    meta = {"hv": 75.0, "final_state": "pw"}
    tensors = {p: TensorData(value=maps[p], axes=[E, k], labels=["Energy", "k"], units=["eV", "1/Å"],
                             data_type="Simulated ARPES (QE B2)", metadata=dict(meta, polarization=p)) for p in maps}
    checks = {"cp_cm_vs_lh_lv": 1e-15, "LH_even_residual": 3e-10, "LV_even_residual": 2e-10, "CD_odd_residual": 4e-10}
    return {"cut": None, "maps": {"k": k, "E": E, "maps": maps}, "checks": checks, "tensors": tensors, "meta": meta}


def test_b2_tab_result_draw_and_push(qapp):
    from tensorspec.gui.suites.dft_suite import DFTSuite

    suite = DFTSuite()
    titles = [suite.left_tabs.tabText(i) for i in range(suite.left_tabs.count())]
    assert "ARPES from QE (B2)" in titles
    panel = suite.qe_arpes_panel
    got = []
    panel.maps_ready.connect(lambda p: got.append(p))
    panel._on_finished(True, _fake_result())
    assert got and got[-1]["pol"] == "LH" and got[-1]["map"].shape == (50, 9)
    assert "CP+CM = LH+LV" in panel.lbl_checks.text() and "CD odd" in panel.lbl_checks.text()
    assert suite.ax.get_title().startswith("B2 LH")
    panel.combo_show.setCurrentIndex(4)  # CD
    assert got[-1]["pol"] == "CD" and got[-1]["diverging"]
    assert suite.ax.get_title().startswith("B2 CD")
    with mock.patch.object(QInputDialog, "getText", return_value=("b2test", True)), \
            mock.patch.object(QMessageBox, "information", return_value=None):
        panel.push_to_workspace()
    assert "b2test_CD" in global_workspace._data and global_workspace._data["b2test_LH"]["type"] == "spectroscopy_tree"
    # failure path keeps the button usable and shows nothing else
    with mock.patch.object(QMessageBox, "critical", return_value=None) as crit:
        panel._on_finished(False, "ValueError: basis mismatch")
    assert crit.called and panel.btn_run.isEnabled()
    # work-function hook from the QE panel
    class _WF:
        work_function_ev = 4.41
    suite.qe_panel.workfunction_loaded.emit({"wf": _WF(), "title": "x"})
    assert abs(panel.spin_work.value() - 4.41) < 1e-9
