"""Part 6 GUI: the dichroism dialog (inputs, analysis, push) and the DFT overlay dialog
(band structures, segments, peaks, fit, apply, store) with their buttons in the ARPES suite
and the Peak-fit Explorer. Headless."""
import numpy as np
import pytest
from PySide6.QtCore import Qt

from tensorspec.core.arpes import band_overlay_fit as bf
from tensorspec.core.arpes import peakfit as pf
from tensorspec.core.arpes.products import peakfit_dataset
from tensorspec.core.data_models import TensorData
from tensorspec.core.workspace import global_workspace

K = np.linspace(-0.5, 0.5, 101)
E = np.linspace(-0.6, 0.05, 66)


def _cp_cm(s_true=1.1, k0_true=0.0):
    KK, EE = np.meshgrid(K - k0_true, E, indexing="ij")           # [k, E]
    band = np.exp(-((EE + 0.3 - 1.0 * KK ** 2) / 0.04) ** 2)
    odd = band * np.tanh(KK / 0.08)
    cp = 0.5 * (band + 0.6 * odd) + 0.05
    cm = (cp - 0.6 * odd) / s_true
    return cp, cm


@pytest.fixture
def dichroism_inputs():
    cp, cm = _cp_cm()
    for name, arr in (("tool_test_CP", cp), ("tool_test_CM", cm)):
        global_workspace.push_spectroscopy_data(
            name, TensorData(arr, [K, E], ["kx", "Energy"], ["1/A", "eV"], "Experimental ARPES", {}))
    yield "tool_test_CP", "tool_test_CM"
    for name in list(global_workspace._data):
        if name.startswith("tool_test"):
            global_workspace.remove(name)


def test_dichroism_dialog_analyze_and_push(qapp, dichroism_inputs):
    from tensorspec.gui.components.arpes_tabs.dichroism_dialog import DichroismDialog, list_2d_cuts, parse_windows

    assert parse_windows("upper -0.25 0; lower -0.75 -0.35") == {"upper": (-0.25, 0.0), "lower": (-0.75, -0.35)}
    with pytest.raises(ValueError):
        parse_windows("bad 1")
    keys = [k for _, k in list_2d_cuts()]
    assert ("tool_test_CP", "raw") in keys and ("tool_test_CM", "raw") in keys
    dlg = DichroismDialog()
    assert dlg.select_inputs(("tool_test_CP", "raw"), ("tool_test_CM", "raw"))
    assert dlg.edit_base.text() == "tool_test"
    dlg.spin_emin.setValue(-0.55)
    dlg.spin_emax.setValue(0.0)
    dlg.spin_s_lo.setValue(0.9)
    dlg.spin_s_hi.setValue(1.3)
    dlg.analyze()
    res = dlg.result
    assert res is not None and abs(res.s - 1.1) < 0.006 and res.even_fraction < 1e-3
    assert dlg.btn_push.isEnabled() and "helicity scale" in dlg.txt_summary.toPlainText()
    tensors = dlg.tensors()
    assert set(tensors) == {"CD", "odd", "even", "SUM", "D"} and tensors["CD"].labels == ["Energy", "k"]
    assert abs(tensors["CD"].metadata["dichroism"]["s"] - res.s) < 1e-12
    got = []
    dlg.pushed.connect(got.extend)
    names = dlg.push_to_workspace()
    assert names == got == [f"tool_test_{p}" for p in ("CD", "odd", "even", "SUM", "D")]
    t = global_workspace.pull_tensor_data("tool_test_CD", "raw")
    assert t.value.shape == (res.E.size, res.kk.size)
    # CD / SUM mode on the pushed products reproduces the same scale... with s already applied, s = 1
    dlg.cmb_mode.setCurrentIndex(1)
    assert dlg.lbl_a.text() == "CD" and dlg.lbl_b.text() == "SUM"
    dlg.refresh_inputs()
    assert dlg.select_inputs(("tool_test_CD", "raw"), ("tool_test_SUM", "raw"))
    dlg.chk_fit_s.setChecked(False)
    dlg.spin_s.setValue(1.0)
    dlg.analyze()
    assert dlg.result.s == 1.0 and dlg.result.even_fraction < 1e-3
    dlg.deleteLater()
    qapp.processEvents()


def test_arpes_suite_has_the_dichroism_button(qapp, monkeypatch):
    from tensorspec.gui.suites.arpes_suite import ARPESSuite
    from tensorspec.gui.components.arpes_tabs import dichroism_dialog

    suite = ARPESSuite()
    assert suite.btn_dichroism.text().startswith("Dichroism")
    opened = {}

    class _Dlg(dichroism_dialog.DichroismDialog):
        def exec(self):
            opened["dlg"] = self
            return 0

    monkeypatch.setattr(dichroism_dialog, "DichroismDialog", _Dlg)
    suite.open_dichroism_tools()
    assert isinstance(opened["dlg"], dichroism_dialog.DichroismDialog)
    suite.deleteLater()
    qapp.processEvents()


# ---------------------------------------------------------------------------
# DFT overlay
# ---------------------------------------------------------------------------
@pytest.fixture
def overlay_inputs():
    """A cut with a stored MDC fit on a parabola, and a band structure holding that parabola
    shifted by dE = -0.1 (so the fit must find dE = +0.1... from the band to the data)."""
    name = "tool_test_cut"
    kc = lambda e: np.sqrt(np.clip((e + 0.35) / 1.0, 0, None))       # band E = -0.35 + k^2 in the data
    cut = np.zeros((K.size, E.size))
    for i, e in enumerate(E):
        c = kc(e)
        if c > 0:
            cut[:, i] = 200 * pf.peak_profile("lorentzian", K, -c, 0.03) + 200 * pf.peak_profile("lorentzian", K, c, 0.03)
        cut[:, i] += 5
    global_workspace.push_spectroscopy_data(name, TensorData(cut, [K, E], ["kx", "Energy"], ["1/A", "eV"], "Experimental ARPES", {}))
    model = pf.BandModel([
        pf.Band("L", [pf.Seed(-0.3, -kc(-0.3), 0.04, 200), pf.Seed(-0.05, -kc(-0.05), 0.04, 200)]),
        pf.Band("R", [pf.Seed(-0.3, kc(-0.3), 0.04, 200), pf.Seed(-0.05, kc(-0.05), 0.04, 200)], share_width="L")])
    settings = pf.FitSettings()
    series = pf.fit_series(cut, (K, E), model, settings, bounds=(-0.3, -0.05), refine=False)
    global_workspace.write_analysis_data(name, "mdc_peakfit", peakfit_dataset(series, model, settings))
    kp = np.linspace(0, 0.5, 51)                                    # Γ-X path, 2pi/alat units with alat = 2pi -> factor 1
    global_workspace._data["tool_test_bands"] = {
        "type": "band_structure", "k_dist": np.concatenate([kp, kp + 0.5]),
        "eigenvalues": np.column_stack([np.concatenate([-0.25 + kp ** 2, -0.25 + (kp + 0.5) ** 2]),
                                        np.concatenate([-0.25 + kp ** 2, -0.25 + (kp + 0.5) ** 2]),
                                        -3 + 0 * np.concatenate([kp, kp])]),
        "node_pos": [0.0, 0.5, 1.0], "node_labels": ["Γ", "X", "M"], "k_unit": "2pi/alat", "alat": 2 * np.pi,
    }
    yield name
    for n in list(global_workspace._data):
        if n.startswith("tool_test"):
            global_workspace.remove(n)


def test_dft_overlay_dialog_fit_apply_store(qapp, overlay_inputs):
    from tensorspec.gui.components.arpes_tabs.dft_overlay_dialog import DftOverlayDialog
    from tensorspec.gui.components.arpes_tabs.peakfit_explorer_panel import PeakfitExplorerPanel

    panel = PeakfitExplorerPanel()
    assert panel.select_dataset(overlay_inputs, "raw")
    assert panel.btn_dft_overlay.isEnabled() and not panel.chk_overlay.isEnabled()
    sources = panel._all_peakfit_nodes(overlay_inputs)
    assert [n for n, _ in sources] == ["mdc_peakfit"]
    dlg = DftOverlayDialog(overlay_inputs, sources, panel)
    assert dlg.cmb_bands.currentText() == "tool_test_bands"
    assert abs(dlg.spin_kfactor.value() - 1.0) < 1e-6
    assert [dlg.cmb_segment.itemText(i) for i in range(dlg.cmb_segment.count())] == ["Γ-X", "X-M"]
    dlg.chk_kramers.setChecked(True)
    assert dlg.segment()[1].shape[0] == 2                           # every second of three bands
    dlg.chk_kramers.setChecked(False)
    peaks = dlg.peaks()
    assert len(peaks["points"]) > 20 and set(peaks["track"]) == {"mdc_peakfit:L", "mdc_peakfit:R"}
    dlg.chk_knob["ks"].setChecked(False)                            # custom set: dE, k0
    dlg.run_fit()
    assert set(dlg._stages) == {s for s, _ in bf.STAGES}            # custom set equals "+ k origin"
    assert dlg.table.rowCount() == 6
    row = dlg.selected_stage()
    assert row is not None
    entry = dlg._stages["E shift"]
    assert abs(entry["params"]["dE"] + 0.10) < 0.01                 # data band sits 0.10 eV below the DFT band
    assert dlg._stages["none"]["rms"] > entry["rms"]
    dlg.table.selectRow(1)
    assert abs(dlg.spin_knob["dE"].value() - entry["params"]["dE"]) < 1e-4      # 4-decimal spin
    ov = dlg.overlay()
    assert ov["segment_name"] == "Γ-X" and ov["stage"] == "E shift" and ov["peaks"]["points"].shape == peaks["points"].shape
    applied = []
    dlg.overlay_applied.connect(applied.append)
    dlg.apply_overlay()
    assert applied and applied[0]["params"]["dE"] == ov["params"]["dE"]
    panel.set_overlay(applied[0])
    assert panel.chk_overlay.isEnabled() and len(panel._overlay_artists) > 2
    panel.chk_overlay.setChecked(False)
    assert panel._overlay_artists == []
    dlg.edit_node.setText("dft overlay fit")
    assert dlg.store_fit()
    ds = global_workspace.pull_analysis_data(overlay_inputs, "dft_overlay_fit")
    assert ds is not None and ds.attrs["kind"] == bf.OVERLAY_KIND and ds.attrs["segment"] == "Γ-X"
    assert float(ds["params"].sel(stage="E shift", knob="dE")) == pytest.approx(entry["params"]["dE"])
    # the stored overlay product is not a peak-fit product: the explorer's fit picker ignores it
    assert [n for n, _ in panel._analysis_nodes(overlay_inputs)] == ["mdc_peakfit"]
    # reopening with the overlay restores the choice
    dlg2 = DftOverlayDialog(overlay_inputs, sources, panel, overlay=applied[0])
    assert dlg2.cmb_segment.currentText() == "Γ-X" and abs(dlg2.spin_knob["dE"].value() - ov["params"]["dE"]) < 1e-9
    for w in (dlg, dlg2, panel):
        w.deleteLater()
    qapp.processEvents()


def test_dft_overlay_dialog_without_band_structures(qapp, overlay_inputs):
    from tensorspec.gui.components.arpes_tabs.dft_overlay_dialog import DftOverlayDialog

    global_workspace.remove("tool_test_bands")
    dlg = DftOverlayDialog(overlay_inputs, [])
    assert dlg.cmb_bands.count() == 0 and dlg.segment() is None and dlg.overlay() is None
    assert "No band structure" in dlg.lbl_status.text()
    dlg.deleteLater()
    qapp.processEvents()
