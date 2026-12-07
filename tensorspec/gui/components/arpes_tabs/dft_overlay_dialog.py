"""DFT band overlay with a free-knob fit to Peak-fit Explorer tracks (Peak-fit Explorer
"DFT overlay…" button).

Pick a band structure from the workspace (a QE run from the DFT suite or a tight-binding
path with labelled nodes), one of its path segments (Γ-X, Γ-Y, …), the stored peak fits of
the cut to match, and fit the knobs: rigid energy shift ``dE``, k origin ``k0``, k scale
``ks`` and bandwidth factor ``w``. The usual ladder of knob sets is run (none, E shift,
+ k origin, + k scale, + bandwidth, bandwidth without k scale) plus the custom set ticked
in the dialog; every stage reports its rms misfit and its k and E parts separately.

Numerics live in core/arpes/band_overlay_fit.py; drawing in
plotting/backends/matplotlib_engine.py (draw_band_overlay).
"""
from __future__ import annotations

import re

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from tensorspec.core.arpes import band_overlay_fit as bf
from tensorspec.core.workspace import global_workspace


class DftOverlayDialog(QDialog):
    """Band structure + segment + peak sources + knobs -> fit table -> overlay to apply."""

    #: emitted with the overlay dict (see :meth:`overlay`) when "Apply" is pressed
    overlay_applied = Signal(dict)

    def __init__(self, cut_name: str, peak_sources: list, parent=None, *, overlay: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle("DFT band overlay — free-knob fit")
        self.resize(900, 640)
        self._cut_name = cut_name
        self._peak_sources = list(peak_sources)          # [(node, Dataset)]
        self._segments = {}
        self._stages = {}
        self._peaks = None
        self._overlay = None

        root = QVBoxLayout(self)

        box = QGroupBox("DFT bands")
        form = QFormLayout(box)
        self.cmb_bands = QComboBox()
        self.cmb_bands.currentIndexChanged.connect(self._on_bands_changed)
        form.addRow("Band structure", self.cmb_bands)
        seg_row = QHBoxLayout()
        self.cmb_segment = QComboBox()
        seg_row.addWidget(self.cmb_segment, 1)
        seg_row.addWidget(QLabel("k factor to 1/Å"))
        self.spin_kfactor = QDoubleSpinBox()
        self.spin_kfactor.setDecimals(5)
        self.spin_kfactor.setRange(1e-4, 100.0)
        self.spin_kfactor.setValue(1.0)
        self.spin_kfactor.setToolTip("2π/alat for bands.x paths (k_dist in 2π/alat); 1 when the path is already in 1/Å")
        self.spin_kfactor.valueChanged.connect(lambda _: self._rebuild_segments())
        seg_row.addWidget(self.spin_kfactor)
        self.chk_kramers = QCheckBox("Kramers pairs (every second band)")
        self.chk_kramers.setToolTip("Spin-orbit runs of centrosymmetric cells list each band twice")
        self.chk_kramers.toggled.connect(lambda _: self._rebuild_segments())
        seg_row.addWidget(self.chk_kramers)
        form.addRow("Segment", seg_row)
        win_row = QHBoxLayout()
        self.spin_emin = QDoubleSpinBox()
        self.spin_emax = QDoubleSpinBox()
        for spin, v in ((self.spin_emin, -1.8), (self.spin_emax, 0.6)):
            spin.setDecimals(3)
            spin.setRange(-50, 50)
            spin.setValue(v)
            win_row.addWidget(spin)
        self.chk_mirror = QCheckBox("both signs of k")
        self.chk_mirror.setChecked(True)
        self.chk_repeat = QCheckBox("repeated zone")
        self.chk_repeat.setChecked(True)
        win_row.addWidget(self.chk_mirror)
        win_row.addWidget(self.chk_repeat)
        win_row.addStretch(1)
        form.addRow("Bands within E (eV)", win_row)
        root.addWidget(box)

        box = QGroupBox(f"Peaks of {cut_name}")
        form = QFormLayout(box)
        self.list_peaks = QListWidget()
        self.list_peaks.setSelectionMode(QAbstractItemView.NoSelection)
        self.list_peaks.setMaximumHeight(90)
        for node, ds in self._peak_sources:
            item = QListWidgetItem(f"{node}  ({ds.attrs.get('direction', '?').upper()}, {int(ds.sizes.get('band', 0))} bands)")
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked)
            item.setData(Qt.UserRole, node)
            self.list_peaks.addItem(item)
        form.addRow("Stored fits", self.list_peaks)
        pk_row = QHBoxLayout()
        self.spin_max_err = QDoubleSpinBox()
        self.spin_max_err.setDecimals(4)
        self.spin_max_err.setRange(0.0, 10.0)
        self.spin_max_err.setValue(0.0)
        self.spin_max_err.setToolTip("Drop centres with a larger error; 0 = keep all")
        pk_row.addWidget(QLabel("max centre error"))
        pk_row.addWidget(self.spin_max_err)
        pk_row.addWidget(QLabel("metric: ΔK"))
        self.spin_sk = QDoubleSpinBox()
        self.spin_sk.setDecimals(3)
        self.spin_sk.setRange(1e-3, 10)
        self.spin_sk.setValue(bf.SK)
        pk_row.addWidget(self.spin_sk)
        pk_row.addWidget(QLabel("1/Å ≙ ΔE"))
        self.spin_se = QDoubleSpinBox()
        self.spin_se.setDecimals(3)
        self.spin_se.setRange(1e-3, 10)
        self.spin_se.setValue(bf.SE)
        pk_row.addWidget(self.spin_se)
        pk_row.addWidget(QLabel("eV"))
        pk_row.addStretch(1)
        form.addRow("Selection", pk_row)
        root.addWidget(box)

        box = QGroupBox("Free knobs")
        knob_row = QHBoxLayout(box)
        self.chk_knob = {}
        for n, text in (("dE", "dE (rigid shift)"), ("k0", "k0 (k origin)"), ("ks", "ks (k scale)"), ("w", "w (bandwidth)")):
            chk = QCheckBox(text)
            chk.setChecked(n in ("dE", "k0", "ks"))
            self.chk_knob[n] = chk
            knob_row.addWidget(chk)
        self.chk_ladder = QCheckBox("also the standard ladder")
        self.chk_ladder.setChecked(True)
        knob_row.addWidget(self.chk_ladder)
        self.btn_fit = QPushButton("Fit")
        self.btn_fit.clicked.connect(self.run_fit)
        knob_row.addWidget(self.btn_fit)
        knob_row.addStretch(1)
        root.addWidget(box)

        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(["stage", "dE (eV)", "k0 (1/Å)", "ks", "w", "rms", "rms k (m/Å)", "rms E (meV)"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.itemSelectionChanged.connect(self._on_row_selected)
        root.addWidget(self.table, 1)

        apply_row = QHBoxLayout()
        apply_row.addWidget(QLabel("Knobs to draw:"))
        self.spin_knob = {}
        for n, (lo, hi, dec) in (("dE", (-5, 5, 4)), ("k0", (-2, 2, 4)), ("ks", (0.1, 5, 4)), ("w", (0.1, 5, 4))):
            spin = QDoubleSpinBox()
            spin.setDecimals(dec)
            spin.setRange(lo, hi)
            spin.setSingleStep(0.01)
            spin.setValue(bf.DEFAULT_KNOBS[n])
            self.spin_knob[n] = spin
            apply_row.addWidget(QLabel(n))
            apply_row.addWidget(spin)
        apply_row.addWidget(QLabel("store as /analysis/"))
        self.edit_node = QLineEdit(bf.OVERLAY_KIND)
        apply_row.addWidget(self.edit_node)
        self.btn_store = QPushButton("Store fit")
        self.btn_store.clicked.connect(self.store_fit)
        self.btn_store.setEnabled(False)
        apply_row.addWidget(self.btn_store)
        root.addLayout(apply_row)
        self.lbl_status = QLabel("")
        self.lbl_status.setStyleSheet("color: gray;")
        root.addWidget(self.lbl_status)

        buttons = QDialogButtonBox(QDialogButtonBox.Apply | QDialogButtonBox.Close)
        buttons.button(QDialogButtonBox.Apply).setText("Apply overlay")
        buttons.button(QDialogButtonBox.Apply).clicked.connect(self.apply_overlay)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        self.refresh_band_structures()
        if overlay:
            self._restore(overlay)

    # -- band structures -----------------------------------------------------------
    def refresh_band_structures(self):
        self.cmb_bands.blockSignals(True)
        self.cmb_bands.clear()
        for name in global_workspace.list_band_structures():
            self.cmb_bands.addItem(name, name)
        self.cmb_bands.blockSignals(False)
        self._on_bands_changed()

    def _band_structure(self) -> dict | None:
        name = self.cmb_bands.currentData()
        return global_workspace.pull_band_structure(name) if name else None

    def _on_bands_changed(self, *_):
        bs = self._band_structure()
        if bs is None:
            self._segments = {}
            self.cmb_segment.clear()
            self.lbl_status.setText("No band structure in the workspace: push one from the DFT suite.")
            return
        self.spin_kfactor.blockSignals(True)
        self.spin_kfactor.setValue(bf.k_factor_of(bs))
        self.spin_kfactor.blockSignals(False)
        self._rebuild_segments()

    def _rebuild_segments(self):
        bs = self._band_structure()
        current = self.cmb_segment.currentText()
        self.cmb_segment.clear()
        self._segments = {}
        if bs is None:
            return
        try:
            self._segments = bf.segments_from_band_structure(
                dict(bs, k_factor=float(self.spin_kfactor.value())), every=2 if self.chk_kramers.isChecked() else 1)
        except Exception as exc:
            self.lbl_status.setText(f"Cannot split this path: {exc}")
            return
        for name in self._segments:
            self.cmb_segment.addItem(name)
        idx = self.cmb_segment.findText(current)
        self.cmb_segment.setCurrentIndex(idx if idx >= 0 else 0)
        self.lbl_status.setText(f"{len(self._segments)} segment(s); "
                                + ", ".join(f"{n}: k ≤ {v[0].max():.3f} 1/Å, {v[1].shape[0]} bands" for n, v in self._segments.items()))

    def segment(self):
        """``(k, E)`` of the chosen segment or None."""
        return self._segments.get(self.cmb_segment.currentText())

    # -- peaks ----------------------------------------------------------------
    def selected_peak_nodes(self) -> list:
        return [self.list_peaks.item(i).data(Qt.UserRole) for i in range(self.list_peaks.count())
                if self.list_peaks.item(i).checkState() == Qt.Checked]

    def peaks(self) -> dict:
        nodes = set(self.selected_peak_nodes())
        max_err = float(self.spin_max_err.value()) or None
        return bf.merge_peaks(*[bf.peaks_from_peakfit_dataset(ds, max_err=max_err)
                                for node, ds in self._peak_sources if node in nodes])

    def curve_options(self) -> dict:
        lo, hi = sorted((float(self.spin_emin.value()), float(self.spin_emax.value())))
        return {"e_window": (lo, hi), "mirror": bool(self.chk_mirror.isChecked()),
                "repeat_zone": bool(self.chk_repeat.isChecked())}

    def custom_free(self) -> tuple:
        return tuple(n for n in bf.KNOBS if self.chk_knob[n].isChecked())

    # -- fit ----------------------------------------------------------------------
    def run_fit(self):
        seg = self.segment()
        if seg is None:
            QMessageBox.warning(self, "DFT overlay", "Pick a band structure with labelled path nodes first.")
            return
        peaks = self.peaks()
        if not len(peaks["points"]):
            QMessageBox.warning(self, "DFT overlay", "No peaks: tick at least one stored fit with finite centres.")
            return
        stages = list(bf.STAGES) if self.chk_ladder.isChecked() else []
        custom = self.custom_free()
        if custom and custom not in [tuple(f) for _, f in stages]:
            stages.append(("custom: " + " ".join(custom), custom))
        if not stages:
            stages = [("none", ())]
        try:
            self._stages = bf.fit_stages(seg[0], seg[1], peaks["points"], stages=stages,
                                         sk=float(self.spin_sk.value()), se=float(self.spin_se.value()),
                                         **self.curve_options())
        except Exception as exc:
            QMessageBox.critical(self, "DFT overlay", f"Fit failed:\n{exc}")
            return
        self._peaks = peaks
        self._fill_table()
        self.btn_store.setEnabled(True)
        self.lbl_status.setText(f"{len(peaks['points'])} peaks against {self.cmb_segment.currentText()} of {self.cmb_bands.currentText()}")

    def _fill_table(self):
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        for label, entry in self._stages.items():
            r = self.table.rowCount()
            self.table.insertRow(r)
            p, err = entry["params"], entry.get("errors", {})
            cells = [label]
            for n in bf.KNOBS:
                text = f"{p[n]:+.4f}"
                if n in err and np.isfinite(err[n]):
                    text += f" ± {err[n]:.4f}"
                cells.append(text)
            cells += [f"{entry['rms']:.3f}", f"{1e3 * entry['rms_k']:.1f}", f"{1e3 * entry['rms_E']:.1f}"]
            for c, text in enumerate(cells):
                self.table.setItem(r, c, QTableWidgetItem(text))
        self.table.blockSignals(False)
        best = min(self._stages, key=lambda s: self._stages[s]["rms"]) if self._stages else None
        if best is not None:
            self.table.selectRow(list(self._stages).index(best))

    def _on_row_selected(self):
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        if not rows:
            return
        label = self.table.item(rows[0].row(), 0).text()
        entry = self._stages.get(label)
        if entry:
            for n in bf.KNOBS:
                self.spin_knob[n].setValue(float(entry["params"][n]))

    def selected_stage(self) -> str | None:
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        return self.table.item(rows[0].row(), 0).text() if rows else None

    def params(self) -> dict:
        return {n: float(self.spin_knob[n].value()) for n in bf.KNOBS}

    # -- outputs ------------------------------------------------------------------
    def overlay(self) -> dict | None:
        """The overlay to draw: segment arrays, knobs, options, peaks and provenance."""
        seg = self.segment()
        if seg is None:
            return None
        return {
            "segment": (np.asarray(seg[0], float), np.asarray(seg[1], float)),
            "segment_name": self.cmb_segment.currentText(),
            "band_structure": self.cmb_bands.currentText(),
            "params": self.params(),
            "stage": self.selected_stage(),
            "options": self.curve_options(),
            "peaks": self._peaks if self._peaks is not None else self.peaks(),
            "k_factor": float(self.spin_kfactor.value()),
            "every": 2 if self.chk_kramers.isChecked() else 1,
        }

    def apply_overlay(self):
        ov = self.overlay()
        if ov is None:
            QMessageBox.warning(self, "DFT overlay", "Pick a band structure with labelled path nodes first.")
            return
        self._overlay = ov
        self.overlay_applied.emit(ov)

    def store_fit(self) -> bool:
        if not self._stages:
            return False
        node = re.sub(r"[^0-9A-Za-z_\-]+", "_", self.edit_node.text().strip()) or bf.OVERLAY_KIND
        ds = bf.overlay_fit_dataset(self._stages, peaks=self._peaks, attrs={
            "band_structure": self.cmb_bands.currentText(), "segment": self.cmb_segment.currentText(),
            "k_factor": float(self.spin_kfactor.value()), "every": 2 if self.chk_kramers.isChecked() else 1,
            "peak_nodes": self.selected_peak_nodes(), "metric": [float(self.spin_sk.value()), float(self.spin_se.value())],
            "curve_options": self.curve_options(), "cut": self._cut_name,
        })
        ok = global_workspace.write_analysis_data(self._cut_name, node, ds)
        self.lbl_status.setText(f"stored /analysis/{node} on {self._cut_name}" if ok else "store failed: cut not in the workspace")
        return ok

    def _restore(self, overlay: dict):
        idx = self.cmb_bands.findText(str(overlay.get("band_structure", "")))
        if idx >= 0:
            self.cmb_bands.setCurrentIndex(idx)
        if overlay.get("every") == 2:
            self.chk_kramers.setChecked(True)
        idx = self.cmb_segment.findText(str(overlay.get("segment_name", "")))
        if idx >= 0:
            self.cmb_segment.setCurrentIndex(idx)
        for n, v in (overlay.get("params") or {}).items():
            if n in self.spin_knob:
                self.spin_knob[n].setValue(float(v))
