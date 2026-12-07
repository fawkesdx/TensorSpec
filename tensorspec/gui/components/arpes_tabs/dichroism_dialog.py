"""Dichroism tools of the ARPES suite (Data Viewer "Dichroism tools…" button).

Two measured 2-D cuts from the workspace — the helicities CP and CM, or CD = CP − CM and
SUM = CP + CM — go through ``core.arpes.dichroism.analyze_dichroism``: helicity scale ``s``
of ``CD = CP − s·CM`` fitted by minimizing the even part, odd/even split about the k origin
(given or scanned), normalized asymmetry ``D = CD / SUM`` and the lobe asymmetries in energy
windows. The five maps are previewed here and pushed to the workspace as
``<base>_CD``, ``_odd``, ``_even``, ``_SUM`` and ``_D`` spectroscopy trees (E × k, with the
numbers in their metadata) for the Data Viewer and the Peak-fit Explorer.
"""
from __future__ import annotations

import re

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from tensorspec.core.arpes import dichroism as dc
from tensorspec.core.data_models import TensorData
from tensorspec.core.workspace import global_workspace
from tensorspec.plotting.backends.matplotlib_engine import draw_dichroism_panels

MODES = ("CP and CM (two helicities)", "CD and SUM (difference and sum)")
OUTPUTS = ("CD", "odd", "even", "SUM", "D")


def list_2d_cuts() -> list:
    """``[(label, (name, node))]`` of every 2-D node of the workspace's spectroscopy trees."""
    out = []
    for name, item in list(global_workspace._data.items()):
        if not isinstance(item, dict) or item.get("type") != "spectroscopy_tree":
            continue
        nodes = ["raw"]
        try:
            if "data" in item["tree"]["processed"].ds:
                nodes.append("processed")
        except Exception:
            pass
        nodes += [f"processed/{child}" for child in global_workspace.list_processed_children(name)]
        for node in nodes:
            try:
                t = global_workspace.pull_tensor_data(name, node)
            except Exception:
                continue
            if t is not None and np.ndim(t.value) == 2:
                out.append((f"{name} : /{node}", (name, node)))
    return out


def parse_windows(text: str) -> dict:
    """``"upper -0.25 0; lower -0.75 -0.35"`` -> ``{"upper": (-0.25, 0.0), ...}``."""
    out = {}
    for chunk in re.split(r"[;\n]+", str(text)):
        parts = chunk.split()
        if not parts:
            continue
        if len(parts) != 3:
            raise ValueError(f"a lobe window is 'name Emin Emax', not {chunk.strip()!r}")
        out[parts[0]] = (float(parts[1]), float(parts[2]))
    return out


class DichroismDialog(QDialog):
    """Inputs, options, preview and push of the dichroism products."""

    #: emitted with the names pushed to the workspace
    pushed = Signal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Dichroism tools")
        self.resize(1100, 720)
        self._result = None
        self._inputs = None
        self._auto_base = ""              # the last suggested base name (overwritten until edited by hand)

        root = QVBoxLayout(self)
        box = QGroupBox("Inputs (2-D cuts, same E and k axes)")
        form = QFormLayout(box)
        self.cmb_mode = QComboBox()
        self.cmb_mode.addItems(list(MODES))
        self.cmb_mode.currentIndexChanged.connect(self._on_mode_changed)
        form.addRow("Mode", self.cmb_mode)
        self.cmb_a = QComboBox()
        self.cmb_b = QComboBox()
        self.lbl_a = QLabel("CP")
        self.lbl_b = QLabel("CM")
        row = QHBoxLayout()
        row.addWidget(self.lbl_a)
        row.addWidget(self.cmb_a, 1)
        row.addWidget(self.lbl_b)
        row.addWidget(self.cmb_b, 1)
        self.btn_refresh = QPushButton("🔄")
        self.btn_refresh.setToolTip("Rescan the workspace")
        self.btn_refresh.clicked.connect(self.refresh_inputs)
        row.addWidget(self.btn_refresh)
        form.addRow("Cuts", row)
        root.addWidget(box)

        box = QGroupBox("Options")
        form = QFormLayout(box)
        r = QHBoxLayout()
        self.spin_emin = self._spin(-1.0, -50, 50, 3)
        self.spin_emax = self._spin(0.03, -50, 50, 3)
        r.addWidget(self.spin_emin)
        r.addWidget(QLabel("to"))
        r.addWidget(self.spin_emax)
        r.addWidget(QLabel("eV;  |k| ≤"))
        self.spin_kmax = self._spin(0.0, 0.0, 20.0, 3)
        self.spin_kmax.setToolTip("0 = as far as the data allow on both sides of k0")
        r.addWidget(self.spin_kmax)
        r.addWidget(QLabel("1/Å on"))
        self.spin_nk = QSpinBox()
        self.spin_nk.setRange(0, 100000)
        self.spin_nk.setValue(0)
        self.spin_nk.setToolTip("points of the symmetric k grid; 0 = the data spacing")
        r.addWidget(self.spin_nk)
        r.addWidget(QLabel("points;  smooth"))
        self.spin_smooth = self._spin(0.0, 0.0, 50.0, 1)
        r.addWidget(self.spin_smooth)
        r.addWidget(QLabel("px"))
        r.addStretch(1)
        form.addRow("Window", r)
        r = QHBoxLayout()
        self.chk_fit_s = QCheckBox("fit s (minimize the even part) in")
        self.chk_fit_s.setChecked(True)
        r.addWidget(self.chk_fit_s)
        self.spin_s_lo = self._spin(0.8, 0.01, 10, 3)
        self.spin_s_hi = self._spin(1.2, 0.01, 10, 3)
        r.addWidget(self.spin_s_lo)
        r.addWidget(QLabel("…"))
        r.addWidget(self.spin_s_hi)
        r.addWidget(QLabel("step"))
        self.spin_s_step = self._spin(0.005, 1e-4, 1, 4)
        r.addWidget(self.spin_s_step)
        r.addWidget(QLabel("  or use s ="))
        self.spin_s = self._spin(1.0, 0.01, 10, 3)
        r.addWidget(self.spin_s)
        r.addStretch(1)
        form.addRow("Helicity scale", r)
        r = QHBoxLayout()
        self.chk_scan_k0 = QCheckBox("scan k0 (most odd CD) in")
        r.addWidget(self.chk_scan_k0)
        self.spin_k0_lo = self._spin(-0.06, -5, 5, 3)
        self.spin_k0_hi = self._spin(0.06, -5, 5, 3)
        r.addWidget(self.spin_k0_lo)
        r.addWidget(QLabel("…"))
        r.addWidget(self.spin_k0_hi)
        r.addWidget(QLabel("step"))
        self.spin_k0_step = self._spin(0.004, 1e-4, 1, 4)
        r.addWidget(self.spin_k0_step)
        r.addWidget(QLabel("  or use k0 ="))
        self.spin_k0 = self._spin(0.0, -5, 5, 4)
        r.addWidget(self.spin_k0)
        r.addWidget(QLabel("1/Å"))
        r.addStretch(1)
        form.addRow("k origin", r)
        r = QHBoxLayout()
        self.spin_bg_lo = self._spin(-1.6, -50, 50, 2)
        self.spin_bg_hi = self._spin(-1.2, -50, 50, 2)
        r.addWidget(QLabel("background s from"))
        r.addWidget(self.spin_bg_lo)
        r.addWidget(QLabel("to"))
        r.addWidget(self.spin_bg_hi)
        r.addWidget(QLabel("eV;  D where SUM >"))
        self.spin_threshold = self._spin(0.15, 0.0, 1.0, 2)
        r.addWidget(self.spin_threshold)
        r.addWidget(QLabel("× max;  lobes:"))
        self.edit_lobes = QLineEdit("upper -0.25 0; lower -0.75 -0.35")
        r.addWidget(self.edit_lobes, 1)
        form.addRow("Asymmetry", r)
        root.addWidget(box)

        act = QHBoxLayout()
        self.btn_analyze = QPushButton("Analyze")
        self.btn_analyze.clicked.connect(self.analyze)
        act.addWidget(self.btn_analyze)
        act.addWidget(QLabel("push as"))
        self.edit_base = QLineEdit("")
        act.addWidget(self.edit_base, 1)
        act.addWidget(QLabel("_CD, _odd, _even, _SUM, _D"))
        self.btn_push = QPushButton("Push to workspace")
        self.btn_push.setEnabled(False)
        self.btn_push.clicked.connect(self.push_to_workspace)
        act.addWidget(self.btn_push)
        root.addLayout(act)

        self.fig = Figure(figsize=(11, 3.2), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.fig)
        root.addWidget(self.canvas, 2)
        self.txt_summary = QPlainTextEdit()
        self.txt_summary.setReadOnly(True)
        self.txt_summary.setMaximumHeight(130)
        self.txt_summary.setStyleSheet("font-family: monospace;")
        root.addWidget(self.txt_summary)

        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self.refresh_inputs()

    @staticmethod
    def _spin(value, lo, hi, decimals):
        spin = QDoubleSpinBox()
        spin.setDecimals(decimals)
        spin.setRange(lo, hi)
        spin.setSingleStep(10 ** -decimals * 5)
        spin.setValue(value)
        return spin

    # -- inputs ----------------------------------------------------------------
    @property
    def mode(self) -> str:
        return "cpcm" if self.cmb_mode.currentIndex() == 0 else "cdsum"

    def _on_mode_changed(self, *_):
        self.lbl_a.setText("CP" if self.mode == "cpcm" else "CD")
        self.lbl_b.setText("CM" if self.mode == "cpcm" else "SUM")

    def refresh_inputs(self):
        cuts = list_2d_cuts()
        for combo in (self.cmb_a, self.cmb_b):
            current = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            for label, key in cuts:
                combo.addItem(label, key)
            idx = next((i for i in range(combo.count()) if tuple(combo.itemData(i) or ()) == tuple(current or ())), -1)
            if idx >= 0:
                combo.setCurrentIndex(idx)
            combo.blockSignals(False)
        if self.cmb_b.count() > 1 and self.cmb_b.currentIndex() == 0 and self.cmb_a.currentIndex() == 0:
            self.cmb_b.setCurrentIndex(1)
        self._suggest_base()

    def select_inputs(self, a: tuple, b: tuple) -> bool:
        ok = True
        for combo, key in ((self.cmb_a, a), (self.cmb_b, b)):
            idx = next((i for i in range(combo.count()) if tuple(combo.itemData(i) or ()) == tuple(key)), -1)
            if idx >= 0:
                combo.setCurrentIndex(idx)
            else:
                ok = False
        self._suggest_base()
        return ok

    def _suggest_base(self):
        """Base name from the first input (its CP / CD suffix stripped) unless typed by hand."""
        if self.edit_base.text().strip() not in ("", self._auto_base):
            return
        key = self.cmb_a.currentData()
        if key:
            self._auto_base = re.sub(r"[_\-\s]*(CP|CM|CD|SUM|plus|minus)$", "", str(key[0]), flags=re.I) or str(key[0])
            self.edit_base.setText(self._auto_base)

    def options(self) -> dict:
        lo, hi = sorted((float(self.spin_emin.value()), float(self.spin_emax.value())))
        return {
            "e_window": (lo, hi),
            "kmax": float(self.spin_kmax.value()) or None,
            "nk": int(self.spin_nk.value()) or None,
            "smooth_px": float(self.spin_smooth.value()),
            "k0": None if self.chk_scan_k0.isChecked() else float(self.spin_k0.value()),
            "k0_range": tuple(sorted((float(self.spin_k0_lo.value()), float(self.spin_k0_hi.value())))),
            "k0_step": float(self.spin_k0_step.value()),
            "fit_scale": bool(self.chk_fit_s.isChecked()),
            "s": None if self.chk_fit_s.isChecked() else float(self.spin_s.value()),
            "s_range": tuple(sorted((float(self.spin_s_lo.value()), float(self.spin_s_hi.value())))),
            "s_step": float(self.spin_s_step.value()),
            "background_window": tuple(sorted((float(self.spin_bg_lo.value()), float(self.spin_bg_hi.value())))),
            "threshold": float(self.spin_threshold.value()),
            "lobe_windows": parse_windows(self.edit_lobes.text()),
        }

    def _load_inputs(self):
        key_a, key_b = self.cmb_a.currentData(), self.cmb_b.currentData()
        if not key_a or not key_b:
            raise ValueError("pick two 2-D cuts from the workspace")
        ta = global_workspace.pull_tensor_data(*key_a)
        tb = global_workspace.pull_tensor_data(*key_b)
        Ea, ka, A = dc.energy_k_arrays(ta)
        Eb, kb, B = dc.energy_k_arrays(tb)
        if A.shape != B.shape or not (np.allclose(Ea, Eb, atol=1e-6) and np.allclose(ka, kb, atol=1e-6)):
            raise ValueError("the two cuts must share the same E and k axes")
        return Ea, ka, A, B, (key_a, key_b), ta

    # -- actions ---------------------------------------------------------------
    def analyze(self):
        try:
            E, k, A, B, keys, ta = self._load_inputs()
            opts = self.options()
            maps = {"cp": A, "cm": B} if self.mode == "cpcm" else {"cd": A, "sm": B}
            self._result = dc.analyze_dichroism(E, k, **maps, **opts)
        except Exception as exc:
            QMessageBox.critical(self, "Dichroism", f"Analysis failed:\n{exc}")
            return
        self._inputs = {"mode": self.mode, "sources": [list(keys[0]), list(keys[1])], "options": opts,
                        "metadata": dict(getattr(ta, "metadata", {}) or {})}
        draw_dichroism_panels(self.fig, self._result)
        self.canvas.draw_idle()
        self.txt_summary.setPlainText(self._result.summary())
        self.btn_push.setEnabled(True)

    @property
    def result(self):
        return self._result

    def tensors(self) -> dict:
        """The five products as (Energy, k) TensorData with the analysis numbers in metadata."""
        res = self._result
        if res is None:
            return {}
        meta = {
            "dichroism": {
                "s": res.s, "k0": res.k0, "even_fraction_raw": res.even_fraction_raw,
                "even_fraction": res.even_fraction, "lobes": res.lobes,
                "s_background": res.details.get("s_background"), "sum_k0": res.details.get("sum_k0"),
                "e_window": list(res.details.get("e_window", ())), "smooth_px": res.details.get("smooth_px"),
                "mode": self._inputs["mode"], "sources": self._inputs["sources"],
            }
        }
        arrays = {"CD": res.cd, "odd": res.odd, "even": res.even, "SUM": res.sm, "D": res.D}
        kinds = {"CD": "CD = CP − s·CM", "odd": "odd part of CD", "even": "even part of CD", "SUM": "CP + CM", "D": "CD / (CP + CM)"}
        return {
            name: TensorData(value=np.asarray(arr, float), axes=[res.E, res.kk], labels=["Energy", "k"],
                             units=["eV", "1/Å"], data_type=f"Experimental ARPES dichroism ({kinds[name]})",
                             metadata=dict(meta, product=name))
            for name, arr in arrays.items()
        }

    def push_to_workspace(self) -> list:
        if self._result is None:
            return []
        base = re.sub(r"[^0-9A-Za-z_\-]+", "_", self.edit_base.text().strip()) or "dichroism"
        names = []
        for name, tensor in self.tensors().items():
            full = f"{base}_{name}"
            global_workspace.push_spectroscopy_data(full, tensor)
            names.append(full)
        self.txt_summary.appendPlainText("pushed: " + ", ".join(names))
        self.pushed.emit(names)
        return names
