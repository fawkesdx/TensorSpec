"""DFT suite tab "ARPES from QE (B2)": polarization ARPES from projwfc.x projections.

Runs ``core.arpes.one_step.qe_proj_wrapper.QEProjARPESWrapper`` in a worker thread on the
structure loaded in the DFT suite and the ``atomic_proj.xml(.gz)`` of its output directory,
shows the built-in symmetry checks, draws the chosen map on the suite canvas (``maps_ready``)
and pushes one (E, k) DataTree per polarization plus CD to the workspace.
"""
from __future__ import annotations

import os

import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
    QApplication,
)

from tensorspec.core.arpes.one_step.qe_proj_wrapper import QEProjARPESWrapper, upf_for_structure
from tensorspec.core.workspace import global_workspace


class QEArpesThread(QThread):
    progress = Signal(int, int)
    finished_signal = Signal(bool, object)

    def __init__(self, crystal_data: dict, kwargs: dict, parent=None):
        super().__init__(parent)
        self.crystal_data, self.kwargs = crystal_data, kwargs

    def run(self):
        try:
            self.kwargs["progress"] = lambda i, n: self.progress.emit(i, n)
            self.kwargs["read_progress"] = lambda i, n: self.progress.emit(i, n)
            out = QEProjARPESWrapper().run_simulation(self.crystal_data, self.kwargs)
            self.finished_signal.emit(True, out)
        except Exception as exc:  # noqa: BLE001
            self.finished_signal.emit(False, f"{type(exc).__name__}: {exc}")


class QEArpesPanel(QWidget):
    """Controls for the B2 engine. ``engine`` holds the structure, ``qe_panel`` the output / pseudo dirs."""

    maps_ready = Signal(dict)

    def __init__(self, engine, qe_panel, parent=None):
        super().__init__(parent)
        self.engine, self.qe_panel = engine, qe_panel
        self.result = None
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(
            "<b>ARPES from QE (B2)</b>: LH / LV / CP / CM intensities from projwfc.x projections "
            "(atomic_proj.xml) with a length-gauge dipole, atoms phased and damped by depth."
        ))

        src = QGroupBox("Source")
        f = QFormLayout(src)
        self.line_proj = QLineEdit("")
        self.line_proj.setPlaceholderText("<output dir>/atomic_proj.xml.gz (auto from the QE panel)")
        f.addRow("atomic_proj.xml:", self.line_proj)
        self.line_kidx = QLineEdit("")
        self.line_kidx.setPlaceholderText("all; or e.g. 80-160 or 0,5,10 (0-based k indices of bands.in)")
        f.addRow("k indices:", self.line_kidx)
        self.chk_spinor = QCheckBox("spin-orbit run (|l j m_j> spinor basis)")
        self.chk_spinor.setChecked(True)
        self.chk_spinor.setToolTip("Untick for scalar / collinear runs (QE real harmonics; not validated against a ±k test).")
        f.addRow(self.chk_spinor)
        lay.addWidget(src)

        exp = QGroupBox("Experiment")
        f = QFormLayout(exp)
        self.spin_hv = QDoubleSpinBox(); self.spin_hv.setRange(5, 2000); self.spin_hv.setValue(75.0); self.spin_hv.setSuffix(" eV")
        f.addRow("Photon energy:", self.spin_hv)
        self.spin_work = QDoubleSpinBox(); self.spin_work.setRange(0, 10); self.spin_work.setDecimals(3); self.spin_work.setValue(4.5); self.spin_work.setSuffix(" eV")
        self.spin_work.setToolTip("Work function; 'Read work function' in the DFT/Wannier tab fills it.")
        f.addRow("Work function:", self.spin_work)
        self.spin_mfp = QDoubleSpinBox(); self.spin_mfp.setRange(0.5, 100); self.spin_mfp.setValue(5.0); self.spin_mfp.setSuffix(" Å")
        f.addRow("Mean free path λ:", self.spin_mfp)
        self.spin_theta = QDoubleSpinBox(); self.spin_theta.setRange(0, 89); self.spin_theta.setValue(55.0); self.spin_theta.setSuffix(" °")
        f.addRow("Incidence from normal:", self.spin_theta)
        self.combo_side = QComboBox(); self.combo_side.addItem("+ side", 1); self.combo_side.addItem("− side", -1)
        f.addRow("Light from:", self.combo_side)
        self.spin_slit = QDoubleSpinBox(); self.spin_slit.setRange(-180, 180); self.spin_slit.setValue(0.0); self.spin_slit.setSuffix(" °")
        self.spin_slit.setToolTip("Slit axis in the surface plane, measured from +x (a) of the crystal frame; light travels in the plane perpendicular to the slit.")
        f.addRow("Slit azimuth:", self.spin_slit)
        self.chk_flip = QCheckBox("flake turned over (C2 about the slit axis; emission through −z)")
        f.addRow(self.chk_flip)
        lay.addWidget(exp)

        fin = QGroupBox("Final state")
        f = QFormLayout(fin)
        self.combo_final = QComboBox()
        self.combo_final.addItem("plane wave", "pw")
        self.combo_final.addItem("atomic partial waves (phase shifts from the UPF)", "atom")
        self.combo_final.addItem("plane-wave single scattering by neighbours", "ss")
        f.addRow("Model:", self.combo_final)
        self.line_phases = QLineEdit("")
        self.line_phases.setPlaceholderText("plane wave only: δ_l' in deg, e.g. 30, 0, 30, 210 for l' = 0..3")
        f.addRow("Phase shifts:", self.line_phases)
        self.spin_v0 = QDoubleSpinBox(); self.spin_v0.setRange(-50, 50); self.spin_v0.setValue(0.0); self.spin_v0.setSuffix(" eV")
        f.addRow("Inner potential V0:", self.spin_v0)
        self.spin_rmt = QDoubleSpinBox(); self.spin_rmt.setRange(0.0, 5.0); self.spin_rmt.setDecimals(2); self.spin_rmt.setValue(0.0); self.spin_rmt.setSuffix(" Å")
        self.spin_rmt.setToolTip("Muffin-tin cut of the screened atomic potential (0 = none). The CD sign of the top band is sensitive to it.")
        f.addRow("r_MT (emitter):", self.spin_rmt)
        self.spin_rmax = QDoubleSpinBox(); self.spin_rmax.setRange(1.0, 20.0); self.spin_rmax.setValue(6.0); self.spin_rmax.setSuffix(" Å")
        f.addRow("Scatterer radius r_max:", self.spin_rmax)
        self.spin_lscat = QSpinBox(); self.spin_lscat.setRange(2, 30); self.spin_lscat.setValue(14)
        f.addRow("l_max (scattering):", self.spin_lscat)
        lay.addWidget(fin)
        self.combo_final.currentIndexChanged.connect(self._sync_final_ui)

        out = QGroupBox("Bands, broadening and axes")
        f = QFormLayout(out)
        row = QHBoxLayout()
        self.spin_emin = QDoubleSpinBox(); self.spin_emin.setRange(-20, 5); self.spin_emin.setValue(-1.7); self.spin_emin.setSuffix(" eV")
        self.spin_emax = QDoubleSpinBox(); self.spin_emax.setRange(-20, 10); self.spin_emax.setValue(0.45); self.spin_emax.setSuffix(" eV")
        row.addWidget(self.spin_emin); row.addWidget(QLabel("to")); row.addWidget(self.spin_emax)
        f.addRow("Band window (E − E_F):", row)
        self.chk_tr = QCheckBox("add −k partners by time reversal (Kramers pairs kept whole)")
        self.chk_tr.setChecked(True)
        f.addRow(self.chk_tr)
        self.spin_gauss = QDoubleSpinBox(); self.spin_gauss.setRange(0.0, 1.0); self.spin_gauss.setDecimals(3); self.spin_gauss.setValue(0.03); self.spin_gauss.setSuffix(" eV")
        f.addRow("Gaussian σ:", self.spin_gauss)
        self.spin_lor = QDoubleSpinBox(); self.spin_lor.setRange(0.001, 1.0); self.spin_lor.setDecimals(3); self.spin_lor.setValue(0.03); self.spin_lor.setSuffix(" eV")
        f.addRow("Lorentzian Γ:", self.spin_lor)
        self.spin_temp = QDoubleSpinBox(); self.spin_temp.setRange(0.1, 1000); self.spin_temp.setValue(20.0); self.spin_temp.setSuffix(" K")
        f.addRow("Temperature:", self.spin_temp)
        self.spin_shift = QDoubleSpinBox(); self.spin_shift.setRange(-5, 5); self.spin_shift.setDecimals(3); self.spin_shift.setValue(0.0); self.spin_shift.setSuffix(" eV")
        f.addRow("Rigid energy shift:", self.spin_shift)
        self.spin_kscale = QDoubleSpinBox(); self.spin_kscale.setRange(0.1, 10); self.spin_kscale.setDecimals(3); self.spin_kscale.setValue(1.0)
        self.spin_korigin = QDoubleSpinBox(); self.spin_korigin.setRange(-10, 10); self.spin_korigin.setDecimals(3); self.spin_korigin.setValue(0.0); self.spin_korigin.setSuffix(" 1/Å")
        row = QHBoxLayout(); row.addWidget(QLabel("scale")); row.addWidget(self.spin_kscale); row.addWidget(QLabel("origin")); row.addWidget(self.spin_korigin)
        f.addRow("k axis:", row)
        self.spin_ne = QSpinBox(); self.spin_ne.setRange(20, 4000); self.spin_ne.setValue(300)
        f.addRow("Energy grid points:", self.spin_ne)
        lay.addWidget(out)

        act = QHBoxLayout()
        self.btn_run = QPushButton("▶ Run B2 simulation")
        self.btn_run.clicked.connect(self.run_simulation)
        act.addWidget(self.btn_run)
        self.combo_show = QComboBox()
        for p in ("LH", "LV", "CP", "CM", "CD"):
            self.combo_show.addItem(p, p)
        self.combo_show.currentIndexChanged.connect(self._emit_map)
        act.addWidget(QLabel("Show:"))
        act.addWidget(self.combo_show)
        self.btn_push = QPushButton("Push maps to workspace")
        self.btn_push.setEnabled(False)
        self.btn_push.clicked.connect(self.push_to_workspace)
        act.addWidget(self.btn_push)
        lay.addLayout(act)
        self.lbl_checks = QLabel("Checks: —")
        self.lbl_checks.setWordWrap(True)
        lay.addWidget(self.lbl_checks)
        lay.addWidget(QLabel(
            "<i>Limits: no multiple scattering; CD sign of the top band depends on r_MT; pseudo-wavefunctions "
            "are smooth near the core; DFT+U projections unverified until the ±k test passes.</i>"
        ))
        lay.addStretch()
        self._sync_final_ui()

    # ------------------------------------------------------------------ helpers
    def _sync_final_ui(self, *_):
        kind = self.combo_final.currentData()
        self.line_phases.setEnabled(kind == "pw")
        for w in (self.spin_v0, self.spin_rmt):
            w.setEnabled(kind in ("atom", "ss"))
        for w in (self.spin_rmax, self.spin_lscat):
            w.setEnabled(kind == "ss")

    def set_work_function(self, wf_eV: float):
        self.spin_work.setValue(float(wf_eV))

    def proj_path(self) -> str:
        text = self.line_proj.text().strip()
        if text:
            return text
        out_dir = self.qe_panel.line_outdir.text().strip() or "./qe_workspace"
        for cand in ("atomic_proj.xml.gz", "atomic_proj.xml", os.path.join("out", "tensorspec_run.save", "atomic_proj.xml")):
            p = os.path.join(out_dir, cand)
            if os.path.isfile(p):
                return p
        return os.path.join(out_dir, "atomic_proj.xml.gz")

    @staticmethod
    def parse_k_indices(text: str):
        text = text.strip()
        if not text or text.lower() == "all":
            return None
        out = []
        for part in text.replace(";", ",").split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                a, b = part.split("-", 1)
                out.extend(range(int(a), int(b) + 1))
            else:
                out.append(int(part))
        return sorted(set(out))

    @staticmethod
    def parse_phases(text: str) -> dict:
        vals = [v.strip() for v in text.replace(";", ",").split(",") if v.strip()]
        return {i: float(v) for i, v in enumerate(vals)}

    def experiment_kwargs(self) -> dict:
        species = sorted({s.specie.symbol for s in self.engine.crystal_structure}) if self.engine.crystal_structure else []
        rmt = {sp: float(self.spin_rmt.value()) for sp in species} if self.spin_rmt.value() > 0 else {}
        final = {
            "kind": self.combo_final.currentData(),
            "v0_eV": float(self.spin_v0.value()),
            "rmt_emitter": rmt,
            "phase_shifts_deg": self.parse_phases(self.line_phases.text()) if self.combo_final.currentData() == "pw" else {},
            "lmax_scatter": int(self.spin_lscat.value()),
            "r_max": float(self.spin_rmax.value()),
        }
        return {
            "hv": float(self.spin_hv.value()), "work": float(self.spin_work.value()), "mfp": float(self.spin_mfp.value()),
            "spinor": self.chk_spinor.isChecked(), "final": final,
            "theta_deg": float(self.spin_theta.value()), "side": int(self.combo_side.currentData()),
            "slit_azimuth_deg": float(self.spin_slit.value()), "flipped": self.chk_flip.isChecked(),
            "k_indices": self.parse_k_indices(self.line_kidx.text()),
            "band_window": (float(self.spin_emin.value()), float(self.spin_emax.value())),
            "time_reversal": self.chk_tr.isChecked(),
            "E_grid": (float(self.spin_emin.value()), float(self.spin_emax.value()), int(self.spin_ne.value())),
            "gauss_sigma_eV": float(self.spin_gauss.value()), "lorentz_gamma_eV": float(self.spin_lor.value()),
            "temperature_K": float(self.spin_temp.value()), "energy_shift_eV": float(self.spin_shift.value()),
            "k_scale": float(self.spin_kscale.value()), "k_origin": float(self.spin_korigin.value()),
        }

    def crystal_data(self) -> dict:
        struct = self.engine.crystal_structure
        if struct is None:
            raise ValueError("load the run's structure in the Structure tab first")
        upf = upf_for_structure(struct, self.qe_panel._pseudo_files_safe())
        return {"structure": struct, "proj_path": self.proj_path(), "upf": upf}

    # ------------------------------------------------------------------ actions
    def run_simulation(self):
        try:
            data = self.crystal_data()
            kwargs = self.experiment_kwargs()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "ARPES from QE", str(exc))
            return
        if not os.path.isfile(data["proj_path"]):
            QMessageBox.warning(self, "ARPES from QE", f"{data['proj_path']} not found (run the bands + projwfc stage and fetch).")
            return
        self.btn_run.setEnabled(False)
        self._progress = QProgressDialog("Reading projections and computing matrix elements…", None, 0, 0, self)
        self._progress.setWindowTitle("ARPES from QE (B2)")
        self._progress.setMinimumDuration(0)
        self._progress.setCancelButton(None)
        self._progress.show()
        self._thread = QEArpesThread(data, kwargs)
        self._thread.progress.connect(self._on_progress)
        self._thread.finished_signal.connect(self._on_finished)
        self._thread.start()

    def _on_progress(self, i, n):
        if getattr(self, "_progress", None):
            self._progress.setMaximum(max(int(n), 1))
            self._progress.setValue(int(i))
        QApplication.processEvents()

    def _on_finished(self, ok, payload):
        self.btn_run.setEnabled(True)
        if getattr(self, "_progress", None):
            self._progress.close()
            self._progress = None
        if not ok:
            QMessageBox.critical(self, "ARPES from QE", f"Simulation failed:\n{payload}")
            return
        self.result = payload
        self.btn_push.setEnabled(True)
        self.lbl_checks.setText(self.checks_text(payload["checks"]))
        self._emit_map()

    @staticmethod
    def checks_text(checks: dict) -> str:
        parts = []
        if "cp_cm_vs_lh_lv" in checks:
            parts.append(f"CP+CM = LH+LV: {checks['cp_cm_vs_lh_lv']:.1e}")
        for key, label in (("LH_even_residual", "LH even"), ("LV_even_residual", "LV even"), ("CD_odd_residual", "CD odd")):
            if key in checks:
                parts.append(f"{label}: {checks[key]:.1e}")
        if not parts:
            return "Checks: —"
        note = "  (even/odd checks hold only with a mirror perpendicular to the cut)" if "CD_odd_residual" in checks else ""
        return "Checks: " + ", ".join(parts) + note

    def _emit_map(self, *_):
        if not self.result:
            return
        p = self.combo_show.currentData()
        maps = self.result["maps"]
        self.maps_ready.emit({
            "k": maps["k"], "E": maps["E"], "map": maps["maps"][p], "pol": p,
            "title": f"B2 {p} — hv {self.result['meta']['hv']:g} eV, {self.result['meta']['final_state']}",
            "diverging": p == "CD",
        })

    def push_to_workspace(self):
        if not self.result:
            return
        name, ok = QInputDialog.getText(self, "Push to Workspace", "Base name (one DataTree per polarization + CD):", text="qe_b2")
        if not (ok and name):
            return
        pushed = []
        for p, tensor in self.result["tensors"].items():
            global_workspace.push_spectroscopy_data(f"{name}_{p}", tensor)
            pushed.append(f"{name}_{p}")
        QMessageBox.information(self, "ARPES from QE", "Pushed: " + ", ".join(pushed))
