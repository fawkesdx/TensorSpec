"""Two-sheet charge-transfer estimate from two work functions (DFT suite helper dialog)."""
from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
)

from tensorspec.core.dft.qe_workfunction import SheetModel, solve_charge_transfer


class _SheetBox(QGroupBox):
    def __init__(self, title: str, wf: float, *, dirac: bool = False, parent=None):
        super().__init__(title, parent)
        form = QFormLayout(self)
        self.line_label = QLineEdit(title)
        form.addRow("Label:", self.line_label)
        self.spin_wf = QDoubleSpinBox()
        self.spin_wf.setRange(0.0, 20.0)
        self.spin_wf.setDecimals(4)
        self.spin_wf.setSuffix(" eV")
        self.spin_wf.setValue(wf)
        form.addRow("Work function:", self.spin_wf)
        self.combo_model = QComboBox()
        self.combo_model.addItem("Dirac cone (ħ v_F √(πn))", "dirac")
        self.combo_model.addItem("DOS at E_F (n / D)", "dos")
        self.combo_model.addItem("Metallic (no shift)", "metal")
        self.combo_model.setCurrentIndex(0 if dirac else 1)
        form.addRow("Band filling:", self.combo_model)
        self.spin_vf = QDoubleSpinBox()
        self.spin_vf.setRange(0.0, 1e7)
        self.spin_vf.setDecimals(0)
        self.spin_vf.setSuffix(" m/s")
        self.spin_vf.setValue(1.0e6)
        form.addRow("v_F:", self.spin_vf)
        self.spin_dos = QDoubleSpinBox()
        self.spin_dos.setRange(0.0, 1e6)
        self.spin_dos.setDecimals(3)
        self.spin_dos.setSuffix(" ×10¹² /(eV·cm²)")
        self.spin_dos.setValue(400.0)
        self.spin_dos.setToolTip("Density of states at E_F per unit area; e.g. 4e14 /(eV cm²) -> 400.")
        form.addRow("D(E_F):", self.spin_dos)
        self.combo_model.currentIndexChanged.connect(self._sync)
        self._sync()

    def _sync(self, *_):
        m = self.combo_model.currentData()
        self.spin_vf.setEnabled(m == "dirac")
        self.spin_dos.setEnabled(m == "dos")

    def model(self) -> SheetModel:
        m = self.combo_model.currentData()
        return SheetModel(
            v_fermi_m_s=self.spin_vf.value() if m == "dirac" else None,
            dos_per_ev_cm2=self.spin_dos.value() * 1e12 if m == "dos" else None,
            label=self.line_label.text().strip() or self.title(),
        )


class ChargeTransferDialog(QDialog):
    """Solve dWF = dmu_A(n) + dmu_B(n) + e n d / (eps0 eps_r) for the transferred density."""

    def __init__(self, wf_a: float = 4.24, wf_b: float = 4.41, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Charge transfer between two sheets")
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(
            "Electrons flow from the lower to the higher work function until the Fermi levels\n"
            "line up: dWF = dμ_A(n) + dμ_B(n) + e·n·d / (ε₀ ε_r)."
        ))
        self.box_a = _SheetBox("sheet A", wf_a, dirac=True)
        self.box_b = _SheetBox("sheet B", wf_b, dirac=False)
        lay.addWidget(self.box_a)
        lay.addWidget(self.box_b)
        form = QFormLayout()
        self.spin_d = QDoubleSpinBox()
        self.spin_d.setRange(0.01, 100.0)
        self.spin_d.setDecimals(3)
        self.spin_d.setSuffix(" nm")
        self.spin_d.setValue(0.35)
        form.addRow("Interlayer distance d:", self.spin_d)
        self.spin_eps = QDoubleSpinBox()
        self.spin_eps.setRange(1.0, 100.0)
        self.spin_eps.setDecimals(2)
        self.spin_eps.setValue(1.0)
        form.addRow("ε_r (gap):", self.spin_eps)
        lay.addLayout(form)
        self.btn_solve = QPushButton("Solve")
        self.btn_solve.clicked.connect(self.solve)
        lay.addWidget(self.btn_solve)
        self.lbl_result = QLabel("—")
        self.lbl_result.setWordWrap(True)
        lay.addWidget(self.lbl_result)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
        self.result_obj = None

    def solve(self):
        try:
            self.result_obj = solve_charge_transfer(
                self.box_a.spin_wf.value(),
                self.box_b.spin_wf.value(),
                self.box_a.model(),
                self.box_b.model(),
                d_nm=self.spin_d.value(),
                eps_r=self.spin_eps.value(),
            )
            self.lbl_result.setText(self.result_obj.summary())
        except Exception as exc:  # noqa: BLE001
            self.result_obj = None
            self.lbl_result.setText(f"Could not solve: {exc}")
