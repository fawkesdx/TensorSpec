import dataclasses
import json
import os
import subprocess
import sys
import stat as statmod
from pathlib import Path
from PySide6.QtCore import QThread, Signal
import numpy as np
from PySide6.QtWidgets import (QWidget, QFormLayout, QGroupBox, QComboBox, 
                               QSpinBox, QDoubleSpinBox, QHBoxLayout, QLineEdit, QPushButton, 
                               QMessageBox, QPlainTextEdit, QVBoxLayout, QCheckBox, QLabel,
                               QProgressDialog, QApplication, QInputDialog, QTableWidget,
                               QTableWidgetItem, QHeaderView)

from pymatgen.core import Structure

from tensorspec.core.dft.qe_generator import QEInputGenerator, build_if_pos_mask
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
    valence_electrons,
)
from tensorspec.core.dft.magnetic_spec import (
    MagneticSpec,
    afm_split_spec,
    collinear_spec,
)
from tensorspec.core.compute import cluster_paths as cp
from tensorspec.core.compute.qe_pipeline import (
    PipelineCommands,
    PipelineStages,
    build_qe_pipeline_script,
)
from tensorspec.core.dft.qe_bands_io import group_weights, load_qe_band_run, magnetization_summary
from tensorspec.core.dft.qe_workfunction import work_function
from tensorspec.gui.components.charge_transfer_dialog import ChargeTransferDialog
from tensorspec.core.workspace import global_workspace
from tensorspec.gui.services.sshproxy_auth import refresh_sshproxy_login
from tensorspec.gui.services.host_key_prompt import ensure_host_key_trusted

RELAXED_CIF = "relaxed_structure.cif"
_LOCAL_REPO_ROOT = str(Path(__file__).resolve().parents[3])


def pipeline_python_env(cluster=None) -> tuple[str, str]:
    """Return (bash_exports, powershell_assigns) for PYTHON + PYTHONPATH.

    Remote: cluster ``python`` / ``repo_root``. Local: this interpreter + checkout.
    Needed so ``"$PYTHON" -m tensorspec.core.dft.sync_after_relax`` works in pipelines.
    """
    if cluster:
        py = cp.python_bin(cluster)
        root = cp.repo_root(cluster)
    else:
        py = sys.executable
        root = _LOCAL_REPO_ROOT
    bash = (
        f'export PYTHON="{py}"\n'
        f'export PYTHONPATH="{root}:${{PYTHONPATH}}"\n'
    )
    ps = (
        f"$env:PYTHON='{py}'\n"
        f"$env:PYTHONPATH='{root};' + $env:PYTHONPATH\n"
    )
    return bash, ps


class QEFetchThread(QThread):
    """Download ARPES-useful QE/Wannier outputs from remote job dir."""

    progress = Signal(str)
    finished_signal = Signal(bool, str)

    def __init__(self, cluster, out_dir):
        super().__init__()
        self.cluster = cluster
        self.out_dir = out_dir

    def run(self):
        try:
            self.progress.emit("Connecting...")
            ssh = cp.new_ssh_client(self.cluster)
            cp.ssh_connect(ssh, self.cluster, timeout=20)
            sftp = ssh.open_sftp()
            remote_dir = cp.job_dir(self.cluster, "qe")
            os.makedirs(self.out_dir, exist_ok=True)

            attrs = sftp.listdir_attr(remote_dir)
            candidates = [
                a
                for a in attrs
                if statmod.S_ISREG(a.st_mode) and cp.is_arpes_fetch_candidate(a.filename)
            ]
            if not candidates:
                sftp.close()
                ssh.close()
                self.finished_signal.emit(
                    False, f"No ARPES package files found in {remote_dir}"
                )
                return

            fetched = []
            for i, file_attr in enumerate(candidates, 1):
                name = file_attr.filename
                size_mb = (file_attr.st_size or 0) / (1024 * 1024)
                self.progress.emit(
                    f"[{i}/{len(candidates)}] {name} ({size_mb:.1f} MB)..."
                )
                sftp.get(f"{remote_dir}/{name}", os.path.join(self.out_dir, name))
                fetched.append(f"{name} ({size_mb:.1f} MB)")

            sftp.close()
            ssh.close()
            summary = "\n".join(fetched)
            self.finished_signal.emit(
                True,
                f"Fetched {len(fetched)} file(s) into '{self.out_dir}':\n\n{summary}",
            )
        except Exception as exc:
            self.finished_signal.emit(False, str(exc))


class QERunnerThread(QThread):
    log_signal = Signal(str)
    finished_signal = Signal(bool, str)

    def __init__(self, script_content, out_dir, cluster=None, mpi_ranks=1):
        super().__init__()
        self.script_content = script_content
        self.out_dir = out_dir
        self.cluster = cluster
        self.mpi_ranks = max(1, int(mpi_ranks))

    def run(self):
        import os, subprocess
        is_win = os.name == 'nt'
        script_name = "run_pipeline.ps1" if is_win else "run_pipeline.sh"
        script_path = os.path.join(self.out_dir, script_name)
        
        try:
            # 1. Save the GUI text box content as the appropriate script type
            with open(script_path, "w") as f:
                f.write(self.script_content)
                
            if self.cluster and self.cluster != "local":
                # --- REMOTE EXECUTION ---
                self.log_signal.emit(f"Connecting to {self.cluster['host']}...")
                ssh = cp.new_ssh_client(self.cluster)
                cp.ssh_connect(ssh, self.cluster, timeout=15)
                
                remote_dir = cp.job_dir(self.cluster, "qe")
                
                sftp = ssh.open_sftp()
                try:
                    sftp.mkdir(cp.heavy_root(self.cluster))
                except OSError:
                    pass
                try:
                    sftp.mkdir(remote_dir)
                except OSError:
                    pass
                
                # Upload only necessary input files to avoid uploading 10GB+ of old data!
                self.log_signal.emit(f"Uploading input files to {remote_dir}...")
                allowed_exts = ['.in', '.win', '.sh', '.ps1', '.cif', '.json']
                for file_name in os.listdir(self.out_dir):
                    local_f = os.path.join(self.out_dir, file_name)
                    if os.path.isfile(local_f) and any(file_name.endswith(ext) for ext in allowed_exts):
                        sftp.put(local_f, f"{remote_dir}/{file_name}")
                
                # Make sure pseudo directory exists and is uploaded
                pseudo_dir_local = os.path.join(self.out_dir, "pseudo")
                if os.path.isdir(pseudo_dir_local):
                    try:
                        sftp.mkdir(f"{remote_dir}/pseudo")
                    except OSError:
                        pass
                    for p_file in os.listdir(pseudo_dir_local):
                        p_local = os.path.join(pseudo_dir_local, p_file)
                        if os.path.isfile(p_local):
                            sftp.put(p_local, f"{remote_dir}/pseudo/{p_file}")

                if cp.is_slurm(self.cluster):
                    sbatch_content = cp.build_qe_slurm_batch(
                        self.cluster,
                        remote_dir=remote_dir,
                        script_name=script_name,
                        mpi_ranks=self.mpi_ranks,
                    )
                    with sftp.file(f"{remote_dir}/job.sbatch", "w") as f:
                        f.write(sbatch_content)
                    cmd = f"cd {remote_dir} && sbatch job.sbatch"
                    msg_type = "via SLURM Queue"
                    self.log_signal.emit(
                        f"SLURM: account={cp.slurm_account(self.cluster)} "
                        f"qos={cp.slurm_qos(self.cluster)} "
                        f"constraint={cp.slurm_constraint(self.cluster)} "
                        f"time={cp.slurm_walltime(self.cluster)} "
                        f"ntasks={self.mpi_ranks}"
                    )
                else:
                    cmd = (
                        f"bash -lc 'cd {remote_dir} && "
                        f"{cp.shell_thread_limits(one_line=True)} && "
                        f"{cp.qe_env_exports(self.cluster, one_line=True)} && "
                        f"nohup bash {script_name} > sys.out.full 2>&1 &'"
                    )
                    msg_type = "via Background Daemon"

                sftp.close()
                    
                self.log_signal.emit(f"Dispatching execution {msg_type}...")
                stdin, stdout, stderr = ssh.exec_command(cmd)
                out = stdout.read().decode()
                err = stderr.read().decode()
                
                ssh.close()
                
                self.log_signal.emit(out.strip())
                if err.strip():
                    self.log_signal.emit(f"STDERR: {err.strip()}")
                if cp.is_slurm(self.cluster) and "error:" in (out + err).lower():
                    self.finished_signal.emit(
                        False,
                        "Slurm submit failed — check qos/time limits (debug max 30 min).",
                    )
                    return
                    
                self.finished_signal.emit(True, f"Remote Dispatch Complete! Logs at: {remote_dir}/sys.out.full")
                return

            # --- LOCAL EXECUTION ---
            if not is_win:
                os.chmod(script_path, 0o755)
                cmd = ["/bin/bash", script_name]
            else:
                cmd = ["powershell.exe", "-ExecutionPolicy", "Bypass", "-File", script_name]
            
            process = subprocess.Popen(
                cmd,
                cwd=self.out_dir,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1
            )
            
            for line in process.stdout:
                self.log_signal.emit(line.strip())
            
            process.wait()
            
            if process.returncode == 0:
                self.finished_signal.emit(True, "Pipeline finished successfully!")
            else:
                self.finished_signal.emit(False, f"Process failed with exit code {process.returncode}.")
                
        except Exception as e:
            self.finished_signal.emit(False, f"An error occurred: {str(e)}")


class QEBandLoadThread(QThread):
    """Parse a finished bands.x / projwfc.x run (atomic_proj.xml can be GBs) off the GUI thread."""

    progress = Signal(int, int)
    finished_signal = Signal(bool, object)

    def __init__(self, out_dir, prefix):
        super().__init__()
        self.out_dir = out_dir
        self.prefix = prefix

    def run(self):
        try:
            run = load_qe_band_run(self.out_dir, self.prefix, progress=lambda i, n: self.progress.emit(i, n))
            self.finished_signal.emit(True, run)
        except Exception as exc:  # noqa: BLE001
            self.finished_signal.emit(False, str(exc))


class QEGeneratorPanel(QWidget):
    #: emitted with a dict {run, fat, spin, node_pos, node_labels, title} after a band run was parsed
    bands_run_loaded = Signal(dict)
    workfunction_loaded = Signal(object)

    def __init__(self, engine_reference, parent=None):
        super().__init__(parent)
        self.engine = engine_reference  
        self.is_viewing = True 
        self._setup_ui()

    def _setup_ui(self):
        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(0, 0, 0, 0)

        qe_group = QGroupBox("Quantum Espresso & Wannier90 Pipeline")
        qe_group.setStyleSheet("QGroupBox { font-weight: bold; }")
        qe_form = QFormLayout(qe_group)

        # Basic Parameters
        self.spin_ecut = QSpinBox()
        self.spin_ecut.setRange(20, 200); self.spin_ecut.setValue(60)
        qe_form.addRow("Wavefunction Cutoff (Ry):", self.spin_ecut)
        
        self.combo_magnetic = QComboBox()
        self.combo_magnetic.addItem("Off (nonmagnetic)", "off")
        self.combo_magnetic.addItem("Collinear (FM / ferrimag)", "collinear")
        self.combo_magnetic.addItem("AFM (collinear, type-split)", "afm")
        self.combo_magnetic.addItem("Noncollinear", "noncolin")
        self.combo_magnetic.addItem("Noncollinear + SOC", "soc")
        self.combo_magnetic.setToolTip(
            "Off: nspin=1.\n"
            "Collinear: nspin=2 + starting_magnetization per species.\n"
            "AFM: split magnetic sites into El_up/El_dn (same UPF, ±mag).\n"
            "Noncollinear / +SOC: noncolin; SOC also needs FR/REL pseudos."
        )
        qe_form.addRow("Magnetic / relativistic:", self.combo_magnetic)
        # Back-compat alias: some code paths still read chk_soc
        self.chk_soc = QCheckBox("Inject Spin-Orbit Coupling Math")
        self.chk_soc.setVisible(False)

        self.mag_table_host = QWidget()
        self.mag_table_layout = QFormLayout(self.mag_table_host)
        self.mag_table_layout.setContentsMargins(0, 0, 0, 0)
        self._mag_spins: dict[str, QDoubleSpinBox] = {}
        qe_form.addRow("Starting mag:", self.mag_table_host)

        afm_row = QHBoxLayout()
        self.btn_afm_split = QPushButton("AFM: split selected element(s)")
        self.btn_afm_split.setToolTip(
            "Duplicate magnetic element as El_up / El_dn with ±starting_magnetization. "
            "Build magnetic supercell in Crystal first if AFM order needs it."
        )
        self.btn_afm_split.clicked.connect(self._afm_split_clicked)
        afm_row.addWidget(self.btn_afm_split)
        afm_wrap = QWidget()
        afm_wrap.setLayout(afm_row)
        qe_form.addRow("", afm_wrap)
        self._pending_afm_elements: list[str] = []
        self.combo_magnetic.currentIndexChanged.connect(self._sync_magnetic_ui)
        self._sync_magnetic_ui()
        
        self.spin_nbnd = QSpinBox()
        self.spin_nbnd.setRange(1, 2000); self.spin_nbnd.setValue(12)
        nbnd_row = QHBoxLayout()
        nbnd_row.addWidget(self.spin_nbnd)
        self.btn_nbnd_suggest = QPushButton("Suggest")
        self.btn_nbnd_suggest.setToolTip(
            "Occupied bands from the UPF valence charge (spinor bands = N_e with SOC, "
            "N_e/2 otherwise) + 20 % + 4."
        )
        self.btn_nbnd_suggest.clicked.connect(self.suggest_nbnd)
        nbnd_row.addWidget(self.btn_nbnd_suggest)
        qe_form.addRow("Number of Bands (nbnd):", nbnd_row)
        
        # 1. Wannier Hybridization Toggle
        self.combo_wannier_mode = QComboBox()
        self.combo_wannier_mode.addItems([
            "Atomic Projections (Chinook ARPES)", 
            "Maximally Localized (WannierTools)"
        ])
        qe_form.addRow("Wannier Mode:", self.combo_wannier_mode)
        self.chk_wannier_stage = QCheckBox("Run Wannier90 stages (nscf → pw2wannier90 → wannier90)")
        self.chk_wannier_stage.setChecked(True)
        qe_form.addRow("Wannier stages:", self.chk_wannier_stage)

        # --- Ab-initio band structure: bands -> bands.x -> projwfc.x (independent of Wannier) ---
        bands_host = QWidget()
        bands_layout = QFormLayout(bands_host)
        bands_layout.setContentsMargins(0, 0, 0, 0)
        self.chk_bands_stage = QCheckBox("bands → bands.x → projwfc.x on the k-path")
        self.chk_bands_stage.setChecked(False)
        self.chk_bands_stage.setToolTip(
            "Adds calculation='bands' (K_POINTS crystal_b), bands.x (filband, lsym=.false.)\n"
            "and projwfc.x (filproj; atomic_proj.xml kept and gzipped) to the run script."
        )
        bands_layout.addRow(self.chk_bands_stage)
        self.combo_bands_kpath = QComboBox()
        self.combo_bands_kpath.addItem("Auto-detect (pymatgen, 2D-aware)", "auto")
        self.combo_bands_kpath.addItem("Custom (coords ; labels)", "custom")
        bands_layout.addRow("k-path:", self.combo_bands_kpath)
        self.line_bands_kcoords = QLineEdit("0,0.5,0; 0,0,0; 0.5,0,0")
        self.line_bands_klabels = QLineEdit("Y; G; X")
        bands_layout.addRow("Custom coords (frac):", self.line_bands_kcoords)
        bands_layout.addRow("Custom labels:", self.line_bands_klabels)
        self.spin_bands_npts = QSpinBox()
        self.spin_bands_npts.setRange(2, 1000)
        self.spin_bands_npts.setValue(60)
        bands_layout.addRow("Points / segment:", self.spin_bands_npts)
        self.chk_bands_lsigma = QCheckBox("bands.x lsigma(3): spin-z per band (noncollinear)")
        bands_layout.addRow(self.chk_bands_lsigma)
        plot_row = QHBoxLayout()
        self.combo_fatband = QComboBox()
        self.combo_fatband.addItem("plain lines", "none")
        self.combo_fatband.addItem("fat bands: element", "element")
        self.combo_fatband.addItem("fat bands: l (s/p/d)", "l")
        self.combo_fatband.addItem("fat bands: atom", "atom")
        self.combo_fatband.addItem("fat bands: layer (median z)", "layer")
        plot_row.addWidget(self.combo_fatband)
        self.chk_plot_spin = QCheckBox("spin-z colour")
        plot_row.addWidget(self.chk_plot_spin)
        self.btn_plot_bands = QPushButton("📊 Plot ab-initio bands")
        self.btn_plot_bands.setToolTip(
            "Parse <prefix>_bands.dat.gnu, scf.out (E_F, magnetization), projwfc.out and\n"
            "atomic_proj.xml(.gz) from the output directory and draw E - E_F on the canvas."
        )
        self.btn_plot_bands.clicked.connect(self.plot_ab_initio_bands)
        plot_row.addWidget(self.btn_plot_bands)
        bands_layout.addRow("Plot:", plot_row)
        qe_form.addRow("Ab-initio bands:", bands_host)
        self.combo_bands_kpath.currentIndexChanged.connect(self._sync_bands_ui)
        self.chk_bands_stage.toggled.connect(self._sync_bands_ui)

        # --- Work function: pp.x plot_num=11 -> average.x (planar average of the potential) ---
        wf_host = QWidget()
        wf_layout = QFormLayout(wf_host)
        wf_layout.setContentsMargins(0, 0, 0, 0)
        self.chk_wf_stage = QCheckBox("pp.x (plot_num=11) → average.x after scf")
        self.chk_wf_stage.setChecked(False)
        self.chk_wf_stage.setToolTip(
            "Writes pp.in (electrostatic potential) and avg.in (planar average along z, 600 pts,\n"
            "3 bohr window) and runs them after scf. With assume_isolated='2D' the vacuum level is 0\n"
            "between the slab and the cutoff plane, so WF = -E_F; otherwise the vacuum plateau is read."
        )
        wf_layout.addRow(self.chk_wf_stage)
        wf_row = QHBoxLayout()
        self.btn_read_wf = QPushButton("⚡ Read work function")
        self.btn_read_wf.setToolTip("Parse avg.dat + scf.out from the output directory; plots V(z) on the canvas.")
        self.btn_read_wf.clicked.connect(self.read_work_function)
        wf_row.addWidget(self.btn_read_wf)
        self.btn_charge_transfer = QPushButton("Charge transfer…")
        self.btn_charge_transfer.setToolTip(
            "Two-sheet estimate: dWF = ħv_F√(πn) or n/D(E_F) per sheet + e n d/(ε0 εr)."
        )
        self.btn_charge_transfer.clicked.connect(self.open_charge_transfer)
        wf_row.addWidget(self.btn_charge_transfer)
        self.lbl_wf_result = QLabel("—")
        wf_row.addWidget(self.lbl_wf_result, 1)
        wf_layout.addRow("Result:", wf_row)
        qe_form.addRow("Work function:", wf_host)
        self._last_wf = None

        kmesh_layout = QHBoxLayout()
        self.spin_kx = QSpinBox(); self.spin_kx.setRange(1, 20); self.spin_kx.setValue(6)
        self.spin_ky = QSpinBox(); self.spin_ky.setRange(1, 20); self.spin_ky.setValue(6)
        self.spin_kz = QSpinBox(); self.spin_kz.setRange(1, 20); self.spin_kz.setValue(6)
        kmesh_layout.addWidget(self.spin_kx); kmesh_layout.addWidget(self.spin_ky); kmesh_layout.addWidget(self.spin_kz)
        qe_form.addRow("k-Mesh Grid:", kmesh_layout)

        self.combo_geometry = QComboBox()
        self.combo_geometry.addItem("Relax ions (fixed cell)", "relax_ions")
        self.combo_geometry.addItem("SCF only (no relax)", "scf_only")
        self.combo_geometry.addItem("vc-relax (advanced)", "vc_relax")
        self.combo_geometry.setToolTip(
            "Relax ions: fixed cell (default for 2D stacks).\n"
            "vc-relax: also relaxes cell vectors — sync_after_relax currently\n"
            "updates ionic positions only (cell from template until CELL parse lands)."
        )
        qe_form.addRow("Geometry:", self.combo_geometry)

        self.combo_selective = QComboBox()
        self.combo_selective.addItem("None", "none")
        self.combo_selective.addItem("Fix stack layer N (_LN)", "fix_reference")
        self.combo_selective.addItem("Fix bottom layer (min z)", "fix_bottom")
        self.combo_selective.addItem("Fix species…", "fix_species")
        self.combo_selective.addItem("z only (all atoms)", "z_only")
        self.combo_selective.addItem("z only for species…", "z_only_species")
        self.combo_selective.addItem("z only for stack layer N", "z_only_layer")
        self.combo_selective.setToolTip(
            "Hold selected atoms fixed during ionic relax (QE if_pos).\n"
            "Stack layer N: sites tagged _LN (Push stack order).\n"
            "Bottom layer: all sites at minimum fractional z.\n"
            "z only: if_pos = 0 0 1 (atoms slide along the normal only)."
        )
        sel_row = QHBoxLayout()
        sel_row.addWidget(self.combo_selective)
        self.combo_selective_species = QComboBox()
        self.combo_selective_species.setToolTip("Species for the 'species…' masks")
        sel_row.addWidget(self.combo_selective_species)
        self.spin_selective_layer = QSpinBox()
        self.spin_selective_layer.setRange(1, 20)
        self.spin_selective_layer.setValue(1)
        self.spin_selective_layer.setPrefix("L")
        self.spin_selective_layer.setToolTip("Stack layer index for the 'layer N' masks")
        sel_row.addWidget(self.spin_selective_layer)
        qe_form.addRow("Fix atoms during relax:", sel_row)
        self.combo_geometry.currentIndexChanged.connect(self._sync_selective_dynamics_ui)
        self.combo_selective.currentIndexChanged.connect(self._sync_selective_dynamics_ui)

        self.chk_vdw = QCheckBox("vdW DFT-D3 (recommended for 2D stacks)")
        self.chk_vdw.setChecked(False)
        qe_form.addRow("Dispersion:", self.chk_vdw)

        # --- Slab options: 2D Coulomb cutoff, DFT+U, gate doping, cutoff hints ---
        self.chk_2d = QCheckBox("assume_isolated = '2D' (slab Coulomb cutoff)")
        self.chk_2d.setToolTip(
            "Truncate the Coulomb interaction along c (Sohier et al. 2017). Needs the slab\n"
            "centred at c/2 and c > 2 x (slab thickness + ~2 Å). Auto-suggested when the\n"
            "cell has c > 12 Å with a vacuum gap. With it the vacuum level is 0 eV."
        )
        qe_form.addRow("2D cutoff:", self.chk_2d)

        hub_host = QWidget()
        hub_layout = QVBoxLayout(hub_host)
        hub_layout.setContentsMargins(0, 0, 0, 0)
        self.table_hubbard = QTableWidget(0, 3)
        self.table_hubbard.setHorizontalHeaderLabels(["species", "manifold", "U (eV)"])
        self.table_hubbard.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table_hubbard.setMaximumHeight(90)
        self.table_hubbard.setToolTip(
            "QE 7.x HUBBARD {ortho-atomic} card, rows 'U W-5d 2.5'. The manifold is\n"
            "principal number + l letter and must match a PP_CHI label of the UPF.\n"
            "With fully relativistic UPFs DFT+U needs the SOC mode (pw.x average_pp rule)."
        )
        hub_layout.addWidget(self.table_hubbard)
        hub_btns = QHBoxLayout()
        self.btn_hubbard_add = QPushButton("＋ U")
        self.btn_hubbard_add.clicked.connect(self._hubbard_add_clicked)
        self.btn_hubbard_del = QPushButton("－")
        self.btn_hubbard_del.clicked.connect(self._hubbard_remove_clicked)
        hub_btns.addWidget(self.btn_hubbard_add)
        hub_btns.addWidget(self.btn_hubbard_del)
        hub_btns.addStretch()
        hub_layout.addLayout(hub_btns)
        qe_form.addRow("DFT+U:", hub_host)

        gate_row = QHBoxLayout()
        self.chk_gate = QCheckBox("Gate")
        self.chk_gate.setToolTip(
            "Charged-plate doping: gate = .true. (&CONTROL) with tot_charge / zgate\n"
            "(&SYSTEM). Carrier density > 0 adds electrons; the plate sits halfway\n"
            "between the slab face and the cell boundary. Works with the 2D cutoff\n"
            "(QE 7.5). relaxz = .false., block = .false."
        )
        gate_row.addWidget(self.chk_gate)
        self.spin_gate_density = QDoubleSpinBox()
        self.spin_gate_density.setRange(-1000.0, 1000.0)
        self.spin_gate_density.setDecimals(3)
        self.spin_gate_density.setValue(1.0)
        self.spin_gate_density.setSuffix(" ×10¹² e/cm²")
        self.spin_gate_density.setEnabled(False)
        gate_row.addWidget(self.spin_gate_density)
        self.combo_gate_side = QComboBox()
        self.combo_gate_side.addItem("plate above", "above")
        self.combo_gate_side.addItem("plate below", "below")
        self.combo_gate_side.setEnabled(False)
        gate_row.addWidget(self.combo_gate_side)
        self.lbl_gate_charge = QLabel("")
        gate_row.addWidget(self.lbl_gate_charge)
        gate_row.addStretch()
        self.chk_gate.toggled.connect(self._sync_gate_ui)
        self.spin_gate_density.valueChanged.connect(self._sync_gate_ui)
        qe_form.addRow("Doping:", gate_row)

        self.lbl_cutoff_hint = QLabel("Cutoff hints: load a structure")
        self.lbl_cutoff_hint.setWordWrap(True)
        self.lbl_cutoff_hint.setStyleSheet("color: #888;")
        qe_form.addRow("UPF hints:", self.lbl_cutoff_hint)
        self.spin_ecut.valueChanged.connect(self._refresh_cutoff_hint)
        self.combo_magnetic.currentIndexChanged.connect(self._refresh_cutoff_hint)

        self.line_outdir = QLineEdit("./qe_workspace")
        qe_form.addRow("Output Directory:", self.line_outdir)

        # Parallel setup — separate ranks for pw.x vs pw2wannier90 (FFT limit on Wannier step)
        parallel_layout = QHBoxLayout()
        self.chk_mpi = QCheckBox("Use MPI")
        self.chk_mpi.setChecked(True)
        self.spin_pw_cores = QSpinBox()
        self.spin_pw_cores.setRange(1, 256)
        self.spin_pw_cores.setValue(8)
        self.spin_pw_cores.setToolTip(
            "MPI ranks for pw.x (scf + nscf). Workstation / Daemon: start ~8. "
            "Large HPC CPU nodes: often up to 128 (auto when Compute Target=SLURM)."
        )
        self.spin_wannier_cores = QSpinBox()
        self.spin_wannier_cores.setRange(1, 256)
        self.spin_wannier_cores.setValue(8)
        self.spin_wannier_cores.setToolTip(
            "MPI ranks for pw2wannier90.x only. Must not exceed smallest FFT dimension. "
            "Workstation: keep ≤8–16. HPC nodes often ≤36. wannier90.x stays serial."
        )
        parallel_layout.addWidget(self.chk_mpi)
        parallel_layout.addWidget(QLabel("pw.x"))
        parallel_layout.addWidget(self.spin_pw_cores)
        parallel_layout.addWidget(QLabel("pw2wan"))
        parallel_layout.addWidget(self.spin_wannier_cores)
        parallel_layout.addStretch()
        qe_form.addRow("Parallel Execution:", parallel_layout)

        # --- PWscf backend: CPU MPI (default) or QE-native CUDA ---
        self.combo_pw_backend = QComboBox()
        self.combo_pw_backend.addItem("CPU (MPI pw.x)", "cpu")
        self.combo_pw_backend.addItem("GPU (CUDA pw.x)", "gpu")
        self.combo_pw_backend.setToolTip(
            "GPU: run a CUDA build of pw.x (it uses the GPU automatically; there is no "
            "use_gpu input variable). Only CUDA_VISIBLE_DEVICES and the rank count change. "
            "Mac/local conda pw.x is usually CPU-only."
        )
        self.combo_gpu_device = QComboBox()
        self.combo_gpu_device.addItem("GPU 0", "0")
        self.combo_gpu_device.addItem("GPU 1", "1")
        self.combo_gpu_device.addItem("Both GPUs (0+1)", "0,1")
        self.combo_gpu_device.setEnabled(False)
        self.combo_gpu_device.setToolTip(
            "CUDA_VISIBLE_DEVICES for pw.x. MPI ranks should match GPU count."
        )
        self.combo_pw_backend.currentIndexChanged.connect(self._sync_pw_backend_ui)
        self.combo_gpu_device.currentIndexChanged.connect(self._sync_pw_backend_ui)
        qe_form.addRow("PWscf backend:", self.combo_pw_backend)
        qe_form.addRow("CUDA device(s):", self.combo_gpu_device)

        # --- MACHINE AGNOSTIC EXECUTABLES ---
        self.line_pw_cmd = QLineEdit("pw.x")
        qe_form.addRow("pw.x Command:", self.line_pw_cmd)
        
        self.line_wan_cmd = QLineEdit("wannier90.x")
        qe_form.addRow("Wannier90 Command:", self.line_wan_cmd)

        self.line_pw2wan_cmd = QLineEdit("pw2wannier90.x")
        qe_form.addRow("pw2wan.x Command:", self.line_pw2wan_cmd)
        post_row = QHBoxLayout()
        self.line_bandsx_cmd = QLineEdit("bands.x")
        self.line_projwfc_cmd = QLineEdit("projwfc.x")
        self.line_pp_cmd = QLineEdit("pp.x")
        self.line_average_cmd = QLineEdit("average.x")
        for w in (self.line_bandsx_cmd, self.line_projwfc_cmd, self.line_pp_cmd, self.line_average_cmd):
            post_row.addWidget(w)
        qe_form.addRow("Post-processing:", post_row)

        self.btn_gen_qe = QPushButton("📄 Generate Input Files")
        self.btn_gen_qe.setStyleSheet("background-color: #e0a800; color: black; font-weight: bold;")
        qe_form.addRow(self.btn_gen_qe)
        
        # Text-Based Pipeline Script Editor
        self.script_editor = QPlainTextEdit()
        self.script_editor.setPlaceholderText("Click 'Generate Input Files' to auto-populate this bash script...")
        self.script_editor.setStyleSheet("background-color: #2b2b2b; color: #f8f8f2; font-family: monospace;")
        self.script_editor.setMaximumHeight(150)
        qe_form.addRow("Pipeline Script:", self.script_editor)

        # Compute Target Dropdown
        self.combo_cluster = QComboBox()
        self.combo_cluster.addItem("💻 Local (This Machine)", "local")
        self.populate_clusters()
        qe_form.addRow("Compute Target:", self.combo_cluster)



        self.btn_run_qe = QPushButton("🚀 Run Script")
        self.btn_run_qe.setStyleSheet("""
            QPushButton { background-color: #c82333; color: white; font-weight: bold; padding: 5px; }
            QPushButton:disabled { background-color: #5c161b; color: #888888; }
        """)
        qe_form.addRow(self.btn_run_qe)

        fetch_row = QHBoxLayout()
        self.btn_sshproxy_login = QPushButton("🔑 Refresh sshproxy Login")
        self.btn_sshproxy_login.setToolTip(
            "Run sshproxy (MFA) for auth: sshproxy clusters. Hidden for Daemon / local."
        )
        self.btn_sshproxy_login.clicked.connect(self.refresh_sshproxy_login)
        self.btn_fetch_wan = QPushButton("📥 Fetch ARPES Package")
        self.btn_fetch_wan.setStyleSheet("""
            QPushButton { background-color: #17a2b8; color: white; font-weight: bold; padding: 5px; }
            QPushButton:disabled { background-color: #0c5460; color: #888888; }
        """)
        self.btn_fetch_wan.setToolTip(
            "Download wannier90_hr.dat + logs/inputs for ARPES. "
            "Skips .mmn/.amn/wavefunctions."
        )
        self.btn_fetch_wan.clicked.connect(self.fetch_remote_outputs)
        fetch_row.addWidget(self.btn_sshproxy_login)
        fetch_row.addWidget(self.btn_fetch_wan)
        qe_form.addRow(fetch_row)

        self.btn_push_relaxed = QPushButton("Push relaxed structure to workspace")
        self.btn_push_relaxed.setEnabled(False)
        self.btn_push_relaxed.setToolTip(
            "Load relaxed_structure.cif from the output directory into Global Workspace."
        )
        self.btn_push_relaxed.clicked.connect(self.push_relaxed_to_workspace)
        qe_form.addRow(self.btn_push_relaxed)

        self.main_layout.addWidget(qe_group)

        # Live Console Elements
        self.toggle_view_btn = QPushButton("⏸ Pause Viewer (Keep Running)")
        self.toggle_view_btn.setCheckable(True)
        self.toggle_view_btn.clicked.connect(self.toggle_viewer)
        self.toggle_view_btn.hide()
        
        self.log_display = QPlainTextEdit()
        self.log_display.setReadOnly(True)
        self.log_display.setStyleSheet("background-color: #1e1e1e; color: #00ff00; font-family: monospace;")
        self.log_display.setMaximumHeight(200)
        self.log_display.hide()

        self.main_layout.addWidget(self.toggle_view_btn)
        self.main_layout.addWidget(self.log_display)

        self.btn_gen_qe.clicked.connect(self.generate_qe_files)
        self.btn_run_qe.clicked.connect(self.run_qe_script)
        self.chk_mpi.stateChanged.connect(self._sync_mpi_spinboxes)
        self.combo_cluster.currentIndexChanged.connect(self._on_cluster_changed)
        self.line_outdir.textChanged.connect(self._update_push_relaxed_button)
        self._sync_mpi_spinboxes()
        self._on_cluster_changed()
        self._sync_selective_dynamics_ui()
        self._update_push_relaxed_button()
        self._rebuild_mag_table()
        self._sync_gate_ui()
        self._sync_bands_ui()

    def _magnetic_mode(self) -> str:
        return self.combo_magnetic.currentData() or "off"

    def _sync_magnetic_ui(self, *_args):
        mode = self._magnetic_mode()
        self.chk_soc.setChecked(mode == "soc")
        show_table = mode in ("collinear", "afm", "noncolin", "soc")
        self.mag_table_host.setVisible(show_table)
        self.btn_afm_split.setVisible(mode == "afm")
        self._rebuild_mag_table()

    def _rebuild_mag_table(self):
        while self.mag_table_layout.rowCount():
            self.mag_table_layout.removeRow(0)
        self._mag_spins.clear()
        struct = getattr(getattr(self, "engine", None), "crystal_structure", None)
        if struct is None:
            return
        mode = self._magnetic_mode()
        default = 1.0 if mode in ("collinear", "afm", "noncolin", "soc") else 0.0
        for el in struct.composition.elements:
            spin = QDoubleSpinBox()
            spin.setRange(-10.0, 10.0)
            spin.setDecimals(3)
            spin.setSingleStep(0.1)
            spin.setValue(default if el.is_transition_metal else 0.0)
            self._mag_spins[el.symbol] = spin
            self.mag_table_layout.addRow(f"{el.symbol}:", spin)

    def _afm_split_clicked(self):
        struct = getattr(getattr(self, "engine", None), "crystal_structure", None)
        if struct is None:
            QMessageBox.warning(self, "No structure", "Load a crystal before AFM split.")
            return
        symbols = [el.symbol for el in struct.composition.elements]
        choice, ok = QInputDialog.getItem(
            self,
            "AFM split",
            "Element to split into El_up / El_dn (alternate sites):",
            symbols,
            0,
            False,
        )
        if not ok or not choice:
            return
        self._pending_afm_elements = [choice]
        QMessageBox.information(
            self,
            "AFM split queued",
            f"{choice}_up / {choice}_dn will be written on Generate "
            "(±starting_magnetization, alternate sites). "
            "Use a magnetic supercell from Crystal if the AFM order needs one.",
        )

    def _build_magnetic_spec(self) -> MagneticSpec:
        mode = self._magnetic_mode()
        struct = self.engine.crystal_structure
        if mode == "off":
            self._pending_afm_elements = []
            return MagneticSpec.off()
        if mode == "afm":
            els = getattr(self, "_pending_afm_elements", None) or [
                el.symbol for el in struct.composition.elements if el.is_transition_metal
            ]
            if not els:
                els = [struct.composition.elements[0].symbol]
            return afm_split_spec(struct, els)
        mags = {sym: float(spin.value()) for sym, spin in self._mag_spins.items()}
        if mode == "collinear":
            return collinear_spec(struct, mags)
        # noncolin / soc — scalar table → (0,0,mz)
        vecs = {sym: (0.0, 0.0, float(m)) for sym, m in mags.items()}
        return MagneticSpec(mode=mode, starting_magnetization=vecs)

    def _on_cluster_changed(self, _index=None):
        self._adapt_script_to_cluster()
        cluster = self.get_selected_cluster()
        self.btn_sshproxy_login.setVisible(cp.uses_sshproxy(cluster))
        # Workstation / Mac daemon: HPC-node 128/36 ranks break FFT (nnr) and OOM.
        # Auto-suggest small ranks when switching to non-SLURM (user can still edit).
        if cluster is None or not cp.is_slurm(cluster):
            if self.spin_pw_cores.value() >= 64:
                self.spin_pw_cores.setValue(8)
            if self.spin_wannier_cores.value() >= 32:
                self.spin_wannier_cores.setValue(8)
            # Daemon pw.x is usually a CPU conda build — leave GPU mode off when leaving SLURM.
            if self.combo_pw_backend.currentData() == "gpu":
                self.combo_pw_backend.setCurrentIndex(0)
        else:
            if self.spin_pw_cores.value() <= 16:
                self.spin_pw_cores.setValue(128)
            if self.spin_wannier_cores.value() <= 16:
                self.spin_wannier_cores.setValue(36)
        self._adapt_script_to_cluster()
    def refresh_sshproxy_login(self):
        cluster = self.get_selected_cluster()
        if not cluster:
            QMessageBox.information(self, "Info", "Select an sshproxy cluster as Compute Target.")
            return
        refresh_sshproxy_login(self, cluster)


    def _sync_mpi_spinboxes(self, _state=None):
        enabled = self.chk_mpi.isChecked()
        self.spin_pw_cores.setEnabled(enabled)
        self.spin_wannier_cores.setEnabled(enabled)

    def _sync_selective_dynamics_ui(self, *_args) -> None:
        geometry = self.combo_geometry.currentData()
        relax_enabled = geometry in ("relax_ions", "vc_relax")
        self.combo_selective.setEnabled(relax_enabled)

        struct = self.engine.crystal_structure
        has_tags = bool(struct is not None and "layer_tag" in struct.site_properties)
        model = self.combo_selective.model()
        for idx in range(self.combo_selective.count()):
            mode = self.combo_selective.itemData(idx)
            item = model.item(idx)
            if item is None or mode not in ("fix_reference", "z_only_layer"):
                continue
            item.setEnabled(has_tags)
            item.setToolTip(
                "Requires layer_tag from Crystal Push stack rebuild."
                if not has_tags
                else "Stack layer _LN (Push stack order)."
            )
        if not has_tags and self.combo_selective.currentData() in ("fix_reference", "z_only_layer"):
            self.combo_selective.setCurrentIndex(0)

        # species picker follows the loaded structure
        symbols = [el.symbol for el in struct.composition.elements] if struct is not None else []
        current = self.combo_selective_species.currentText()
        if symbols != [self.combo_selective_species.itemText(i) for i in range(self.combo_selective_species.count())]:
            self.combo_selective_species.blockSignals(True)
            self.combo_selective_species.clear()
            self.combo_selective_species.addItems(symbols)
            if current in symbols:
                self.combo_selective_species.setCurrentText(current)
            self.combo_selective_species.blockSignals(False)
        mode = self.combo_selective.currentData()
        self.combo_selective_species.setVisible(mode in ("fix_species", "z_only_species"))
        self.spin_selective_layer.setVisible(mode in ("fix_reference", "z_only_layer"))

    def refresh_for_structure(self) -> None:
        """Called by the DFT suite after a structure is loaded into the engine."""
        self._rebuild_mag_table()
        self._sync_selective_dynamics_ui()
        self._refresh_cutoff_hint()
        self._sync_gate_ui()
        struct = self.engine.crystal_structure
        if struct is not None:
            try:
                self.chk_2d.setChecked(suggest_2d_cutoff(struct))
            except Exception:
                pass

    def _pseudo_files_safe(self) -> dict[str, str]:
        struct = self.engine.crystal_structure
        if struct is None:
            return {}
        gen = QEInputGenerator(struct)
        try:
            return gen.pseudo_files(self._build_magnetic_spec())
        except Exception:
            return {}

    def _refresh_cutoff_hint(self, *_args) -> None:
        files = self._pseudo_files_safe()
        if not files:
            self.lbl_cutoff_hint.setText("Cutoff hints: load a structure (and UPF files in ./pseudo)")
            return
        text = cutoff_hint_summary(files, float(self.spin_ecut.value()))
        self.lbl_cutoff_hint.setText(text)
        self.lbl_cutoff_hint.setStyleSheet(
            "color: #c0392b;" if "below hint" in text else "color: #888;"
        )

    def _sync_gate_ui(self, *_args) -> None:
        on = self.chk_gate.isChecked()
        self.spin_gate_density.setEnabled(on)
        self.combo_gate_side.setEnabled(on)
        struct = self.engine.crystal_structure
        if on and struct is not None:
            gate = self._build_gate_spec()
            self.lbl_gate_charge.setText(
                f"tot_charge = {gate.tot_charge(struct):+.4f} e/cell, zgate = {gate.zgate(struct):.3f}"
            )
        else:
            self.lbl_gate_charge.setText("")

    def _build_gate_spec(self) -> GateSpec:
        return GateSpec(
            carrier_density_cm2=float(self.spin_gate_density.value()) * 1e12,
            plate=self.combo_gate_side.currentData() or "above",
        )

    def _hubbard_add_clicked(self):
        struct = self.engine.crystal_structure
        if struct is None:
            QMessageBox.warning(self, "No structure", "Load a crystal before adding Hubbard U.")
            return
        symbols = [el.symbol for el in struct.composition.elements]
        sym, ok = QInputDialog.getItem(self, "DFT+U", "Species:", symbols, 0, False)
        if not ok or not sym:
            return
        manifold = ""
        files = self._pseudo_files_safe()
        if sym in files:
            try:
                manifold = default_hubbard_manifold(files[sym]) or ""
            except Exception:
                manifold = ""
        manifold, ok = QInputDialog.getText(
            self, "DFT+U", f"Manifold for {sym} (principal number + l, e.g. 5d):", text=manifold
        )
        if not ok or not manifold.strip():
            return
        u, ok = QInputDialog.getDouble(self, "DFT+U", f"U for {sym}-{manifold} (eV):", 2.0, 0.0, 20.0, 2)
        if not ok:
            return
        row = self.table_hubbard.rowCount()
        self.table_hubbard.insertRow(row)
        for col, val in enumerate((sym, manifold.strip().lower(), f"{u:g}")):
            self.table_hubbard.setItem(row, col, QTableWidgetItem(val))

    def _hubbard_remove_clicked(self):
        row = self.table_hubbard.currentRow()
        if row < 0:
            row = self.table_hubbard.rowCount() - 1
        if row >= 0:
            self.table_hubbard.removeRow(row)

    def _hubbard_entries(self) -> list[HubbardU]:
        out = []
        for row in range(self.table_hubbard.rowCount()):
            cells = [self.table_hubbard.item(row, c) for c in range(3)]
            if any(c is None or not c.text().strip() for c in cells):
                continue
            try:
                out.append(HubbardU(cells[0].text().strip(), cells[1].text().strip().lower(), float(cells[2].text())))
            except ValueError:
                raise ValueError(f"Hubbard row {row + 1}: U must be a number.")
        return out

    def _build_extras(self, magnetic: MagneticSpec) -> QEExtras:
        """QEExtras from the UI; validates manifolds against the UPF files."""
        hubbard = self._hubbard_entries()
        files = self._pseudo_files_safe()
        for h in hubbard:
            base = magnetic.base_symbol(h.species)
            if base in files:
                h.manifold = resolve_hubbard_manifold(files[base], h.manifold)
        return QEExtras(
            assume_isolated_2d=self.chk_2d.isChecked(),
            hubbard=hubbard,
            gate=self._build_gate_spec() if self.chk_gate.isChecked() else None,
        )

    def suggest_nbnd(self):
        struct = self.engine.crystal_structure
        if struct is None:
            QMessageBox.warning(self, "No structure", "Load a crystal first.")
            return
        files = self._pseudo_files_safe()
        if not files:
            QMessageBox.warning(self, "No pseudopotentials", "No UPF files found for this structure.")
            return
        try:
            n_e = valence_electrons(struct, files)
        except Exception as exc:
            QMessageBox.critical(self, "nbnd", f"Could not read z_valence: {exc}")
            return
        spinor = self._magnetic_mode() in ("noncolin", "soc")
        nbnd = nbnd_suggestion(n_e, spinor=spinor)
        self.spin_nbnd.setValue(nbnd)
        occ = n_e if spinor else n_e / 2.0
        QMessageBox.information(
            self,
            "nbnd suggestion",
            f"{n_e:g} valence electrons per cell -> {occ:g} occupied "
            f"{'spinor ' if spinor else ''}bands.\nnbnd set to {nbnd} (occupied + 20 % + 4).",
        )

    def _sync_pw_backend_ui(self, _index=None):
        use_gpu = self.combo_pw_backend.currentData() == "gpu"
        self.combo_gpu_device.setEnabled(use_gpu)
        if use_gpu and self.chk_mpi.isChecked():
            dev = self.combo_gpu_device.currentData() or "0"
            n_ranks = 2 if "," in str(dev) else 1
            if self.spin_pw_cores.value() != n_ranks:
                self.spin_pw_cores.setValue(n_ranks)
            if self.spin_wannier_cores.value() != n_ranks:
                self.spin_wannier_cores.setValue(n_ranks)

    def _mpi_rank_settings(self):
        """Return (pw_ranks, wannier_ranks, slurm_ntasks) for script / Slurm generation."""
        if not self.chk_mpi.isChecked():
            return 1, 1, 1
        pw_ranks = max(1, int(self.spin_pw_cores.value()))
        wan_ranks = max(1, int(self.spin_wannier_cores.value()))
        return pw_ranks, wan_ranks, max(pw_ranks, wan_ranks)

    def _pw_backend_flags(self):
        """Return (use_gpu, cuda_devices, pw_ranks, wannier_ranks, slurm_ntasks)."""
        use_gpu = self.combo_pw_backend.currentData() == "gpu"
        pw_ranks, wan_ranks, slurm_ntasks = self._mpi_rank_settings()
        if not use_gpu:
            return False, "", pw_ranks, wan_ranks, slurm_ntasks
        dev = str(self.combo_gpu_device.currentData() or "0")
        gpu_ranks = dev.count(",") + 1
        return True, dev, gpu_ranks, gpu_ranks, gpu_ranks

    def _pipeline_env_header(self, use_gpu: bool, cuda_devices: str, cluster=None) -> str:
        py_bash, _ = pipeline_python_env(cluster)
        lines = ["export OMP_NUM_THREADS=1", py_bash.rstrip()]
        if use_gpu:
            gpu_env = cp.qe_gpu_env(cluster)
            if gpu_env:
                lines.append(f'source "{gpu_env}"  # GPU QE build from Compute Manager')
            lines.append(f"export CUDA_VISIBLE_DEVICES={cuda_devices}")
            lines.append("# QE GPU: pw.x must be CUDA build; one MPI rank per GPU (pw.x -nk <nGPU>)")
        return "\n".join(lines) + "\n\n"

    def _adapt_script_to_cluster(self, _index=None):
        """Rewrite MPI launcher in Pipeline Script for current Compute Target."""
        text = self.script_editor.toPlainText()
        if not text.strip():
            return
        adapted = cp.adapt_pipeline_mpi_launcher(text, self.get_selected_cluster())
        if adapted != text:
            self.script_editor.setPlainText(adapted)

    def populate_clusters(self):
        import json, os
        config_file = os.path.expanduser('~/.tensorspec_clusters.json')
        if os.path.exists(config_file):
            try:
                with open(config_file, 'r') as f:
                    clusters = json.load(f)
                for c in clusters:
                    self.combo_cluster.addItem(f"🚀 Remote: {c.get('name', c.get('host'))}", c)
            except Exception as e:
                print(f"Error reading cluster config: {e}")

    def get_selected_cluster(self):
        selected_data = self.combo_cluster.currentData()
        if not isinstance(selected_data, dict):
            return None
        # Re-read ~/.tensorspec_clusters.json so edits apply without restarting GUI.
        config_file = os.path.expanduser("~/.tensorspec_clusters.json")
        if os.path.exists(config_file):
            try:
                import json

                with open(config_file, encoding="utf-8") as f:
                    clusters = json.load(f)
                key_name = selected_data.get("name")
                key_host = selected_data.get("host")
                for cluster in clusters:
                    if key_name and cluster.get("name") == key_name:
                        return cluster
                    if key_host and cluster.get("host") == key_host:
                        return cluster
            except Exception as exc:
                print(f"WARN: could not reload cluster config: {exc}", flush=True)
        return selected_data


    def fetch_remote_outputs(self):
        cluster = self.get_selected_cluster()
        if not cluster or cluster == "local":
            QMessageBox.information(self, "Info", "Select a remote cluster to fetch from.")
            return

        out_dir = self.line_outdir.text()
        os.makedirs(out_dir, exist_ok=True)

        if cp.uses_sshproxy(cluster):
            reply = QMessageBox.question(
                self,
                "sshproxy Auth",
                "Fetch needs a valid sshproxy key.\n\n"
                "Refresh sshproxy Login first if you have not today.\n\n"
                "Continue fetch now?",
                QMessageBox.Yes | QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return

        if not ensure_host_key_trusted(self, cluster):
            return
        self.btn_fetch_wan.setEnabled(False)
        self._fetch_progress = QProgressDialog(
            "Fetching ARPES package from remote...", None, 0, 0, self
        )
        self._fetch_progress.setWindowTitle("Fetch ARPES Package")
        self._fetch_progress.setMinimumDuration(0)
        self._fetch_progress.setCancelButton(None)
        self._fetch_progress.show()

        self._fetch_thread = QEFetchThread(cluster, out_dir)
        self._fetch_thread.progress.connect(self._on_fetch_progress)
        self._fetch_thread.finished_signal.connect(self._on_fetch_finished)
        self._fetch_thread.start()

    def _on_fetch_progress(self, text):
        if getattr(self, "_fetch_progress", None):
            self._fetch_progress.setLabelText(text)
        QApplication.processEvents()

    def _on_fetch_finished(self, success, message):
        self.btn_fetch_wan.setEnabled(True)
        if getattr(self, "_fetch_progress", None):
            self._fetch_progress.close()
            self._fetch_progress = None
        if success:
            self._update_push_relaxed_button()
            QMessageBox.information(self, "Success", message)
        else:
            QMessageBox.critical(self, "Fetch Failed", message)

    def _relaxed_cif_path(self) -> str:
        out_dir = self.line_outdir.text().strip() or "./qe_workspace"
        return os.path.join(out_dir, RELAXED_CIF)

    def _update_push_relaxed_button(self, *_args) -> None:
        self.btn_push_relaxed.setEnabled(os.path.isfile(self._relaxed_cif_path()))

    def push_relaxed_to_workspace(self) -> None:
        cif_path = self._relaxed_cif_path()
        if not os.path.isfile(cif_path):
            QMessageBox.warning(
                self,
                "Missing relaxed structure",
                f"No {RELAXED_CIF} in the output directory.\n\n"
                "Run relax + sync on the cluster, then Fetch ARPES Package.",
            )
            self._update_push_relaxed_button()
            return
        try:
            struct = Structure.from_file(cif_path)
            out_dir = self.line_outdir.text().strip() or "./qe_workspace"
            basename = os.path.basename(os.path.normpath(out_dir)) or "qe_workspace"
            name = f"qe_relaxed_{basename}"
            global_workspace.push_crystal_structure(name, struct)
            a, b, c = struct.lattice.a, struct.lattice.b, struct.lattice.c
            QMessageBox.information(
                self,
                "Success",
                f"Pushed '{name}' to Global Workspace.\n"
                f"Cell a={a:.3f} Å, b={b:.3f} Å, c={c:.3f} Å.\n"
                "Load it from the Crystal or DFT suite browser.",
            )
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Push failed",
                f"Could not load or push {RELAXED_CIF}:\n{exc}",
            )
    def _write_relax_sidecar_files(
        self,
        out_dir: str,
        *,
        ecut: float,
        kmesh: tuple,
        nbnd: int,
        is_soc_enabled: bool,
        use_gpu: bool,
        vdw_dft_d3: bool,
        is_mlwf: bool,
        geometry: str,
        extras: QEExtras | None = None,
        magnetic: MagneticSpec | None = None,
        bands: dict | None = None,
    ) -> None:
        """Write structure_template.cif + tensorspec_relax_meta.json for remote pipeline."""
        os.makedirs(out_dir, exist_ok=True)
        template_cif = os.path.join(out_dir, "structure_template.cif")
        self.engine.crystal_structure.to(filename=template_cif, fmt="cif")

        calc_map = {
            "relax_ions": "relax",
            "vc_relax": "vc-relax",
            "scf_only": "scf",
        }
        meta = {
            "ecutwfc": ecut,
            "ecutrho": 4 * ecut,
            "kmesh": list(kmesh),
            "nbnd": nbnd,
            "use_soc": is_soc_enabled,
            "use_gpu": use_gpu,
            "vdw_dft_d3": vdw_dft_d3,
            "mlwf": is_mlwf,
            "calculation": calc_map.get(geometry, "scf"),
            "extras": extras.to_meta() if extras is not None else None,
            "magnetic": dataclasses.asdict(magnetic) if magnetic is not None else None,
            "bands": bands,
        }
        meta_path = os.path.join(out_dir, "tensorspec_relax_meta.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    def _sync_bands_ui(self, *_args) -> None:
        on = self.chk_bands_stage.isChecked()
        custom = self.combo_bands_kpath.currentData() == "custom"
        for w in (self.combo_bands_kpath, self.spin_bands_npts, self.chk_bands_lsigma):
            w.setEnabled(on)
        self.line_bands_kcoords.setEnabled(on and custom)
        self.line_bands_klabels.setEnabled(on and custom)

    def _bands_kpath(self) -> tuple[list, list]:
        """Fractional k-path nodes + labels for bands.in (QE crystal_b)."""
        if self.combo_bands_kpath.currentData() == "custom":
            pts, labels = self.engine.get_custom_kpath(
                self.line_bands_kcoords.text(), self.line_bands_klabels.text()
            )
        else:
            pts, labels = self.engine.get_auto_kpath()
        pts = [[float(v) for v in p] for p in np.asarray(pts, dtype=float)]
        labels = [str(l).replace("$\\Gamma$", "G").replace("$", "") for l in labels]
        return pts, labels

    def _pipeline_stages(self, relax_enabled: bool) -> PipelineStages:
        return PipelineStages(
            relax=relax_enabled,
            scf=True,
            bands=self.chk_bands_stage.isChecked(),
            wannier=self.chk_wannier_stage.isChecked(),
            workfunction=self.chk_wf_stage.isChecked(),
        )

    def _build_pipeline_script(
        self,
        *,
        kmesh: tuple,
        pw_mpi_cmd: str,
        pw_exec: str,
        wan_mpi_cmd: str,
        wan_exec: str,
        pw2wan_exec: str,
        pw_ranks: int,
        wan_ranks: int,
        env_header: str,
        use_gpu: bool,
        cuda_devices: str,
        relax_enabled: bool,
        windows: bool = False,
        stages: PipelineStages | None = None,
    ) -> str:
        """Run script text; the stage logic lives in core/compute/qe_pipeline.py."""
        _, py_ps = pipeline_python_env(None)
        cmds = PipelineCommands(
            pw_mpi_cmd=pw_mpi_cmd,
            pw_exec=pw_exec,
            wan_mpi_cmd=wan_mpi_cmd,
            wan_exec=wan_exec,
            pw2wan_exec=pw2wan_exec,
            bandsx_exec=self.line_bandsx_cmd.text().strip() or "bands.x",
            projwfc_exec=self.line_projwfc_cmd.text().strip() or "projwfc.x",
            pp_exec=self.line_pp_cmd.text().strip() or "pp.x",
            average_exec=self.line_average_cmd.text().strip() or "average.x",
            post_mpi_cmd=wan_mpi_cmd,
            pw_ranks=pw_ranks,
            wan_ranks=wan_ranks,
            prefix="tensorspec_run",
            extra_env={"ps": py_ps},
        )
        stages = stages or self._pipeline_stages(relax_enabled)
        return build_qe_pipeline_script(
            kmesh=kmesh,
            cmds=cmds,
            stages=stages,
            env_header=env_header,
            cuda_devices=cuda_devices,
            use_gpu=use_gpu,
            windows=windows,
        )

    # ------------------------------------------------------------------ ab-initio bands
    def plot_ab_initio_bands(self):
        out_dir = self.line_outdir.text().strip() or "./qe_workspace"
        if not os.path.isdir(out_dir):
            QMessageBox.warning(self, "Output directory", f"{out_dir} does not exist. Run or fetch first.")
            return
        self.btn_plot_bands.setEnabled(False)
        self._bands_progress = QProgressDialog("Reading band run (atomic_proj.xml may be large)…", None, 0, 0, self)
        self._bands_progress.setWindowTitle("Ab-initio bands")
        self._bands_progress.setMinimumDuration(0)
        self._bands_progress.setCancelButton(None)
        self._bands_progress.show()
        self._bands_thread = QEBandLoadThread(out_dir, "tensorspec_run")
        self._bands_thread.progress.connect(self._on_bands_progress)
        self._bands_thread.finished_signal.connect(self._on_bands_loaded)
        self._bands_thread.start()

    def _on_bands_progress(self, i, n):
        if getattr(self, "_bands_progress", None):
            self._bands_progress.setMaximum(max(n, 1))
            self._bands_progress.setValue(i)
        QApplication.processEvents()

    def _on_bands_loaded(self, ok, payload):
        self.btn_plot_bands.setEnabled(True)
        if getattr(self, "_bands_progress", None):
            self._bands_progress.close()
            self._bands_progress = None
        if not ok:
            QMessageBox.critical(self, "Ab-initio bands", f"Could not read the band run:\n{payload}")
            return
        run = payload
        fat = None
        mode = self.combo_fatband.currentData()
        if mode != "none":
            if run.get("weights") is None or not run.get("states"):
                QMessageBox.information(
                    self, "Fat bands",
                    "No projwfc output (projwfc.out + atomic_proj.xml) found; drawing plain bands.",
                )
            else:
                z = None
                if mode == "layer":
                    struct = self.engine.crystal_structure
                    if struct is None or len(struct) != max(s["atom"] for s in run["states"]):
                        QMessageBox.warning(self, "Fat bands", "Layer grouping needs the run's structure loaded in the engine.")
                        mode = "atom"
                    else:
                        z = [float(site.frac_coords[2]) for site in struct]
                fat = group_weights(run["weights"], run["states"], mode, z_frac=z)
        node_pos, node_labels = self._band_nodes(run)
        self.bands_run_loaded.emit(
            {
                "run": run,
                "fat": fat,
                "spin": self.chk_plot_spin.isChecked(),
                "node_pos": node_pos,
                "node_labels": node_labels,
                "alat": self._alat(),
                "title": f"QE bands ({os.path.basename(os.path.normpath(self.line_outdir.text().strip() or 'qe_workspace'))})",
            }
        )
        ef = run.get("fermi")
        QMessageBox.information(
            self,
            "Ab-initio bands",
            f"{run['E'].shape[1]} bands x {run['E'].shape[0]} k-points.\n"
            f"E_F = {ef if ef is None else f'{ef:.4f} eV'}\n\n"
            + magnetization_summary(run.get("magnetization") or {})
            + ("\n\nspin-z (lsigma) found." if run.get("sigma_z") is not None else ""),
        )

    def read_work_function(self):
        out_dir = self.line_outdir.text().strip() or "./qe_workspace"
        slab_range = None
        struct = self.engine.crystal_structure
        if struct is not None and len(struct):
            zs = [float(site.frac_coords[2]) % 1.0 for site in struct]
            slab_range = (min(zs), max(zs))
        try:
            wf = work_function(out_dir, slab_range=slab_range)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Work function", f"Could not read the work function:\n{exc}")
            return
        self._last_wf = wf
        self.lbl_wf_result.setText(f"WF = {wf.work_function_ev:.3f} eV (E_F {wf.fermi_ev:.3f}, vac {wf.vacuum_ev:.3f})")
        self.workfunction_loaded.emit(
            {"wf": wf, "title": f"V(z) — {os.path.basename(os.path.normpath(out_dir))}"}
        )
        QMessageBox.information(self, "Work function", wf.summary())

    def open_charge_transfer(self):
        wf_a = self._last_wf.work_function_ev if self._last_wf is not None else 4.24
        dlg = ChargeTransferDialog(wf_a=wf_a, wf_b=wf_a, parent=self)
        dlg.exec()

    def _alat(self):
        """|a1| in Å of the loaded structure (QE's alat for ibrav 0), or None."""
        struct = getattr(getattr(self, "engine", None), "crystal_structure", None)
        try:
            return float(np.linalg.norm(struct.lattice.matrix[0])) if struct is not None else None
        except Exception:
            return None

    def _band_nodes(self, run) -> tuple[list, list]:
        """High-symmetry tick positions from the bands.in nodes when it is available."""
        out_dir = self.line_outdir.text().strip() or "./qe_workspace"
        path = os.path.join(out_dir, "bands.in")
        k = run["k_dist"]
        if not os.path.isfile(path) or len(k) < 2:
            return [], []
        try:
            text = open(path).read().split("K_POINTS", 1)[1].splitlines()
            n = int(text[1].split()[0])
            rows = [r.split() for r in text[2:2 + n]]
            counts = [int(r[3]) for r in rows]
            labels = [r[r.index("!") + 1] if "!" in r else "" for r in rows]
        except Exception:
            return [], []
        idx = [0]
        for c in counts[:-1]:
            idx.append(min(idx[-1] + c, len(k) - 1))
        labels = [("Γ" if l in ("G", "Gamma", "\\Gamma") else l) for l in labels]
        return [float(k[i]) for i in idx], labels

    def generate_qe_files(self):
        if not self.engine.crystal_structure:
            QMessageBox.warning(self, "Warning", "Please load a structure from the workspace first.")
            return

        out_dir = self.line_outdir.text()
        kmesh = (self.spin_kx.value(), self.spin_ky.value(), self.spin_kz.value())
        ecut = float(self.spin_ecut.value())
        nbnd = self.spin_nbnd.value()
        geometry = self.combo_geometry.currentData()
        vdw_dft_d3 = self.chk_vdw.isChecked()
        relax_enabled = geometry in ("relax_ions", "vc_relax")

        if relax_enabled and not vdw_dft_d3:
            QMessageBox.warning(
                self,
                "vdW recommended",
                "Layered or vdW-bound systems usually need DFT-D3 for realistic "
                "interlayer spacing. Consider enabling vdW DFT-D3 before relaxing.",
            )

        qe_gen = QEInputGenerator(self.engine.crystal_structure)

        try:
            magnetic = self._build_magnetic_spec()
            extras = self._build_extras(magnetic)
            if extras.hubbard and not magnetic.use_soc:
                try:
                    check_hubbard_pseudos(
                        extras.hubbard, qe_gen.pseudo_files(magnetic), lspinorb=False
                    )
                except ValueError as exc:
                    reply = QMessageBox.question(
                        self,
                        "DFT+U needs SOC with FR pseudopotentials",
                        f"{exc}\n\nSwitch the magnetic mode to 'Noncollinear + SOC' now?",
                        QMessageBox.Yes | QMessageBox.No,
                    )
                    if reply != QMessageBox.Yes:
                        return
                    idx = self.combo_magnetic.findData("soc")
                    self.combo_magnetic.setCurrentIndex(idx)
                    magnetic = self._build_magnetic_spec()
                    extras = self._build_extras(magnetic)
            if extras.assume_isolated_2d:
                warn = check_2d_cell(self.engine.crystal_structure)
                if warn:
                    QMessageBox.warning(self, "2D cutoff geometry", warn)
            is_soc_enabled = magnetic.use_soc
            use_gpu, cuda_devices, pw_ranks, wan_ranks, _slurm_ntasks = self._pw_backend_flags()
            if use_gpu and magnetic.mode in ("noncolin", "soc"):
                QMessageBox.warning(
                    self,
                    "GPU + noncollinear",
                    "QE GPU + noncollinear (±SOC) can be slow or unsupported on some builds. "
                    "Verify on your cluster before long runs.",
                )

            is_mlwf = self.combo_wannier_mode.currentIndex() == 1
            bands_meta = None
            if self.chk_bands_stage.isChecked():
                kpts, klabels = self._bands_kpath()
                bands_meta = {
                    "kpath_pts": kpts,
                    "labels": klabels,
                    "points_per_segment": int(self.spin_bands_npts.value()),
                    "nbnd": nbnd,
                    "lsigma": self.chk_bands_lsigma.isChecked(),
                }

            self._write_relax_sidecar_files(
                out_dir,
                ecut=ecut,
                kmesh=kmesh,
                nbnd=nbnd,
                is_soc_enabled=is_soc_enabled,
                use_gpu=use_gpu,
                vdw_dft_d3=vdw_dft_d3,
                is_mlwf=is_mlwf,
                geometry=geometry,
                extras=extras,
                magnetic=magnetic,
                bands=bands_meta,
            )

            qe_gen.write_scf_input(
                out_dir,
                ecutwfc=ecut,
                kmesh=kmesh,
                use_soc=is_soc_enabled,
                use_gpu=use_gpu,
                vdw_dft_d3=vdw_dft_d3,
                magnetic=magnetic,
                extras=extras,
            )
            qe_gen.write_nscf_input(
                out_dir,
                ecutwfc=ecut,
                kmesh=kmesh,
                nbnd=nbnd,
                use_soc=is_soc_enabled,
                use_gpu=use_gpu,
                vdw_dft_d3=vdw_dft_d3,
                magnetic=magnetic,
                extras=extras,
            )

            if relax_enabled:
                relax_calc = "relax" if geometry == "relax_ions" else "vc-relax"
                selective_mode = self.combo_selective.currentData()
                if_pos = build_if_pos_mask(
                    self.engine.crystal_structure,
                    selective_mode,
                    ref_layer=int(self.spin_selective_layer.value()),
                    species=self.combo_selective_species.currentText() or None,
                )
                qe_gen.write_relax_input(
                    out_dir,
                    ecutwfc=ecut,
                    kmesh=kmesh,
                    use_soc=is_soc_enabled,
                    use_gpu=use_gpu,
                    vdw_dft_d3=vdw_dft_d3,
                    calculation=relax_calc,
                    if_pos=if_pos,
                    magnetic=magnetic,
                    extras=extras,
                )

            qe_gen.write_wannier90_input(
                out_dir,
                kmesh=kmesh,
                num_wann=nbnd,
                use_soc=is_soc_enabled,
                mlwf_mode=is_mlwf,
                magnetic=magnetic,
            )
            qe_gen.write_pw2wan_input(out_dir)

            if bands_meta:
                qe_gen.write_bands_input(
                    out_dir,
                    bands_meta["kpath_pts"],
                    bands_meta["labels"],
                    ecutwfc=ecut,
                    nbnd=nbnd,
                    points_per_segment=bands_meta["points_per_segment"],
                    use_soc=is_soc_enabled,
                    vdw_dft_d3=vdw_dft_d3,
                    magnetic=magnetic,
                    extras=extras,
                )
                qe_gen.write_bandsx_input(out_dir, lsigma=self.chk_bands_lsigma.isChecked())
                qe_gen.write_projwfc_input(out_dir)
            if self.chk_wf_stage.isChecked():
                qe_gen.write_pp_potential_input(out_dir)
                qe_gen.write_average_input(out_dir)

            pw_exec = self.line_pw_cmd.text().strip()
            wan_exec = self.line_wan_cmd.text().strip()
            pw2wan_exec = self.line_pw2wan_cmd.text().strip()

            cluster = self.get_selected_cluster()
            # PowerShell + mpiexec only for a local Windows run. A remote
            # Linux/SLURM target still gets bash even if this GUI is on Windows.
            windows_local = os.name == "nt" and (not cluster or cluster == "local")
            pw_mpi_cmd = cp.mpi_launch_prefix(
                cluster,
                pw_ranks,
                use_mpi=self.chk_mpi.isChecked(),
            )
            wan_mpi_cmd = cp.mpi_launch_prefix(
                cluster,
                wan_ranks,
                use_mpi=self.chk_mpi.isChecked(),
            )
            env_header = self._pipeline_env_header(use_gpu, cuda_devices, cluster)

            script_text = self._build_pipeline_script(
                kmesh=kmesh,
                pw_mpi_cmd=pw_mpi_cmd,
                pw_exec=pw_exec,
                wan_mpi_cmd=wan_mpi_cmd,
                wan_exec=wan_exec,
                pw2wan_exec=pw2wan_exec,
                pw_ranks=pw_ranks,
                wan_ranks=wan_ranks,
                env_header=env_header,
                use_gpu=use_gpu,
                cuda_devices=cuda_devices,
                relax_enabled=relax_enabled,
                windows=windows_local,
            )

            self.script_editor.setPlainText(script_text)

            QMessageBox.information(self, "Success", f"Inputs generated in {out_dir}.")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to generate files:\n{str(e)}")

    def run_qe_script(self):
        out_dir = self.line_outdir.text()
        cluster = self.get_selected_cluster()
        # Always adapt launcher to current target (SLURM→srun, Windows→mpiexec, else mpirun).
        script_content = cp.adapt_pipeline_mpi_launcher(
            self.script_editor.toPlainText(), cluster
        ).strip()
        if script_content != self.script_editor.toPlainText().strip():
            self.script_editor.setPlainText(script_content)

        if not script_content:
            QMessageBox.warning(self, "Warning", "Script is empty. Please click 'Generate Input Files' first.")
            return

        os.makedirs(out_dir, exist_ok=True)

        if cluster and cluster != "local" and not ensure_host_key_trusted(self, cluster):
            return

        self.btn_run_qe.setEnabled(False)
        self.log_display.clear()
        self.log_display.show()
        self.toggle_view_btn.show()
        self.toggle_view_btn.setChecked(False)
        self.toggle_view_btn.setText("⏸ Pause Viewer (Keep Running)")
        self.is_viewing = True
        
        _pw_ranks, _wan_ranks, slurm_ntasks = self._mpi_rank_settings()
        if cp.is_slurm(cluster):
            launcher = "srun"
        elif os.name == "nt":
            launcher = "mpiexec"
        else:
            launcher = "mpirun"
        self.log_display.appendPlainText(
            f"MPI launcher for this run: {launcher} (target={'SLURM' if cp.is_slurm(cluster) else 'Daemon/local'})"
        )
        self.qe_thread = QERunnerThread(
            script_content, out_dir, cluster, mpi_ranks=slurm_ntasks
        )
        self.qe_thread.log_signal.connect(self.update_log)
        self.qe_thread.finished_signal.connect(self.calculation_finished)
        self.qe_thread.start()

    def update_log(self, text):
        if self.is_viewing:
            self.log_display.appendPlainText(text)
            scrollbar = self.log_display.verticalScrollBar()
            scrollbar.setValue(scrollbar.maximum())

    def toggle_viewer(self):
        if self.toggle_view_btn.isChecked():
            self.is_viewing = False
            self.toggle_view_btn.setText("▶ Resume Viewer")
            self.log_display.appendPlainText("\n--- VIEWER PAUSED ---\n")
        else:
            self.is_viewing = True
            self.toggle_view_btn.setText("⏸ Pause Viewer (Keep Running)")

    def calculation_finished(self, success, message):
        self.btn_run_qe.setEnabled(True)
        if success:
            self._update_push_relaxed_button()
            self.log_display.appendPlainText(f"\n--- SUCCESS: {message} ---")
        else:
            self.log_display.appendPlainText(f"\n--- ERROR: {message} ---")
