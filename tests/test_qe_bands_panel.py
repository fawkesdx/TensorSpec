"""Headless: QE panel band stages + DFT suite canvas drawing of a parsed band run."""
import numpy as np
from matplotlib.figure import Figure
from pymatgen.core import Lattice, Structure

from tensorspec.gui.components.qe_generator_panel import QEGeneratorPanel
from tensorspec.plotting.backends.qe_bands_matplotlib import draw_qe_bands


class _Engine:
    def __init__(self, struct):
        self.crystal_structure = struct

    def get_auto_kpath(self):
        return np.array([[0, 0, 0], [0.5, 0, 0]]), ["$\\Gamma$", "X"]

    def get_custom_kpath(self, coords, labels):
        pts = [[float(x) for x in p.split(",")] for p in coords.split(";")]
        return np.array(pts), [l.strip() for l in labels.split(";")]


def _slab():
    return Structure(Lattice.orthorhombic(3.5, 6.3, 20.0), ["W", "Te"], [[0, 0, 0.5], [0.5, 0.3, 0.59]])


def test_panel_bands_kpath_and_stages(qapp):
    panel = QEGeneratorPanel(_Engine(_slab()))
    panel.chk_bands_stage.setChecked(True)
    pts, labels = panel._bands_kpath()
    assert labels == ["G", "X"] and pts[1] == [0.5, 0.0, 0.0]
    panel.combo_bands_kpath.setCurrentIndex(1)
    pts, labels = panel._bands_kpath()
    assert labels == ["Y", "G", "X"] and len(pts) == 3
    panel.chk_wannier_stage.setChecked(False)
    st = panel._pipeline_stages(relax_enabled=True)
    assert st.bands and st.relax and not st.wannier
    text = panel._build_pipeline_script(
        kmesh=(4, 2, 1), pw_mpi_cmd="mpirun -np 2 ", pw_exec="pw.x", wan_mpi_cmd="mpirun -np 2 ",
        wan_exec="wannier90.x", pw2wan_exec="pw2wannier90.x", pw_ranks=2, wan_ranks=2,
        env_header="export OMP_NUM_THREADS=1\n", use_gpu=False, cuda_devices="", relax_enabled=True,
    )
    assert "run_stage bands.out" in text and "-in nscf.in" not in text and "use_gpu" not in text


def test_draw_qe_bands_fat_and_nodes():
    fig = Figure()
    ax = fig.add_subplot(111)
    k = np.linspace(0, 1, 5)
    e = np.column_stack([-1 + k, 1 - k])
    run = {"k_dist": k, "E": e, "fermi": 0.2, "sigma_z": None}
    fat = {"W": np.ones_like(e) * 0.5, "Te": np.ones_like(e) * 0.1}
    handles = draw_qe_bands(ax, run, fat=fat, node_pos=[0.0, 1.0], node_labels=["Γ", "X"], emin=-2, emax=2)
    assert len(handles) == 3
    assert [t.get_text() for t in ax.get_xticklabels()] == ["Γ", "X"]
    assert ax.get_ylim() == (-2.0, 2.0)
