"""Part 3: work function from avg.dat / scf.out and the two-sheet charge-transfer solver."""
import numpy as np
import pytest
from matplotlib.figure import Figure

from tensorspec.core.dft.qe_workfunction import (
    BOHR_TO_ANG,
    RY_TO_EV,
    SheetModel,
    parse_average_dat,
    read_assume_isolated,
    solve_charge_transfer,
    vacuum_level,
    work_function,
)
from tensorspec.plotting.backends.qe_bands_matplotlib import draw_planar_potential

L = 37.79  # bohr (20 A)


def _avg_2d():
    """2D-cutoff profile: 0 in the gaps, slab well at c/2, unphysical rise at the cell edges."""
    z = np.linspace(0, L, 600, endpoint=False)
    v = -0.8 * np.exp(-((z - 0.5 * L) / (0.08 * L)) ** 2)  # slab at c/2 (Ry)
    v += 1.3 * np.exp(-(np.minimum(z, L - z) / (0.04 * L)) ** 2)  # rise at the boundaries
    return z, v


def _avg_periodic():
    z = np.linspace(0, L, 600, endpoint=False)
    v = 0.3 - 0.8 * np.exp(-((z - 0.5 * L) / (0.08 * L)) ** 2)  # plateau at 0.3 Ry
    return z, v


def _write_run(tmp_path, z, v, fermi=-4.2386, two_d=True):
    np.savetxt(tmp_path / "avg.dat", np.column_stack([z, v, v]))
    (tmp_path / "scf.out").write_text(f"     the Fermi energy is   {fermi:.4f} ev\n")
    (tmp_path / "scf.in").write_text("&SYSTEM\n  assume_isolated = '2D'\n/\n" if two_d else "&SYSTEM\n/\n")


def test_parse_and_vacuum_2d(tmp_path):
    z, v = _avg_2d()
    _write_run(tmp_path, z, v)
    zz, vv, vm = parse_average_dat(str(tmp_path / "avg.dat"))
    assert zz.shape == (600,) and np.allclose(vv, v)
    vac, flat, mask = vacuum_level(z, v, assume_2d=True)
    assert abs(vac) < 1e-3 and flat < 1e-3
    assert mask.sum() > 20
    assert read_assume_isolated(str(tmp_path / "scf.in")) is True


def test_work_function_matches_reference_graphene(tmp_path):
    """Graphene with 2D cutoff: vacuum 0, E_F = -4.2386 eV -> WF 4.24 eV (reference run)."""
    z, v = _avg_2d()
    _write_run(tmp_path, z, v, fermi=-4.2386)
    wf = work_function(str(tmp_path))
    assert wf.assume_2d and abs(wf.work_function_ev - 4.2386) < 2e-3
    assert abs(wf.z_ang[-1] - z[-1] * BOHR_TO_ANG) < 1e-9
    assert "Work function = 4.2" in wf.summary()
    # slab_range given explicitly (slab around c/2) gives the same windows
    wf2 = work_function(str(tmp_path), slab_range=(0.45, 0.55))
    assert abs(wf2.vacuum_ev - wf.vacuum_ev) < 3e-3  # synthetic slab tail


def test_work_function_periodic_plateau(tmp_path):
    z, v = _avg_periodic()
    _write_run(tmp_path, z, v, fermi=-4.4137, two_d=False)
    wf = work_function(str(tmp_path))
    assert not wf.assume_2d
    assert abs(wf.vacuum_ev - 0.3 * RY_TO_EV) < 1e-3
    assert abs(wf.work_function_ev - (0.3 * RY_TO_EV + 4.4137)) < 1e-3


def test_work_function_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        work_function(str(tmp_path))


def test_charge_transfer_graphene_wte2():
    """WTe2 (4.41 eV) on graphene (4.24 eV): n ~ 1e12 e/cm², field 0.1-0.2 V/nm, WTe2 shift a few meV."""
    graphene = SheetModel(v_fermi_m_s=1.0e6, label="graphene")
    wte2 = SheetModel(dos_per_ev_cm2=4e14, label="WTe2")
    res = solve_charge_transfer(4.24, 4.41, graphene, wte2, d_nm=0.35, eps_r=1.0)
    assert res.donor == "graphene" and res.acceptor == "WTe2"
    assert 5e11 < res.n_cm2 < 2e12
    assert 0.1 < res.field_v_per_nm < 0.25
    assert 0.001 < res.shift_acceptor_ev < 0.006
    assert abs(res.residual_ev) < 1e-6
    assert "from graphene to WTe2" in res.summary()
    # swapped order flips the direction, same magnitude
    res2 = solve_charge_transfer(4.41, 4.24, wte2, graphene, d_nm=0.35)
    assert res2.donor == "graphene" and abs(res2.n_cm2 - res.n_cm2) / res.n_cm2 < 1e-6


def test_charge_transfer_hand_check():
    """Pure capacitor: dWF = e n d / eps0 -> n = eps0 dWF / (e d)."""
    a = SheetModel(label="A")
    b = SheetModel(label="B")
    res = solve_charge_transfer(4.0, 4.1, a, b, d_nm=1.0)
    n_expected = 8.8541878128e-12 * 0.1 / (1.602176634e-19 * 1e-9) * 1e-4  # per cm²
    assert abs(res.n_cm2 - n_expected) / n_expected < 1e-6
    assert abs(res.field_v_per_nm - 0.1) < 1e-6


def test_draw_planar_potential(tmp_path):
    z, v = _avg_2d()
    _write_run(tmp_path, z, v)
    wf = work_function(str(tmp_path))
    ax = Figure().add_subplot(111)
    draw_planar_potential(ax, wf, title="V(z)")
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert any(l.startswith("E_F") for l in labels) and any(l.startswith("vacuum") for l in labels)
    assert ax.get_title() == "V(z)"


def test_panel_wf_stage_and_dialog(qapp, tmp_path):
    from pymatgen.core import Lattice, Structure

    from tensorspec.gui.components.charge_transfer_dialog import ChargeTransferDialog
    from tensorspec.gui.components.qe_generator_panel import QEGeneratorPanel

    class _Engine:
        crystal_structure = Structure(Lattice.orthorhombic(3.5, 6.3, 20.0), ["W", "Te"], [[0, 0, 0.5], [0.5, 0.3, 0.59]])

    panel = QEGeneratorPanel(_Engine())
    panel.chk_wf_stage.setChecked(True)
    st = panel._pipeline_stages(relax_enabled=False)
    assert st.workfunction
    text = panel._build_pipeline_script(
        kmesh=(4, 2, 1), pw_mpi_cmd="", pw_exec="pw.x", wan_mpi_cmd="", wan_exec="wannier90.x",
        pw2wan_exec="pw2wannier90.x", pw_ranks=1, wan_ranks=1, env_header="", use_gpu=False,
        cuda_devices="", relax_enabled=False,
    )
    assert "pp.x -in pp.in" in text and "average.x < avg.in" in text
    z, v = _avg_2d()
    _write_run(tmp_path, z, v, fermi=-4.4137)
    panel.line_outdir.setText(str(tmp_path))
    got = []
    panel.workfunction_loaded.connect(lambda p: got.append(p))
    from PySide6.QtWidgets import QMessageBox
    import unittest.mock as um

    with um.patch.object(QMessageBox, "information", return_value=None):
        panel.read_work_function()
    assert got and abs(got[0]["wf"].work_function_ev - 4.4137) < 2e-3
    assert "WF = 4.41" in panel.lbl_wf_result.text()
    dlg = ChargeTransferDialog(wf_a=4.24, wf_b=4.41)
    dlg.solve()
    assert dlg.result_obj is not None and 5e11 < dlg.result_obj.n_cm2 < 2e12
    assert "from sheet A to sheet B" in dlg.lbl_result.text()
