"""Part 2: QE band-structure chain — parsers, restartable pipeline, fat-band grouping."""
import gzip
import os

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from tensorspec.core.compute.qe_pipeline import PipelineCommands, PipelineStages, build_qe_pipeline_script
from tensorspec.core.dft.qe_bands_io import (
    group_weights,
    job_done,
    kpath_distance,
    layer_of_sites,
    load_qe_band_run,
    magnetization_summary,
    parse_bands_dat,
    parse_bands_gnu,
    parse_magnetization,
    parse_projwfc_states,
    parse_scf_fermi,
    proj_to_weights,
    stream_atomic_proj,
)
from tensorspec.core.dft.qe_generator import QEInputGenerator

GNU = """0.0 -1.0
0.1 -0.9
0.2 -0.8

0.0 1.0
0.1 1.1
0.2 1.2
"""

DAT = """ &plot nbnd=   2, nks=     3 /
            0.000000  0.000000  0.000000
   -1.000   1.000
            0.100000  0.000000  0.000000
   -0.900   1.100
            0.200000  0.000000  0.000000
   -0.800   1.200
"""

SCF_OUT = """
     the Fermi energy is    -4.4148 ev
     total magnetization       =     2.00 Bohr mag/cell
     absolute magnetization    =     2.10 Bohr mag/cell
     Magnetic moment per site  (integrated on atomic sphere of radius R)
     atom:    1    charge:   10.1   magn:    1.95
     atom:    2    charge:    6.0   magn:    0.05

     JOB DONE.
"""

PROJWFC_OUT = """
     state #   1: atom   1 (Te ), wfc  1 (l=2 j=2.5 m_j=-2.5)
     state #   2: atom   1 (Te ), wfc  2 (l=1 j=1.5 m_j= 0.5)
     state #   3: atom   2 (W  ), wfc  1 (l=2 j=2.5 m_j= 1.5)
"""

RY = 13.605693123


def _proj_xml(nk=2, nb=2, nw=3):
    out = [
        "<PROJECTIONS>",
        f'  <HEADER NUMBER_OF_BANDS="{nb}" NUMBER_OF_K-POINTS="{nk}" NUMBER_OF_SPIN_COMPONENTS="1" '
        f'NUMBER_OF_ATOMIC_WFC="{nw}" NUMBER_OF_ELECTRONS="4.0" FERMI_ENERGY="-0.5"/>',
        "  <EIGENSTATES>",
    ]
    for ik in range(nk):
        out += ["    <K-POINT Weight=\"0.5\">", f"  {0.1 * ik} 0.0 0.0", "    </K-POINT>", "    <E>",
                "  " + " ".join(f"{-0.6 + 0.01 * b:.4f}" for b in range(nb)), "    </E>", "    <PROJS>"]
        for iw in range(nw):
            out.append(f'      <ATOMIC_WFC index="{iw + 1}" spin="1">')
            for b in range(nb):
                re_, im_ = (1.0, 0.0) if (iw == b) else (0.0, 0.0)
                out.append(f"  {re_} {im_}")
            out.append("      </ATOMIC_WFC>")
        out.append("    </PROJS>")
    out += ["  </EIGENSTATES>", "</PROJECTIONS>"]
    return "\n".join(out) + "\n"


def test_parse_bands_gnu_and_dat(tmp_path):
    (tmp_path / "b.gnu").write_text(GNU)
    k, e = parse_bands_gnu(str(tmp_path / "b.gnu"))
    assert k.tolist() == [0.0, 0.1, 0.2]
    assert e.shape == (3, 2) and e[0].tolist() == [-1.0, 1.0]
    (tmp_path / "b.dat").write_text(DAT)
    kpts, e2 = parse_bands_dat(str(tmp_path / "b.dat"))
    assert kpts.shape == (3, 3) and np.allclose(e2, e)
    assert np.allclose(kpath_distance(kpts), [0, 0.1, 0.2])


def test_scf_fermi_magnetization_and_job_done(tmp_path):
    assert parse_scf_fermi(SCF_OUT) == -4.4148
    mag = parse_magnetization(SCF_OUT)
    assert mag["total"] == 2.0 and mag["absolute"] == 2.1
    assert mag["sites"][0] == {"atom": 1, "charge": 10.1, "magn": 1.95}
    assert "atom 2" in magnetization_summary(mag)
    assert parse_magnetization("nothing")["total"] is None
    (tmp_path / "scf.out").write_text(SCF_OUT)
    assert job_done(str(tmp_path / "scf.out"))
    assert not job_done(str(tmp_path / "missing.out"))


def test_projwfc_states_and_stream_xml(tmp_path):
    states = parse_projwfc_states(PROJWFC_OUT)
    assert len(states) == 3 and states[1]["m_j"] == 0.5 and states[2]["species"] == "W"
    xml = tmp_path / "atomic_proj.xml.gz"
    with gzip.open(xml, "wt") as f:
        f.write(_proj_xml())
    data = stream_atomic_proj(str(xml))
    assert data["k"].shape == (2, 3) and data["E"].shape == (2, 2) and data["proj"].shape == (2, 3, 2)
    assert abs(data["fermi"] - (-0.5 * RY)) < 1e-9
    assert abs(data["E"][0, 0] - (-0.6 * RY)) < 1e-9
    w = proj_to_weights(data["proj"])
    fat = group_weights(w, states, "element")
    assert set(fat) == {"Te", "W"} and fat["Te"][0, 0] == 1.0 and fat["W"][0, 0] == 0.0
    fat_l = group_weights(w, states, "l")
    assert set(fat_l) == {"Te d", "Te p", "W d"}
    sub = stream_atomic_proj(str(xml), k_indices=[1])
    assert sub["k"].shape == (1, 3) and sub["nk"] == 2


def test_layer_grouping():
    assert layer_of_sites([0.4, 0.45, 0.55, 0.6]) == [1, 1, 2, 2]
    assert layer_of_sites([0.4, 0.45, 0.55], groups=[[1], [2, 3]]) == [1, 2, 2]


def test_load_qe_band_run(tmp_path):
    (tmp_path / "tensorspec_run_bands.dat.gnu").write_text(GNU)
    (tmp_path / "scf.out").write_text(SCF_OUT)
    (tmp_path / "projwfc.out").write_text(PROJWFC_OUT)
    with gzip.open(tmp_path / "atomic_proj.xml.gz", "wt") as f:
        f.write(_proj_xml(nk=3, nb=2, nw=3))
    run = load_qe_band_run(str(tmp_path))
    assert run["fermi"] == -4.4148
    assert run["weights"].shape == (3, 3, 2)
    assert run["sources"]["weights"].endswith("atomic_proj.xml.gz")
    assert run["magnetization"]["total"] == 2.0


def test_pipeline_script_restartable_stages():
    cmds = PipelineCommands(pw_mpi_cmd="mpirun -np 4 ", pw_ranks=4, wan_ranks=2)
    st = PipelineStages(relax=True, bands=True, wannier=False, workfunction=True)
    text = build_qe_pipeline_script(kmesh=(4, 4, 1), cmds=cmds, stages=st, env_header="export OMP_NUM_THREADS=1\n")
    assert "done_ok()" in text and "run_stage relax.out mpirun -np 4 pw.x -in relax.in" in text
    assert "sync_after_relax" in text
    assert "run_stage bands.out" in text and "run_stage bandsx.out bands.x -in bandsx.in" in text
    assert "projwfc.x -in projwfc.in" in text and "atomic_proj.xml.gz" in text
    assert "pp.x -in pp.in" in text and "average.x < avg.in" in text
    assert "-in nscf.in" not in text and "wannier90.x" not in text
    # Wannier only, not restartable: plain tee lines
    st2 = PipelineStages(relax=False, bands=False, wannier=True, restartable=False)
    text2 = build_qe_pipeline_script(kmesh=(4, 4, 1), cmds=cmds, stages=st2, env_header="")
    assert "run_stage" not in text2 and "pw.x -in nscf.in | tee nscf.out" in text2 and "wannier90.x -pp wannier90" in text2
    ps = build_qe_pipeline_script(kmesh=(4, 4, 1), cmds=cmds, stages=st, env_header="", windows=True)
    assert "Done-Ok" in ps and "Tee-Object -FilePath bands.out" in ps


def test_bands_input_crystal_b(tmp_path, monkeypatch):
    s = Structure(Lattice.orthorhombic(3.5, 6.3, 20.0), ["W", "Te"], [[0, 0, 0.5], [0.5, 0.3, 0.59]])
    gen = QEInputGenerator(s)
    monkeypatch.setattr(gen, "_generate_atomic_species", lambda out_dir, use_soc=False, magnetic=None: " W 183.84 W.upf\n Te 127.6 Te.upf")
    path = gen.write_bands_input(str(tmp_path), [[0, 0.5, 0], [0, 0, 0], [0.5, 0, 0]], ["Y", "$\\Gamma$", "X"], nbnd=40, points_per_segment=80)
    text = open(path).read()
    assert "calculation = 'bands'" in text and "nbnd = 40" in text
    assert "K_POINTS {crystal_b}\n3\n" in text
    assert "0.00000000 0.50000000 0.00000000 80   ! Y" in text
    assert "0.50000000 0.00000000 0.00000000 1   ! X" in text
    bx = open(gen.write_bandsx_input(str(tmp_path), lsigma=True)).read()
    assert "filband = 'tensorspec_run_bands.dat'" in bx and "lsym = .false." in bx and "lsigma(3) = .true." in bx
    pj = open(gen.write_projwfc_input(str(tmp_path))).read()
    assert "filproj = 'tensorspec_run_proj'" in pj
