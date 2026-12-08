"""GPU Quantum ESPRESSO build: probe parsing, plan, status, and the generated bash script run
end to end against stub tools (already-installed SDK / configured source / built pw.x), so the
restart skips and the GPU-vs-CPU energy validation are exercised without a GPU."""
import os
import stat
import subprocess

import pytest

from tensorspec.core.compute import qe_gpu_build as g

PROBE = "#GPUS\nTesla V100-SXM2-32GB, 7.0, 580.196.07\nNVIDIA A100-SXM4-80GB, 8.0, 580.196.07\n#FREE_GB\n132\n"


def test_probe_plan_and_status_parsing():
    p = g.parse_probe(PROBE)
    assert [x["cc"] for x in p["gpus"]] == [70, 80] and p["free_gb"] == 132 and not p["error"]
    plan = g.build_plan(p)
    assert plan["cc"] == 70 and plan["n_gpus"] == 2 and plan["cuda"] == "12.9" and plan["problems"] == []
    assert g.build_plan(g.parse_probe("#GPUS\n#FREE_GB\n12\n"))["problems"][0].startswith("no NVIDIA GPU")
    assert any("GB free" in x for x in g.build_plan(g.parse_probe("#GPUS\nX, 9.0, 1\n#FREE_GB\n12\n"))["problems"])
    bad = g.parse_probe("#GPUS\nNVIDIA-SMI has failed because it couldn't communicate with the driver\n#FREE_GB\n100\n")
    assert bad["gpus"] == [] and "NVIDIA-SMI has failed" in bad["error"]
    s = g.parse_status("STATUS: 4/5 compile pw + pp\n[..] == 4/5")
    assert s["step"] == 4 and not s["done"] and not s["failed"]
    assert g.parse_status("STATUS: DONE\n")["validated"]
    assert g.parse_status("STATUS: DONE (untested)\n")["done"] and not g.parse_status("STATUS: DONE (untested)\n")["validated"]
    assert g.parse_status("STATUS: FAILED: make\n")["failed"]
    assert g.env_file("/scratch/a/opt/") == "/scratch/a/opt/qe-7.5-gpu/qe-gpu.env"
    assert "nvidia-smi --query-gpu=name,compute_cap,driver_version" in g.probe_command("/x")


def _stub(path, body):
    with open(path, "w") as f:
        f.write("#!/bin/bash\n" + body + "\n")
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)


def _prepared_root(tmp_path, gpu_energy):
    root = tmp_path / "opt"
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    _stub(stubs / "nvidia-smi", "echo 'name, compute_cap, driver_version'; echo 'Tesla V100, 7.0, 580'")
    _stub(stubs / "curl", "exit 0")
    _stub(stubs / "df", "echo 'Filesystem 1G-blocks Used Available'; echo '/dev/x 900G 100G 800G'")
    _stub(stubs / "mpirun", 'shift 2; exec "$@"')
    sdk_bin = root / "nvidia/hpc_sdk/Linux_x86_64/25.7/compilers/bin"
    sdk_bin.mkdir(parents=True)
    for tool in ("nvfortran", "nvc", "mpif90"):
        _stub(sdk_bin / tool, "exit 0")
        _stub(stubs / tool, "exit 0")
    src = root / "src/q-e-qe-7.5"
    src.mkdir(parents=True)
    (src / "configure").write_text("")
    (src / "make.inc").write_text("CUDA_F90FLAGS = -cuda -gpu=cc70\n")
    qe_bin = root / "qe-7.5-gpu/bin"
    qe_bin.mkdir(parents=True)
    _stub(qe_bin / "pw.x", f"echo '!    total energy              =   {gpu_energy} Ry'; echo 'JOB DONE.'")
    test = tmp_path / "run"
    (test / "pseudo").mkdir(parents=True)
    (test / "scf.in").write_text("&CONTROL\n/\n")
    (test / "scf.out").write_text("!    total energy              =   -1142.47326635 Ry\nJOB DONE.\n")
    return root, stubs, test


@pytest.mark.skipif(os.name == "nt", reason="bash script")
@pytest.mark.parametrize("gpu_energy,expect", [("-1142.47326640", "DONE"), ("-1142.47100000", "FAILED")])
def test_build_script_runs_and_validates_energy(tmp_path, gpu_energy, expect):
    root, stubs, test = _prepared_root(tmp_path, gpu_energy)
    script = tmp_path / "build.sh"
    script.write_text(g.build_script(root=str(root), cc=70, test_dir=str(test)))
    env = dict(os.environ, PATH=f"{stubs}:{os.environ['PATH']}")
    out = subprocess.run(["bash", str(script)], capture_output=True, text=True, env=env, timeout=60)
    status = (root / g.STATUS_FILE).read_text().strip()
    assert status.startswith(expect), out.stdout + out.stderr
    assert (root / "qe-7.5-gpu/qe-gpu.env").read_text().count("qe-7.5-gpu/bin") == 1
    assert "-nk" in (root / "qe-7.5-gpu/qe-gpu.env").read_text()
    assert ("differs from CPU" in status) == (expect == "FAILED")


@pytest.mark.skipif(os.name == "nt", reason="bash script")
def test_launch_command_writes_script_verbatim(tmp_path):
    script = g.build_script(root=str(tmp_path / "opt"), cc=80)
    cmd = g.launch_command(str(tmp_path / "opt"), script).replace("nohup bash", "true")
    out = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=30)
    assert "STARTED" in out.stdout
    assert (tmp_path / "opt" / g.SCRIPT_FILE).read_text() == script


def test_pipeline_runs_one_rank_and_pool_per_gpu_and_profile_helpers():
    from tensorspec.core.compute import cluster_paths as cp
    from tensorspec.core.compute.qe_pipeline import PipelineCommands, PipelineStages, build_qe_pipeline_script

    cmds = PipelineCommands(pw_mpi_cmd="mpirun -np 2 ", pw_ranks=2)
    kw = dict(kmesh=(4, 4, 1), stages=PipelineStages(wannier=False), env_header="")
    gpu = build_qe_pipeline_script(cmds=cmds, use_gpu=True, cuda_devices="0,1", **kw)
    assert "mpirun -np 2 pw.x -nk 2 -in scf.in" in gpu
    assert "-nk" not in build_qe_pipeline_script(cmds=cmds, use_gpu=False, **kw)
    assert "-nk" not in build_qe_pipeline_script(cmds=PipelineCommands(pw_ranks=1), use_gpu=True, **kw)
    assert cmds.pw_exec == "pw.x"                      # the caller's commands are not modified
    c = {"name": "x", "user": "alice", "paths": {"heavy_root": "/scratch/alice/heavy"}}
    assert cp.qe_gpu_root(c) == "/scratch/alice/heavy/opt" and cp.qe_gpu_env(c) == "" and cp.qe_gpu_env(None) == ""
    c["paths"]["qe_gpu_env"] = "/scratch/alice/heavy/opt/qe-7.5-gpu/qe-gpu.env"
    assert cp.qe_gpu_env(c).endswith("qe-gpu.env")


class _FakeSSH:
    def __init__(self, answers):
        self.answers, self.commands = answers, []

    def exec_command(self, command, timeout=None):
        import io
        self.commands.append(command)
        key = next(k for k in self.answers if k in command)
        out = io.BytesIO(self.answers[key].encode())
        return None, out, io.BytesIO(b"")

    def close(self):
        pass


def test_compute_panel_build_and_status_buttons(qapp, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QInputDialog, QMessageBox
    from tensorspec.gui.components import compute_panel as cpanel

    monkeypatch.setattr(cpanel, "CONFIG_FILE", str(tmp_path / "clusters.json"))
    ssh = _FakeSSH({"#GPUS": PROBE, "TENSORSPEC_EOF": "STARTED\n",
                    "STATUS:": "STATUS: DONE\n[..] total energy CPU -1.0 Ry, GPU -1.0 Ry\n"})
    monkeypatch.setattr(cpanel, "connect_cluster", lambda *a, **k: ssh)
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: ("/scratch/alice/run", True)))
    asked, shown = [], []
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: asked.append(a[2]) or QMessageBox.Yes))
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: shown.append(a[2])))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: shown.append("WARN " + a[2])))
    panel = cpanel.ComputeManagerPanel()
    panel.clusters = [{"name": "gpu-box", "host": "gpu.example.edu", "user": "alice",
                       "paths": {"heavy_root": "/scratch/alice/heavy"}}]
    panel.update_table()
    panel.table.selectRow(0)
    panel.build_gpu_qe()
    assert "HPC SDK" in asked[0] and gpub_url() in asked[0] and "--with-cuda-cc=70" in asked[0]
    launch = ssh.commands[1]
    assert "--with-cuda-cc=$CC" in launch and "CC=70" in launch and "TESTSRC=/scratch/alice/run" in launch
    assert panel.clusters[0]["paths"]["qe_gpu_root"] == "/scratch/alice/heavy/opt"
    assert "qe_gpu_env" not in panel.clusters[0]["paths"]               # recorded only when finished
    panel.gpu_build_status()
    assert panel.clusters[0]["paths"]["qe_gpu_env"] == "/scratch/alice/heavy/opt/qe-7.5-gpu/qe-gpu.env"
    assert shown[-1].startswith("DONE") and (tmp_path / "clusters.json").is_file()
    # a host without enough disk is refused before the license question
    ssh.answers["#GPUS"] = PROBE.replace("132", "10")
    n = len(asked)
    panel.build_gpu_qe()
    assert len(asked) == n and shown[-1].startswith("WARN") and "GB free" in shown[-1]
    panel.deleteLater()
    qapp.processEvents()


def gpub_url():
    return g.LICENSE_URL
