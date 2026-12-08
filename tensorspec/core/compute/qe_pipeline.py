"""Build the QE run script (bash / PowerShell) for the DFT suite pipeline (no Qt).

Stages, in order, each optional and each restartable (a stage whose output already
contains ``JOB DONE`` is skipped so a failed chain can be resumed):

    relax -> sync (relaxed CIF + regenerated inputs) -> scf
          -> [bands -> bands.x -> projwfc.x]            (ab-initio band structure)
          -> [pp.x plot_num=11 -> average.x]            (work function)
          -> [nscf -> wannier90 -pp -> pw2wannier90 -> wannier90]

The MPI launcher prefix is adapted afterwards by ``cluster_paths.adapt_pipeline_mpi_launcher``.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass
class PipelineStages:
    relax: bool = False
    scf: bool = True
    bands: bool = False
    wannier: bool = True
    workfunction: bool = False
    restartable: bool = True
    gzip_atomic_proj: bool = True


@dataclass
class PipelineCommands:
    pw_mpi_cmd: str = ""
    pw_exec: str = "pw.x"
    wan_mpi_cmd: str = ""
    wan_exec: str = "wannier90.x"
    pw2wan_exec: str = "pw2wannier90.x"
    bandsx_exec: str = "bands.x"
    projwfc_exec: str = "projwfc.x"
    pp_exec: str = "pp.x"
    average_exec: str = "average.x"
    post_mpi_cmd: str = ""  # launcher for projwfc.x (parallel); bands.x / pp.x / average.x run serial
    pw_ranks: int = 1
    wan_ranks: int = 1
    prefix: str = "tensorspec_run"
    extra_env: dict = field(default_factory=dict)


def _hse_block(kmesh, windows: bool) -> str:
    if windows:
        return (
            "# ==================================================================\n"
            "# ADVANCED: HSE HYBRID FUNCTIONAL SWITCH\n"
            "# By default, this script runs a standard PBE calculation.\n"
            "# To run HSE, remove the '#' from the two replacement commands below.\n"
            "# ==================================================================\n"
            f"# (Get-Content scf.in) -replace '&SYSTEM', \"&SYSTEM`n    input_dft = 'hse',`n    nqx1 = {kmesh[0]}, nqx2 = {kmesh[1]}, nqx3 = {kmesh[2]},\" | Set-Content scf.in\n"
            f"# (Get-Content nscf.in) -replace '&SYSTEM', \"&SYSTEM`n    input_dft = 'hse',`n    nqx1 = {kmesh[0]}, nqx2 = {kmesh[1]}, nqx3 = {kmesh[2]},\" | Set-Content nscf.in\n\n"
        )
    return (
        "# ==================================================================\n"
        "# ADVANCED: HSE HYBRID FUNCTIONAL SWITCH\n"
        "# By default, this script runs a standard PBE calculation.\n"
        "# To run HSE, just uncomment (remove the '#') from the python command below.\n"
        "# ==================================================================\n"
        f"# python -c \"for f in ['scf.in','nscf.in']: d=open(f).read(); open(f,'w').write(d.replace('&SYSTEM','&SYSTEM\\n    input_dft=\\'hse\\',\\n    nqx1={kmesh[0]}, nqx2={kmesh[1]}, nqx3={kmesh[2]},'))\"\n\n"
    )


def build_qe_pipeline_script(
    *,
    kmesh,
    cmds: PipelineCommands,
    stages: PipelineStages,
    env_header: str,
    cuda_devices: str = "",
    use_gpu: bool = False,
    windows: bool = False,
) -> str:
    """Return the run script text. ``env_header`` is the bash export block (ignored on Windows,
    where ``py_env_ps`` lines in ``cmds.extra_env['ps']`` are used instead)."""
    if use_gpu and cmds.pw_ranks > 1:
        # GPU pw.x: one MPI rank per GPU, each its own k-point pool
        cmds = replace(cmds, pw_exec=f"{cmds.pw_exec} -nk {cmds.pw_ranks}")
    if windows:
        return _build_powershell(kmesh, cmds, stages, cuda_devices, use_gpu)
    return _build_bash(kmesh, cmds, stages, env_header)


def _build_bash(kmesh, c: PipelineCommands, st: PipelineStages, env_header: str) -> str:
    sync_cmd = (
        '"$PYTHON" -m tensorspec.core.dft.sync_after_relax '
        "--out-dir . --template-cif structure_template.cif"
    )
    lines = ["#!/bin/bash", "set -e", env_header.rstrip(), _hse_block(kmesh, False).rstrip(), "",
             "mkdir -p out tmp", "export TMPDIR=$(pwd)/tmp",
             f"PREFIX={c.prefix}",
             "# Edit this script to run specific parts of the pipeline",
             f"# pw.x ranks={c.pw_ranks}; pw2wannier90 ranks={c.wan_ranks}"]
    if st.restartable:
        lines += [
            "# Restartable: a stage whose output already says JOB DONE is skipped.",
            'done_ok() { grep -q "JOB DONE" "$1" 2>/dev/null; }',
            "run_stage() {  # run_stage <out file> <command...>",
            '  local out="$1"; shift',
            '  if done_ok "$out"; then echo "=== $out: already done, skipping ==="; return 0; fi',
            '  echo "=== ${out%.out} ==="',
            '  "$@" | tee "$out"',
            '  done_ok "$out" || { echo "FAILED: $out has no JOB DONE"; exit 4; }',
            "}",
        ]

    def stage(out: str, cmd: str) -> str:
        if st.restartable:
            return f"run_stage {out} {cmd}"
        return f'echo "=== {out[:-4]} ==="\n{cmd} | tee {out}'

    if st.relax:
        lines.append(stage("relax.out", f"{c.pw_mpi_cmd}{c.pw_exec} -in relax.in"))
        lines.append(sync_cmd)
    if st.scf:
        lines.append(stage("scf.out", f"{c.pw_mpi_cmd}{c.pw_exec} -in scf.in"))
    if st.bands:
        lines.append(stage("bands.out", f"{c.pw_mpi_cmd}{c.pw_exec} -in bands.in"))
        lines.append(stage("bandsx.out", f"{c.bandsx_exec} -in bandsx.in"))
        lines.append(stage("projwfc.out", f"{c.post_mpi_cmd}{c.projwfc_exec} -in projwfc.in"))
        if st.gzip_atomic_proj:
            lines.append(
                '[ -f "out/$PREFIX.save/atomic_proj.xml" ] && gzip -c "out/$PREFIX.save/atomic_proj.xml" '
                "> atomic_proj.xml.gz || true"
            )
    if st.workfunction:
        lines.append(stage("pp.out", f"{c.pp_exec} -in pp.in"))
        lines.append(f'echo "=== average.x ==="\n{c.average_exec} < avg.in | tee average.out')
    if st.wannier:
        lines.append(stage("nscf.out", f"{c.pw_mpi_cmd}{c.pw_exec} -in nscf.in"))
        lines.append(f"{c.wan_exec} -pp wannier90")
        lines.append(f"{c.wan_mpi_cmd}{c.pw2wan_exec} -in pw2wan.in | tee pw2wan.out")
        lines.append(f"{c.wan_exec} wannier90")
    return "\n".join(lines) + "\n"


def _build_powershell(kmesh, c: PipelineCommands, st: PipelineStages, cuda_devices: str, use_gpu: bool) -> str:
    sync_cmd = (
        "& $env:PYTHON -m tensorspec.core.dft.sync_after_relax "
        "--out-dir . --template-cif structure_template.cif"
    )
    py_ps = c.extra_env.get("ps", "")
    gpu_line = f"$env:CUDA_VISIBLE_DEVICES='{cuda_devices}'\n" if use_gpu else ""
    lines = ["$env:OMP_NUM_THREADS=1", py_ps.rstrip(), gpu_line.rstrip(), "", _hse_block(kmesh, True).rstrip(), "",
             "New-Item -ItemType Directory -Force -Path out, tmp | Out-Null",
             "$env:TMPDIR = Join-Path (Get-Location) 'tmp'",
             f"$PREFIX = '{c.prefix}'",
             "# Edit this script to run specific parts of the pipeline"]
    if st.restartable:
        lines += [
            "function Done-Ok($f) { (Test-Path $f) -and (Select-String -Path $f -Pattern 'JOB DONE' -Quiet) }",
        ]

    def stage(out: str, cmd: str) -> str:
        if st.restartable:
            return (
                f"if (Done-Ok '{out}') {{ Write-Host '=== {out}: already done, skipping ===' }} else {{\n"
                f"  Write-Host '=== {out[:-4]} ==='\n  {cmd} | Tee-Object -FilePath {out}\n"
                f"  if (-not (Done-Ok '{out}')) {{ Write-Error 'FAILED: {out} has no JOB DONE'; exit 4 }}\n}}"
            )
        return f"Write-Host '=== {out[:-4]} ==='\n{cmd} | Tee-Object -FilePath {out}"

    if st.relax:
        lines.append(stage("relax.out", f"{c.pw_mpi_cmd}{c.pw_exec} -in relax.in"))
        lines.append(sync_cmd)
    if st.scf:
        lines.append(stage("scf.out", f"{c.pw_mpi_cmd}{c.pw_exec} -in scf.in"))
    if st.bands:
        lines.append(stage("bands.out", f"{c.pw_mpi_cmd}{c.pw_exec} -in bands.in"))
        lines.append(stage("bandsx.out", f"{c.bandsx_exec} -in bandsx.in"))
        lines.append(stage("projwfc.out", f"{c.post_mpi_cmd}{c.projwfc_exec} -in projwfc.in"))
        if st.gzip_atomic_proj:
            lines.append(
                "if (Test-Path \"out/$PREFIX.save/atomic_proj.xml\") { Copy-Item \"out/$PREFIX.save/atomic_proj.xml\" atomic_proj.xml }"
            )
    if st.workfunction:
        lines.append(stage("pp.out", f"{c.pp_exec} -in pp.in"))
        lines.append(f"Write-Host '=== average.x ==='\nGet-Content avg.in | {c.average_exec} | Tee-Object -FilePath average.out")
    if st.wannier:
        lines.append(stage("nscf.out", f"{c.pw_mpi_cmd}{c.pw_exec} -in nscf.in"))
        lines.append(f"{c.wan_exec} -pp wannier90")
        lines.append(f"{c.wan_mpi_cmd}{c.pw2wan_exec} -in pw2wan.in | Tee-Object -FilePath pw2wan.out")
        lines.append(f"{c.wan_exec} wannier90")
    return "\n".join(lines) + "\n"
