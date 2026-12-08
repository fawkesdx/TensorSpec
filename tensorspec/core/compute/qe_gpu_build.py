"""User-space GPU (CUDA) build of Quantum ESPRESSO on a remote Linux host (no Qt, no SSH).

The compute panel's "Build GPU Quantum ESPRESSO…" runs :func:`probe_command` over SSH, reads
the GPUs with :func:`parse_probe`, asks the user to accept NVIDIA's HPC SDK license, then
starts :func:`build_script` detached with :func:`launch_command` and follows it with
:func:`status_command` / :func:`parse_status`. The GPU pw.x is then used by sourcing
:func:`env_file` (stored as ``paths.qe_gpu_env`` in the cluster profile).

Build steps (restartable, progress in ``<root>/gpu_build_STATUS``, log ``<root>/gpu_build.log``):

0. checks: nvidia-smi, >= 30 GB free under ``root``, the SDK URL is reachable
1. NVIDIA HPC SDK (silent single-user install; accepting its license is the user's call)
2. QE source
3. configure: nvfortran / nvc, ``--with-cuda-cc``, ``--with-cuda-runtime`` (else "cudafor
   module not found"), ``--with-cuda-mpi=yes``, OpenMP, no ScaLAPACK
4. ``make pw pp`` into ``<root>/qe-<ver>-gpu/bin`` and the env file
5. validation: the SCF in ``test_dir`` on one GPU; its total energy must match the CPU
   ``scf.out`` in the same folder within ``tol_ry``

Launch convention for the GPU backend: one MPI rank per GPU, ``pw.x -nk <nGPU>``,
``OMP_NUM_THREADS=1``; GPU use is decided by the binary, not by an input variable.
"""
from __future__ import annotations

import re
import shlex

#: NVIDIA HPC SDK release and its bundled CUDA. 25.7 bundles CUDA 12.9 only, which still
#: supports Volta (cc 7.0, removed in CUDA 13) and every newer GPU.
# shortcut: one toolkit for every GPU; move to a CUDA 13 bundle (SDK >= 25.9) once Volta is not needed.
NVHPC_VERSION = "25.7"
CUDA_VERSION = "12.9"
QE_VERSION = "7.5"
MIN_FREE_GB = 30
STATUS_FILE = "gpu_build_STATUS"
LOG_FILE = "gpu_build.log"
SCRIPT_FILE = "build_qe_gpu.sh"
LICENSE_URL = "https://docs.nvidia.com/hpc-sdk/eula/index.html"


def probe_command(root: str) -> str:
    """Remote one-liner: GPUs (name, compute capability, driver) and free disk under ``root``."""
    q = shlex.quote(root)
    return (f"mkdir -p {q}; echo '#GPUS'; "
            "nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader 2>&1; "
            f"echo '#FREE_GB'; df -BG {q} | awk 'NR==2{{print $4}}' | tr -d G")


def parse_probe(text: str) -> dict:
    """``{"gpus": [{name, cc, driver}], "free_gb": int | None, "error": str}`` from the probe."""
    gpus, free, error, section = [], None, "", None
    for line in str(text).splitlines():
        line = line.strip()
        if line in ("#GPUS", "#FREE_GB"):
            section = line
            continue
        if not line:
            continue
        if section == "#GPUS":
            parts = [p.strip() for p in line.split(",")]
            m = re.fullmatch(r"(\d+)\.(\d+)", parts[1]) if len(parts) == 3 else None
            if m:
                gpus.append({"name": parts[0], "cc": int(m.group(1)) * 10 + int(m.group(2)), "driver": parts[2]})
            else:
                error = error or line
        elif section == "#FREE_GB" and line.isdigit():
            free = int(line)
    if not gpus and not error:
        error = "no NVIDIA GPU found (nvidia-smi gave nothing)"
    return {"gpus": gpus, "free_gb": free, "error": error}


def build_plan(probe: dict) -> dict:
    """``--with-cuda-cc`` (the lowest GPU's), SDK and CUDA versions, and what blocks the build."""
    gpus = probe.get("gpus") or []
    problems = []
    if probe.get("error"):
        problems.append(probe["error"])
    if gpus and min(g["cc"] for g in gpus) < 50:
        problems.append("compute capability below 5.0 is not supported by CUDA 12")
    free = probe.get("free_gb")
    if free is not None and free < MIN_FREE_GB:
        problems.append(f"only {free} GB free, the build needs >= {MIN_FREE_GB} GB")
    return {
        "cc": min(g["cc"] for g in gpus) if gpus else None,
        "n_gpus": len(gpus),
        "nvhpc": NVHPC_VERSION,
        "cuda": CUDA_VERSION,
        "qe": QE_VERSION,
        "problems": problems,
    }


def qe_prefix(root: str, qe_version: str = QE_VERSION) -> str:
    return f"{root.rstrip('/')}/qe-{qe_version}-gpu"


def env_file(root: str, qe_version: str = QE_VERSION) -> str:
    """The file to ``source`` before running the GPU pw.x."""
    return f"{qe_prefix(root, qe_version)}/qe-gpu.env"


def build_script(*, root: str, cc: int, jobs: int = 6, test_dir: str = "", tol_ry: float = 1e-4,
                 nvhpc_version: str = NVHPC_VERSION, cuda_version: str = CUDA_VERSION,
                 qe_version: str = QE_VERSION) -> str:
    """The bash build script (see the module docstring for its steps)."""
    major, minor = nvhpc_version.split(".")
    nvyear, nvtag = f"20{major}", f"{major}{minor}"
    return f"""#!/bin/bash
# GPU Quantum ESPRESSO {qe_version} build (written by TensorSpec). Restartable; progress in $ROOT/{STATUS_FILE}.
set -uo pipefail
ROOT={shlex.quote(root)}
CC={int(cc)}; JOBS={int(jobs)}; TESTSRC={shlex.quote(test_dir)}; TOL={float(tol_ry)}
NVVER={nvhpc_version}; CUDAV={cuda_version}; QEVER={qe_version}
NVPKG=nvhpc_{nvyear}_{nvtag}_Linux_x86_64_cuda_$CUDAV
NVURL=https://developer.download.nvidia.com/hpc-sdk/$NVVER/$NVPKG.tar.gz
QEURLS="https://gitlab.com/QEF/q-e/-/archive/qe-$QEVER/q-e-qe-$QEVER.tar.gz https://github.com/QEF/q-e/archive/refs/tags/qe-$QEVER.tar.gz"
NVDIR=$ROOT/nvidia/hpc_sdk; NVROOT=$NVDIR/Linux_x86_64/$NVVER
QEDIR=$ROOT/qe-$QEVER-gpu; SRC=$ROOT/src; ENVF=$QEDIR/qe-gpu.env
mkdir -p "$SRC" "$QEDIR"
log()  {{ echo "[$(date '+%F %T')] $*"; }}
step() {{ echo "$1" > "$ROOT/{STATUS_FILE}"; log "== $1"; }}
fail() {{ echo "FAILED: $*" > "$ROOT/{STATUS_FILE}"; log "FAILED: $*"; exit 1; }}

step "0/5 checks"
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv || fail "nvidia-smi does not work"
FREE=$(df -BG "$ROOT" | awk 'NR==2{{print $4}}' | tr -d G); [ "$FREE" -ge {MIN_FREE_GB} ] || fail "need >= {MIN_FREE_GB} GB free on $ROOT"
curl -sSfIL --max-time 30 "$NVURL" > /dev/null || fail "cannot reach $NVURL (network / proxy)"

step "1/5 NVIDIA HPC SDK $NVVER (CUDA $CUDAV)"
if [ ! -x "$NVROOT/compilers/bin/nvfortran" ]; then
  cd "$SRC"
  if [ ! -s "$NVPKG.tar.gz" ]; then
    curl -fL --retry 3 -o "$NVPKG.tar.gz.part" "$NVURL" || fail "download of the HPC SDK"
    mv "$NVPKG.tar.gz.part" "$NVPKG.tar.gz"
  fi
  [ -d "$NVPKG" ] || tar xpzf "$NVPKG.tar.gz" || fail "unpacking the HPC SDK"
  # the license was accepted by the user in TensorSpec before this script was started
  NVHPC_SILENT=true NVHPC_INSTALL_DIR="$NVDIR" NVHPC_INSTALL_TYPE=single "./$NVPKG/install" || fail "HPC SDK install"
  rm -rf "./$NVPKG"
fi
cat > "$QEDIR/nvhpc.env" <<ENV
export NVROOT=$NVROOT
export NVHPC_CUDA_HOME=$NVROOT/cuda/$CUDAV
export PATH=$NVROOT/compilers/bin:$NVROOT/comm_libs/mpi/bin:\\$PATH
export LD_LIBRARY_PATH=$NVROOT/compilers/lib:$NVROOT/cuda/$CUDAV/lib64:$NVROOT/math_libs/$CUDAV/lib64:$NVROOT/comm_libs/mpi/lib:\\${{LD_LIBRARY_PATH:-}}
HPCX_INIT=\\$(ls -d $NVROOT/comm_libs/$CUDAV/hpcx/latest/hpcx-init.sh 2>/dev/null | head -1)
if [ -n "\\$HPCX_INIT" ]; then source "\\$HPCX_INIT"; hpcx_load; fi
ENV
source "$QEDIR/nvhpc.env"
which nvfortran nvc mpif90 mpirun || fail "compilers or MPI wrappers missing after the install"

step "2/5 Quantum ESPRESSO $QEVER source"
QESRC=$SRC/q-e-qe-$QEVER
if [ ! -f "$QESRC/configure" ]; then
  cd "$SRC"; ok=0
  for u in $QEURLS; do
    curl -fL --retry 3 -o qe.tar.gz "$u" && mkdir -p "$QESRC" && tar xzf qe.tar.gz -C "$QESRC" --strip-components=1 && ok=1 && break
  done
  [ $ok = 1 ] || fail "download of QE $QEVER"
fi

step "3/5 configure (cc$CC, CUDA runtime $CUDAV)"
cd "$QESRC"
if [ ! -f make.inc ] || ! grep -q "cc$CC" make.inc; then
  FC=nvfortran F90=nvfortran F77=nvfortran CC=nvc CXX=nvc++ MPIF90=mpif90 \\
  ./configure --enable-parallel --enable-openmp --with-scalapack=no \\
              --with-cuda="$NVHPC_CUDA_HOME" --with-cuda-cc=$CC --with-cuda-runtime=$CUDAV \\
              --with-cuda-mpi=yes > "$ROOT/qe_configure.log" 2>&1 || fail "configure (see $ROOT/qe_configure.log)"
fi

step "4/5 compile pw + pp"
if [ ! -x "$QEDIR/bin/pw.x" ]; then
  make -j"$JOBS" pw pp > "$ROOT/qe_make.log" 2>&1 || fail "make (see $ROOT/qe_make.log)"
  mkdir -p "$QEDIR/bin"; cp -L bin/*.x "$QEDIR/bin/"
fi
cat > "$ENVF" <<ENV
source $QEDIR/nvhpc.env
export PATH=$QEDIR/bin:\\$PATH
export OMP_NUM_THREADS=1
# one MPI rank per GPU:  mpirun -np <nGPU> pw.x -nk <nGPU> -in scf.in
ENV

step "5/5 validation: GPU SCF vs CPU"
if [ -n "$TESTSRC" ] && [ -f "$TESTSRC/scf.in" ] && [ -f "$TESTSRC/scf.out" ]; then
  T=$ROOT/qe_gpu_test; rm -rf "$T"; mkdir -p "$T"; cd "$T"
  cp "$TESTSRC/scf.in" .; cp "$TESTSRC/scf.out" scf_cpu.out
  [ -d "$TESTSRC/pseudo" ] && cp -r "$TESTSRC/pseudo" .   # relative pseudo_dir as in TensorSpec runs
  source "$ENVF"
  CUDA_VISIBLE_DEVICES=0 mpirun -np 1 pw.x -in scf.in > scf_gpu.out 2>&1
  grep -q "JOB DONE" scf_gpu.out || fail "GPU test run (see $T/scf_gpu.out)"
  ECPU=$(grep '^!' scf_cpu.out | tail -1 | awk '{{print $(NF-1)}}')
  EGPU=$(grep '^!' scf_gpu.out | tail -1 | awk '{{print $(NF-1)}}')
  log "total energy CPU $ECPU Ry, GPU $EGPU Ry"
  awk -v a="$ECPU" -v b="$EGPU" -v t="$TOL" 'BEGIN{{d=a-b; if (d<0) d=-d; exit !(a!="" && b!="" && d<=t)}}' \\
    || fail "GPU energy $EGPU Ry differs from CPU $ECPU Ry by more than $TOL Ry"
  echo "DONE" > "$ROOT/{STATUS_FILE}"
else
  log "no test folder with scf.in + scf.out; validation skipped"
  echo "DONE (untested)" > "$ROOT/{STATUS_FILE}"
fi
log "finished: source $ENVF"
"""


def launch_command(root: str, script: str) -> str:
    """Remote command that writes the script under ``root`` and starts it detached."""
    q = shlex.quote(root)
    return (f"mkdir -p {q} && cat > {q}/{SCRIPT_FILE} <<'TENSORSPEC_EOF'\n{script}TENSORSPEC_EOF\n"
            f"cd {q} && nohup bash {SCRIPT_FILE} > {LOG_FILE} 2>&1 < /dev/null & echo STARTED")


def status_command(root: str, lines: int = 20) -> str:
    q = shlex.quote(root)
    return (f"echo \"STATUS: $(cat {q}/{STATUS_FILE} 2>/dev/null || echo 'not started')\"; "
            f"tail -n {int(lines)} {q}/{LOG_FILE} 2>/dev/null")


def parse_status(text: str) -> dict:
    """``{"status", "done", "validated", "failed", "step", "log"}`` from :func:`status_command` output."""
    lines = str(text).splitlines()
    status = lines[0].split("STATUS:", 1)[1].strip() if lines and "STATUS:" in lines[0] else ""
    m = re.match(r"(\d)/5", status)
    return {
        "status": status,
        "done": status.startswith("DONE"),
        "validated": status == "DONE",
        "failed": status.startswith("FAILED"),
        "step": int(m.group(1)) if m else (5 if status.startswith("DONE") else None),
        "log": "\n".join(lines[1:]),
    }

