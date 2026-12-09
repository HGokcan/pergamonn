#!/usr/bin/env bash
# PERGAMONN installer: creates (or updates) the conda environment from environment.yml and adds
# the GPU packages that fit this machine, then checks what works.
#
#   bash install.sh                 GPU support if a GPU is found (default: --auto)
#   bash install.sh --gpu           GPU support required: stop if no usable GPU is found
#   bash install.sh --cpu           no GPU packages
#   bash install.sh --test          run the quick test suites (units, batching) when it is done
#   bash install.sh --test-all      run every test suite instead (~30 min, downloads the models)
#   bash install.sh --basic         leave out the MM / MD packages (openmm, openmmforcefields,
#                                   openff-*, ambertools): a much smaller and faster install
#                                   that runs --calc instant / opt / pes / lcse. --calc binding
#                                   then stops with a message naming the packages, and its test
#                                   suites are skipped. Adding them later needs no reinstall
#   bash install.sh --openeye       also install the OpenEye toolkits (openeye channel, needs a
#                                   licence in OE_LICENSE): rotor_source / conformer_engine:
#                                   openeye. Not in environment.yml, so an ordinary install
#                                   never solves against that channel
#   bash install.sh --mlip-dir DIR  keep the model files in DIR instead of inside the package:
#                                   sets PERGAMONN_MLIP_DIR in the environment, so every
#                                   `conda activate` has it (needed when the installation
#                                   belongs to someone else and you cannot write to it)
# Runs on Linux and macOS. Windows: use WSL2 (Linux inside Windows); see the message the script
# prints in a Windows shell.
#   options: --name ENV (default pergamonn), --cuda N (CUDA major version, NVIDIA only),
#            --basic, --openeye, --mlip-dir DIR, --test, --test-all,
#            --dry-run (print the commands, change nothing)
#
# What --auto / --gpu add on top of environment.yml:
#   macOS (Apple silicon or Intel)  ocl_icd_wrapper_apple: lets OpenMM's OpenCL platform see the
#                                   Mac GPU (PyTorch uses it through MPS; nothing to add)
#   Linux + NVIDIA (nvidia-smi)     cuda-version=N, openmm and pytorch built for CUDA: OpenMM's
#                                   CUDA platform and PyTorch on the GPU; N = 12 by default (any
#                                   driver that reports CUDA >= 12 runs it), --cuda 13 to change
#   Linux + AMD (ROCm found)        ocl-icd-system: OpenMM's OpenCL platform through the ROCm
#                                   driver. OpenMM's faster HIP platform is not on conda-forge for
#                                   current OpenMM versions; see the note printed at the end.
# The environment file itself cannot do this: conda environment files have no per-machine
# sections, and these packages do not exist on every platform.
set -euo pipefail

NAME=pergamonn
MODE=auto
CUDA_MAJOR=
DRY=0
MLIP_DIR=
OPENEYE=0                     # --openeye: add the OpenEye toolkits from the openeye channel
BASIC=0                       # --basic: install without the MM / MD block of environment.yml
TESTS=none                    # --test: units batching, --test-all: every suite
while [ $# -gt 0 ]; do
  case "$1" in
    --gpu|-gpu) MODE=gpu ;;
    --cpu|-cpu) MODE=cpu ;;
    --auto) MODE=auto ;;
    --name) NAME="$2"; shift ;;
    --cuda) CUDA_MAJOR="$2"; shift ;;
    --mlip-dir) MLIP_DIR="$2"; shift ;;
    --openeye|--openeye-toolkits) OPENEYE=1 ;;
    --basic) BASIC=1 ;;
    --test) TESTS=quick ;;
    --test-all) TESTS=all ;;
    --dry-run) DRY=1 ;;
    -h|--help) sed -n '2,40p' "$0"; exit 0 ;;
    *) echo "@ ERROR: unknown option $1 (bash install.sh --help)"; exit 2 ;;
  esac
  shift
done

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
[ -f environment.yml ] || { echo "@ ERROR: environment.yml not found in $HERE"; exit 1; }

run() {                       # run or print a command
  echo "+ $*"
  [ "$DRY" = 1 ] || "$@"
}

# --- conda / mamba ------------------------------------------------------------------------
if command -v mamba >/dev/null 2>&1; then C=mamba
elif command -v conda >/dev/null 2>&1; then C=conda
else echo "@ ERROR: neither mamba nor conda found (install Miniforge: https://github.com/conda-forge/miniforge)"; exit 1
fi

# --- machine ------------------------------------------------------------------------------
OS="$(uname -s)"; ARCH="$(uname -m)"
case "$OS" in
  MINGW*|MSYS*|CYGWIN*|Windows*)
    echo "@ ERROR: this is a Windows shell ($OS). PERGAMONN runs on Linux and macOS; on Windows use"
    echo "         WSL2 (Windows Subsystem for Linux), which gives a full Linux (Ubuntu) inside Windows:"
    echo "           1. in PowerShell (as administrator):  wsl --install"
    echo "           2. open the Ubuntu app, install Miniforge for Linux, clone PERGAMONN there,"
    echo "              then run bash install.sh inside Ubuntu (NVIDIA GPUs work in WSL2 with CUDA)."
    echo "         Native Windows is not supported: AmberTools (needed by --calc binding) has no"
    echo "         Windows build on conda-forge."
    exit 1 ;;
esac
GPU=none; GPU_TEXT="no GPU found"
if [ "$OS" = Darwin ]; then
  if [ "$ARCH" = x86_64 ] && [ "$(sysctl -in sysctl.proc_translated 2>/dev/null || echo 0)" = 1 ]; then
    echo "@ WARNING: this terminal runs under Rosetta (x86_64 on Apple silicon). Use a native arm64"
    echo "           conda (Miniforge arm64) for full speed: python -c 'import platform; print(platform.machine())'"
  fi
  GPU=apple; GPU_TEXT="Mac GPU (OpenMM: OpenCL; PyTorch: MPS)"
elif [ "$OS" = Linux ]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    GPU=nvidia
    DRIVER_CUDA="$(nvidia-smi | grep -o 'CUDA Version: [0-9]*' | grep -o '[0-9]*$' || true)"
    GPU_TEXT="NVIDIA GPU, driver supports CUDA ${DRIVER_CUDA:-?}"
  elif command -v rocminfo >/dev/null 2>&1 || command -v rocm-smi >/dev/null 2>&1 || [ -d /opt/rocm ]; then
    GPU=amd; GPU_TEXT="AMD GPU (ROCm)"
  fi
fi
echo "machine : $OS $ARCH, $GPU_TEXT"
echo "mode    : $MODE    environment: $NAME    tool: $C"

if [ "$MODE" = gpu ] && [ "$GPU" = none ]; then
  echo "@ ERROR: --gpu, but no GPU was found (Linux: nvidia-smi or ROCm; macOS: always)."
  echo "         Run without --gpu for a CPU-only environment."
  exit 1
fi
[ "$MODE" = cpu ] && GPU=none

if [ "$GPU" = nvidia ]; then
  if [ -z "$CUDA_MAJOR" ]; then CUDA_MAJOR=12; fi
  if [ -n "${DRIVER_CUDA:-}" ] && [ "$DRIVER_CUDA" -lt "$CUDA_MAJOR" ]; then
    echo "@ ERROR: the NVIDIA driver supports CUDA $DRIVER_CUDA, but CUDA $CUDA_MAJOR builds are requested;"
    if [ "$DRIVER_CUDA" -ge 12 ]; then
      echo "         use --cuda $DRIVER_CUDA, or update the driver."
    else
      echo "         update the driver (OpenMM conda packages need CUDA >= 12)."
    fi
    exit 1
  fi
fi

# --- environment from environment.yml -----------------------------------------------------
# --basic installs from a copy with the MM / MD block cut out, between the markers in the file.
# environment.yml itself is never touched: it stays the description of the full environment,
# so conda env create -f environment.yml by hand still gives you everything.
ENVFILE=environment.yml
if [ "$BASIC" = 1 ]; then
  ENVFILE="$(mktemp -t pergamonn-basic-XXXXXX.yml)"
  trap 'rm -f "$ENVFILE"' EXIT
  sed '/--- MM \/ MD begin ---/,/--- MM \/ MD end ---/d' environment.yml > "$ENVFILE"
  cut=$(( $(grep -c '^  - ' environment.yml) - $(grep -c '^  - ' "$ENVFILE") ))
  echo "basic install: $cut MM / MD package(s) left out ($ENVFILE)"
fi
if $C env list | awk '{print $1}' | grep -qx "$NAME"; then
  run $C env update -n "$NAME" -f "$ENVFILE"
else
  run $C env create -n "$NAME" -f "$ENVFILE"
fi

# --- GPU packages -------------------------------------------------------------------------
# ocl_icd_wrapper_apple and ocl-icd-system give OpenMM its OpenCL platform, so a basic
# install needs neither; the NVIDIA line keeps the PyTorch build and drops openmm.
case "$GPU" in
  apple)  [ "$BASIC" = 1 ] || run $C install -y -n "$NAME" -c conda-forge ocl_icd_wrapper_apple ;;
  nvidia) if [ "$BASIC" = 1 ]; then
            run $C install -y -n "$NAME" -c conda-forge "cuda-version=$CUDA_MAJOR" "pytorch=*=cuda*"
          else
            run $C install -y -n "$NAME" -c conda-forge "cuda-version=$CUDA_MAJOR" openmm "pytorch=*=cuda*"
          fi ;;
  amd)    [ "$BASIC" = 1 ] || run $C install -y -n "$NAME" -c conda-forge ocl-icd-system ;;
esac

# --- OpenEye (optional) --------------------------------------------------------------------
# From the openeye channel, and only when it is asked for: the toolkits need a licence, and
# environment.yml does not list them so that an ordinary install never solves that channel.
if [ "$OPENEYE" = 1 ]; then
  run $C install -y -n "$NAME" -c openeye openeye-toolkits
fi

# --- where the model files live -----------------------------------------------------------
# A model file is downloaded the first time it is asked for, into mlip_models/ of the
# installed package. --mlip-dir puts them somewhere else by setting PERGAMONN_MLIP_DIR in the
# environment itself, so it is set by every activation without touching a shell profile.
if [ -n "$MLIP_DIR" ]; then
  MLIP_DIR="$(eval echo "$MLIP_DIR")"                      # ~ expands
  case "$MLIP_DIR" in /*) ;; *) MLIP_DIR="$(pwd)/$MLIP_DIR" ;; esac
  run mkdir -p "$MLIP_DIR"
  # env config vars is a conda command; mamba passes it through, older mamba may not
  VARS_TOOL="$C"; command -v conda >/dev/null 2>&1 && VARS_TOOL=conda
  if ! run $VARS_TOOL env config vars set -n "$NAME" "PERGAMONN_MLIP_DIR=$MLIP_DIR"; then
    echo "@ WARNING: could not set PERGAMONN_MLIP_DIR in the environment."
    echo "           Put this in your shell profile instead:"
    echo "             export PERGAMONN_MLIP_DIR=$MLIP_DIR"
  fi
fi

# --- check --------------------------------------------------------------------------------
[ "$DRY" = 1 ] && { echo "(dry run: nothing installed)"; exit 0; }
echo
echo "checking the environment ..."
PGN_BASIC="$BASIC" $C run -n "$NAME" python - <<'PY'
import importlib
import os
basic = os.environ.get('PGN_BASIC') == '1'
mods = ['rdkit', 'torch', 'aimnet', 'pergamonn.protein_tools', 'pergamonn.mlip']
if not basic:            # --basic leaves these out on purpose: not missing, absent
    mods = ['openmm', 'openmmforcefields', 'openff.toolkit', 'openff.nagl_models',
            'pergamonn.mm'] + mods
ok = True
for mod in mods:
    try:
        importlib.import_module(mod)
    except Exception as err:                                   # noqa: BLE001
        ok = False
        print(f'  MISSING  {mod}: {err}')
import shutil, torch
if basic:
    print(f'  PyTorch {torch.__version__}   (basic install: no MM / MD packages)')
else:
    import openmm
    print(f'  OpenMM {openmm.__version__}, PyTorch {torch.__version__}')
# OpenMM platforms: a tiny context on each shows whether the platform really works
if not basic:
    sys_ = openmm.System(); sys_.addParticle(1.0)
    for i in range(openmm.Platform.getNumPlatforms()):
        p = openmm.Platform.getPlatform(i)
        try:
            ctx = openmm.Context(sys_, openmm.VerletIntegrator(0.001), p)
            print(f'  OpenMM platform {p.getName():<10s} works')
            del ctx
        except Exception as err:                               # noqa: BLE001
            print(f'  OpenMM platform {p.getName():<10s} installed, not usable: {str(err).splitlines()[0]}')
print(f'  PyTorch CUDA: {torch.cuda.is_available()}   MPS: {getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()}')
if not basic:
    for exe in ('antechamber', 'parmchk2', 'sqm'):
        print(f'  {exe:<12s} {shutil.which(exe) or "NOT FOUND"}')
print('  all packages found' if ok else '  @ some packages are missing (see above)')
PY

if [ "$GPU" = amd ]; then
  cat <<'TXT'

Note (AMD): OpenMM runs on the GPU through OpenCL here. OpenMM's HIP platform is faster, but is
distributed for current versions only as pip wheels (pip install "openmm[hip6]" or [hip7]), which
replace the conda OpenMM; do that only if you know you need it.
TXT
fi
# --- the model folder, and the tests if they were asked for -------------------------------
echo
if [ "$BASIC" = 1 ]; then
  echo "installation : basic (no MM / MD packages)"
  echo "               --calc instant / opt / pes / lcse work; --calc binding stops with a"
  echo "               message naming what to install, and its test suites are skipped."
  echo "               To add them later, no reinstall needed:"
  echo "                 conda install -n $NAME -c conda-forge openmm openmmforcefields \\"
  echo "                       openff-toolkit openff-nagl openff-nagl-models ambertools"
fi
if $C run -n "$NAME" python -c 'import openeye' >/dev/null 2>&1; then
  echo "openeye      : installed ($([ -n "${OE_LICENSE:-}" ] && echo "OE_LICENSE=$OE_LICENSE" \
                                    || echo 'no OE_LICENSE set: set it before using openeye'))"
else
  echo "openeye      : not installed; rotor_source / conformer_engine: openeye need it"
  echo "               (bash install.sh --openeye, and a licence in OE_LICENSE)"
fi
if [ -n "$MLIP_DIR" ]; then
  echo "model files  : $MLIP_DIR  (PERGAMONN_MLIP_DIR, set in the environment)"
  echo "               activate the environment again for it to take effect"
else
  echo "model files  : mlip_models/ inside the installed package; each one is downloaded the"
  echo "               first time it is asked for (about 660 MB for every model the tests use)."
  echo "               Cannot write there, or want them elsewhere? Reinstall with"
  echo "                 bash install.sh --mlip-dir DIR"
  echo "               or set PERGAMONN_MLIP_DIR yourself."
fi

if [ "$TESTS" != none ]; then
  echo
  if [ "$TESTS" = quick ]; then
    echo "running the quick test suites (units, batching) ..."
    set +e; $C run -n "$NAME" pergamonn --test units batching --clean; status=$?; set -e
  else
    echo "running every test suite (this takes around half an hour and downloads the models) ..."
    set +e; $C run -n "$NAME" pergamonn --test --clean; status=$?; set -e
  fi
  if [ $status -ne 0 ]; then
    echo
    echo "@ WARNING: the tests reported a failure (exit code $status). The environment is"
    echo "           installed and usable; the suite logs say what failed."
  fi
fi

echo
echo "done: mamba activate $NAME (or conda activate $NAME), then pergamonn --test --quick"
