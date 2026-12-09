# Installation

PergamoNN is installed in one conda environment that holds every dependency, with PergamoNN
itself copied into that environment as the `pergamonn` command. The folder it was installed
from can then be deleted: nothing a run needs is left behind in it.

`bash install.sh` is the way to install it. It builds the environment and adds the GPU
packages for the machine it is run on, which `environment.yml` cannot do on its own.

## Requirements

- A conda distribution. Miniforge with `mamba` is recommended; `conda` works the same way.
- Linux or macOS. On Apple silicon (M1 and later) use a native **arm64** conda (Miniforge
    arm64); see the check below. On Windows, use WSL2 and install inside Ubuntu — native
    Windows is not supported, and `install.sh` says so if it is started in a Windows shell.
- About 1 GB of disk space for the model files. They are downloaded on first use, and
    MACE-OMOL-0 alone is 422 MB.
- Optional: a CUDA GPU, and an OpenEye licence (see below).

On Apple silicon, check that the conda Python is native:

```bash
python -c "import platform; print(platform.machine())"     # must print arm64
```

## Install

In the PergamoNN folder (the one with `environment.yml` and `install.sh`):

```bash
bash install.sh
mamba activate pergamonn        # or: conda activate pergamonn
pergamonn --help
```

What it does, in this order:

1. Creates the `pergamonn` environment from `environment.yml`, or updates it if it already
     exists, and installs PergamoNN into it.
2. Adds the GPU packages that fit this machine: `ocl_icd_wrapper_apple` on macOS (PyTorch
     uses MPS and needs nothing), CUDA builds of `openmm` and `pytorch` on Linux with an
     NVIDIA driver, `ocl-icd-system` on Linux with ROCm. A conda environment file has no
     per-machine sections, so this cannot live in `environment.yml`.
3. Installs the OpenEye toolkits, if `--openeye` was given, and sets `PERGAMONN_MLIP_DIR`,
     if `--mlip-dir` was given. With `--basic` it installs no MM / MD packages, and skips the
     OpenCL shims, which exist only to give OpenMM a GPU platform.
4. Checks the result: imports every package a run needs, prints the OpenMM and PyTorch
     versions, tries each OpenMM platform on a one-particle system to see which really work,
     reports whether CUDA or MPS is available, and looks for `antechamber`, `parmchk2` and
     `sqm`.
5. Runs the test suites, if `--test` or `--test-all` was given.

Options:

| option | effect |
|---|---|
| *(none)* | `--auto`: GPU support if a usable GPU is found, CPU otherwise |
| `--gpu` | GPU support required: stop if no usable GPU is found |
| `--cpu` | no GPU packages |
| `--cuda N` | CUDA major version for the NVIDIA builds (default 12) |
| `--basic` | leave out the MM / MD packages: no `--calc binding`, a much smaller install (see [A basic installation](#a-basic-installation)) |
| `--openeye` | also install the OpenEye toolkits, from the `openeye` channel (see [OpenEye](#openeye-optional)) |
| `--mlip-dir DIR` | keep the model files in `DIR` (see [Model files](#model-files)) |
| `--test` | run the quick suites (`units`, `batching`) when it is done: a few seconds, no downloads |
| `--test-all` | run every suite instead: around half an hour, and it downloads every model |
| `--name ENV` | environment name (default `pergamonn`) |
| `--dry-run` | print the commands, change nothing |
| `--help` | the same list |

A test failure warns; it does not undo the installation. To start again from scratch:

```bash
mamba deactivate
mamba env remove -n pergamonn
bash install.sh
```

## Installing without install.sh

Possible, and the environment is the same except for the GPU packages of step 2 above, which
you then add by hand:

```bash
mamba env create -f environment.yml          # or: conda env create -f environment.yml
mamba activate pergamonn
pergamonn --help
```

`environment.yml` installs from conda-forge:

| group | packages |
|---|---|
| NNPs | `pytorch>=2.10`, `torchani` |
| scientific stack | `numpy`, `scipy`, `psutil`, `pyyaml`, `matplotlib` |
| chemistry | `ase`, `rdkit` |
| MM / MD | `openmm`, `openmmforcefields`, `openff-toolkit`, `openff-nagl`, `openff-nagl-models`, `ambertools` |

It also installs from pip:

| package | why |
|---|---|
| `aimnet` | runs the AIMNet2 `.pt` models (needs PyTorch ≥ 2.10) |
| `mace-torch` | runs the MACE models (≥ 0.3.14 for MACE-OMOL-0) |
| `.` | PergamoNN itself, which provides the `pergamonn` command |

Every package is imported by PergamoNN or by its test suites; nothing is installed for
convenience. The MM / MD group is the heaviest part of the solve and the least portable, and
only `--calc binding` needs it — so if the solve is slow or fails, `--basic` is the answer
rather than commenting out one package.

## A basic installation

```bash
bash install.sh --basic
```

installs everything except the MM / MD group — `openmm`, `openmmforcefields`,
`openff-toolkit`, `openff-nagl`, `openff-nagl-models` and `ambertools`. That group is the
block between the two `--- MM / MD ---` markers in `environment.yml`; `--basic` installs from a
temporary copy with those lines cut out, and never modifies `environment.yml` itself, so
`conda env create -f environment.yml` by hand still gives you the full environment.

What a basic installation can do:

| | |
|---|---|
| `--calc instant`, `--calc opt`, `--calc pes`, `--calc lcse` | work normally |
| `--calc binding` | stops before it starts, naming the packages that are missing and the command that adds them |
| `pergamonn --test` | the `binding`, `mm_pocket` and `score` suites are reported `SKIP`; the other 15 run, and the exit code is 0 |
| `pergamonn --test binding` (named) | an error, because you asked for a suite this installation cannot run |

Nothing records that an installation was basic: whether `--calc binding` can run is decided by
what is importable. So adding the packages later is the whole upgrade — no reinstall, no flag:

```bash
conda install -n pergamonn -c conda-forge openmm openmmforcefields openff-toolkit \
      openff-nagl openff-nagl-models ambertools
```

and `--calc binding` with its three suites works on the next run. The same holds the other way:
remove one of the six from a full environment and `--calc binding` stops, with that package
named.

## The `pergamonn` command

`pip install .` (run by `environment.yml`) installs the package from `pyproject.toml`.

- It provides the command `pergamonn`, the same as `python -m pergamonn`.
- Everything lands in one folder, `site-packages/pergamonn/`: the subpackages (`mlip`,
    `opt_tools`, `lcse`, `binding`, `mm`, `protein_tools`, `utilities`), the command line
    (`cli.py`), the model registry (`mlip_models/registry.yaml`) and the test suites with
    their input molecules (`test/`).
- A *copy* install, so the folder you installed from is no longer needed. The other side of
    that: a change to the code only takes effect after installing again.

To install into an existing environment instead:

```bash
pip install /path/to/pergamonn
```

Working **on** PergamoNN rather than with it? Install it editable instead, and the code,
the registry and the model files all stay in your clone, where a change takes effect at once:

```bash
pip install -e /path/to/pergamonn
```

The scientific dependencies are deliberately not listed in `pyproject.toml`, so pip never
replaces the conda builds of PyTorch, RDKit or OpenMM.

## Model files

Model files are **not** part of the repository and not part of the installed package: only
`mlip_models/registry.yaml` is installed, and each model is downloaded the first time it is
asked for (about 660 MB for every model the test suites use).

A model file is looked for in these folders, in this order, and the first copy found is used:

1. `$PERGAMONN_MLIP_DIR`, if it is set
2. `mlip_models/` inside the installed package

A file that no folder has is downloaded — to `$PERGAMONN_MLIP_DIR` when it is set, otherwise
into the installed package. Because both folders are searched, a model an administrator put
in the installation is used by everyone, while a user who sets the variable still gets their
own downloads.

Each file is checked against the sha256 checksum and size in the registry. A file that does
not match is never used: the run stops and names the file and the folder it came from, so a
model someone deliberately installed is never silently replaced. Remove it and it is
downloaded again.

To keep the model files somewhere else — a shared disk, or an installation you cannot write
to — give the folder at install time:

```bash
bash install.sh --mlip-dir /shared/mlip_models
```

That sets `PERGAMONN_MLIP_DIR` in the environment itself, so every `conda activate` has it
without touching a shell profile (`conda env config vars unset PERGAMONN_MLIP_DIR -n
pergamonn` undoes it). Setting the variable by hand works just as well:

```bash
export PERGAMONN_MLIP_DIR=/shared/mlip_models
```

If a download has nowhere to go — the usual case being an installation owned by somebody
else — the run stops and says so, naming the variable to set.

Every log records which folder each model's files actually came from, so a result can be
traced to the weights that produced it. The download hosts are `storage.googleapis.com`
(AIMNet2), `github.com` and `raw.githubusercontent.com` (AIMNet2-CPCM, MACE).

To download everything in advance, run the model test suite once: `pergamonn --test
mlip_models`, or install with `bash install.sh --test-all`.

## OpenEye (optional)

Two settings use the OpenEye toolkits:

- `rotor_source: openeye` in `--calc opt`
- `conformer_engine: omega` in `--calc lcse`

They are **not installed by default**: they come from the `openeye` channel and need a
licence, so `environment.yml` does not list them and an ordinary install never solves against
that channel. Ask for them:

```bash
bash install.sh --openeye
# or, into an environment that already exists:
conda install -n pergamonn -c openeye openeye-toolkits
```

and point at a licence:

```bash
export OE_LICENSE=/path/to/oe_license.txt      # e.g. in ~/.zshrc or ~/.bashrc
```

Without the toolkits, or without a licence, only those two settings fail, each with a message
when the settings are read. Everything else uses RDKit. `install.sh` says which of the two you
have in its closing summary.

## Check the installation

```bash
pergamonn --test units batching   # a few seconds, no model downloads
pergamonn --test --quick          # every suite without the slow tests
```

`pergamonn --test` runs the suites where they are installed and writes the results there, so
it needs write access to `site-packages/pergamonn/test/`. In an installation owned by someone
else, clone the repository and run the suites from there instead — the repository holds the
inputs and the results of a run on the developer's machine, which is also what to compare
against by eye.

See [Tests](tests.md).
