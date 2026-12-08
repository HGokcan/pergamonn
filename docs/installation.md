# Installation

PergamoNN is installed in one conda environment that holds every dependency, with PergamoNN
itself copied into that environment as the `pergamonn` command. The folder it was installed
from can then be deleted: nothing a run needs is left behind in it.

## Requirements

- A conda distribution. Miniforge with `mamba` is recommended; `conda` works the same way.
- Linux or macOS. On Apple silicon (M1 and later) use a native **arm64** conda (Miniforge
    arm64); see the check below.
- About 1 GB of disk space for the model files. They are downloaded on first use, and
    MACE-OMOL-0 alone is 422 MB.
- Optional: a CUDA GPU, and an OpenEye licence (see below).

On Apple silicon, check that the conda Python is native:

```bash
python -c "import platform; print(platform.machine())"     # must print arm64
```

## Create the environment

In the PergamoNN folder (the one with `environment.yml` and `pyproject.toml`):

```bash
mamba env create -f environment.yml          # or: conda env create -f environment.yml
mamba activate pergamonn
pergamonn --help
```

To start again from scratch:

```bash
mamba deactivate
mamba env remove -n pergamonn
mamba env create -f environment.yml
```

`bash install.sh` does the same and adds the GPU packages that fit the machine. Its options
that matter here:

| option | effect |
|---|---|
| `--mlip-dir DIR` | keep the model files in `DIR` (see [Model files](#model-files)) |
| `--test` | run the quick suites (`units`, `batching`) when it is done: a few seconds, no downloads |
| `--test-all` | run every suite instead: around half an hour, and it downloads every model |

A test failure warns; it does not undo the installation.

`environment.yml` installs from conda-forge:

| group | packages |
|---|---|
| NNPs | `pytorch>=2.10`, `torchani` |
| scientific stack | `numpy`, `scipy`, `pandas`, `scikit-learn`, `psutil`, `pyyaml`, `matplotlib`, `seaborn` |
| chemistry | `ase`, `openbabel`, `rdkit`, `biopython`, `mdtraj`, `openeye-toolkits` |
| MM / MD | `openmm`, `openmm-torch`, `openmm-ml`, `openmmforcefields`, `openff-toolkit`, `parmed`, `ambertools` |
| notebooks | `ipython`, `jupyterlab`, `nglview` |

It also installs from pip:

| package | why |
|---|---|
| `aimnet` | runs the AIMNet2 `.pt` models (needs PyTorch ≥ 2.10) |
| `mace-torch` | runs the MACE models (≥ 0.3.14 for MACE-OMOL-0) |
| `molecule-slide-generator` | molecule grids |
| `-e .` | PergamoNN itself, which provides the `pergamonn` command |

If the solve fails on your platform, comment out the heaviest or least portable packages
first: `ambertools`, `openmm-ml`, `openmm-torch`, `openeye-toolkits`. The calculations
described in this documentation and the test suites do not need them.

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

Two options use the OpenEye toolkits:

- `rotor_source: openeye` in `--calc opt`
- `conformer_engine: omega` in `--calc lcse`

They need a licence:

```bash
export OE_LICENSE=/path/to/oe_license.txt      # e.g. in ~/.zshrc or ~/.bashrc
```

Without a licence, only these two options fail, with a message when the settings are read.
Everything else uses RDKit.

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
