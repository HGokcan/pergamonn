# Installation

PergamoNN is installed in one conda environment that holds every dependency, with PergamoNN
itself installed in editable mode as the `pergamonn` command.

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

`pip install -e .` (run by `environment.yml`) installs the package from `pyproject.toml`.

- It provides the command `pergamonn`, the same as `python pergamonn.py`.
- The packages it installs are `pergamonn_mlip`, `pergamonn_opt_tools`, `pergamonn_lcse` and
    `pergamonn_utilities`.
- *Editable* means the code, `mlip_models/registry.yaml` and the downloaded model files stay
    in the PergamoNN folder. Changes to the code take effect without reinstalling.

To install into an existing environment instead:

```bash
pip install -e /path/to/pergamonn
```

The scientific dependencies are deliberately not listed in `pyproject.toml`, so pip never
replaces the conda builds of PyTorch, RDKit or OpenBabel.

## Model files

Model files are **not** part of the repository.

- The first run that uses a model downloads its files into `mlip_models/<family>/`
    (`mlip_models/aimnet2/`, `mlip_models/mace/`).
- Each file is checked against the sha256 checksum (and size) in `mlip_models/registry.yaml`.
- A file that does not match is never used. The run stops with an error; delete the file and
    it is downloaded again.

To keep the model files somewhere else, for example on a shared disk:

```bash
export PERGAMONN_MLIP_DIR=/shared/mlip_models
```

The folder in use is printed as `model folder` in the settings block of every log. The
download hosts are `storage.googleapis.com` (AIMNet2), `github.com` and
`raw.githubusercontent.com` (AIMNet2-CPCM, MACE).

To download everything in advance, run the model test suite once: `pergamonn --test
mlip_models`.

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
pergamonn --test --quick      # every test suite without the slow tests
```

See [Tests](tests.md).
