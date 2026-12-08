# Models

Every machine-learned interatomic potential PergamoNN can use is listed in one file,
`mlip_models/registry.yaml` (*the registry*). A model is selected in the YAML by its
registry name; its files are downloaded and checked on first use.

## Available models

| name (`model_name`) | method / training level | phase | members | elements | licence |
|---|---|---|---|---|---|
| `aimnet2-2025` **(default)** | AIMNet2 2025, B97-3c (+D3) | gas | 4 `.pt` | read from the model file | see AIMNet2 |
| `b973c` | AIMNet2 2024, B97-3c (+D3) | gas | 4 `.pt` | read from the model file | see AIMNet2 |
| `wb97m` | AIMNet2 2024, ωB97M-D3 | gas | 4 `.pt` | read from the model file | see AIMNet2 |
| `aimnet2-nse` | AIMNet2-NSE, ωB97M-D3, **open-shell** | gas | 4 `.pt` | read from the model file | see AIMNet2 |
| `b973c_cpcm` | AIMNet2-CPCM, B97-3c/CPCM(**water**) | CPCM | 1 `.jpt` (an ensemble of 4 inside) | H B C N O F Si P S Cl As Se Br I | see AIMNet2 |
| `aimnet2-pd` | AIMNet2-Pd, B97-3c/CPCM(**THF**), Pd organometallics | CPCM | 4 `.pt` | H B C N O F Si P S Cl Se Br Pd I (no As) | see AIMNet2 |
| `mace-off24` | MACE-OFF24 medium, ωB97M-D3(BJ)/def2-TZVPPD (SPICE) | gas | 1 `.model` | H C N O F P S Cl Br I; **neutral only** | **ASL** |
| `mace-omol-0` | MACE-OMOL-0 extra-large, ωB97M-V/def2-TZVPD (OMol25), charge and spin | gas | 1 `.model` | 83 elements | **ASL** |
| `ani2x` (`model: ani`) | ANI-2x, ωB97X/6-31G(d) | gas | built into torchani | H C N O F S Cl | MIT (torchani) |

Aliases are accepted for `model_name`, for example `aimnet2_2025`, `2025`, `aimnet2-b973c`,
`aimnet2-wb97m`, `nse`, `pd`, `mace_off24`, `mace-omol`. The full list is in the registry.
The log always prints the canonical name, the description and the files used.

**Engines.**

| engine | used for | how it runs |
|---|---|---|
| `aimnet2_pt` | AIMNet2 `.pt` models | through the `aimnet` package (`AIMNet2Calculator`); Coulomb and DFT-D3 are added as the file's metadata asks. Each batch is sent as a flat list of the real atoms (no padding) |
| `aimnet2_jpt` | the CPCM model | TorchScript; Coulomb and D3 are inside the file |
| `mace` | MACE models | `mace-torch`; the neighbour graph (model cutoff) is built from the batch in float64 |
| `ani` | ANI-2x | `torchani` |

## Selecting a model in the YAML

| key | meaning | default |
|---|---|---|
| `model` | `aimnet` (every registry model: AIMNet2 and MACE) or `ani` (ANI-2x) | `aimnet` |
| `model_name` | the registry name or an alias | `aimnet2-2025` |
| `ensemble` | `True`: the ensemble (mean of the members); `False`: member `model_no` alone | `True` |
| `model_no` | the member used with `ensemble: False` (0–3) | `0` |
| `Egas` / `Esol` | gas-phase model / CPCM model (see each calculation type) | `True` / `False` |
| `do_qbc` | query by committee: the 4 members separately, and their spread | `False` |

### Ensembles and members

The AIMNet2 gas models and AIMNet2-Pd have four members, trained independently.

- **The ensemble** (`ensemble: True`) is the mean of the four members: energy, forces and
    atomic charges.
- **One member alone** is `name:n` in the logs, e.g. `aimnet2-2025:0`, and its result keys
    carry the member number (`E_aimnet2_2025_gas_0_hartrees`), so a single-member result is
    never mistaken for an ensemble one. In the YAML it is `ensemble: False, model_no: n`. A
    member is about four times faster than the ensemble.
- **QBC** (`do_qbc: True`) evaluates the four members separately.

    - The standard deviation of their energies is the QBC uncertainty.
    - With QBC, `--calc instant` evaluates each member once and computes the ensemble as their
        mean (no second evaluation).

- **Single-model files.** MACE models and the CPCM `.jpt` file have no separate members:
    `ensemble: False` and `do_qbc` are refused for them.

### Gas phase and implicit solvent (CPCM)

- **Gas models with a solvent.** A gas model (`aimnet2-2025`, `b973c`, `wb97m`,
    `aimnet2-nse`, MACE) is paired with the CPCM model `b973c_cpcm` (water). It is used for
    `Esol: True`, which also gives the solvation energy in `--calc instant`.
- **A CPCM model as `model_name`.** `model_name: aimnet2-pd` is a CPCM model itself (THF).
    It is then the only potential of the run:

    - `Esol` is switched on and `Egas` off;
    - `do_qbc` and `compute_solvation` are not available, since there is no gas-phase Pd model.

- **Logs.** Every log states the solvent in its settings block:
    `solvent : water (CPCM)`, `THF (CPCM)` or `none (gas phase)`.
- **Mixed levels of theory.** A solvation energy from a gas model at another level than the
    CPCM model mixes two methods, and gets a warning: `wb97m` or MACE against B97-3c/CPCM.
    Use `b973c` or `aimnet2-2025` (both B97-3c) for E(CPCM) − E(gas).

### Which model where

| model | `instant` | `opt` | `pes` | `lcse` |
|---|---|---|---|---|
| AIMNet2 gas models | ✓ (gas, QBC, solvation) | ✓ | ✓ | — |
| `aimnet2-nse` | ✓ | ✓ (batched engine) | ✓ | — |
| `b973c_cpcm` | ✓ (`Esol`) | ✓ (`Esol`) | ✓ (`Esol`) | ✓ (always) |
| `aimnet2-pd` | ✓ | ✓ | ✓ | — |
| MACE | ✓ (no atomic charges) | ✓ | ✓ | — |
| ANI-2x | ✓ (gas only) | ✓ (gas ensemble only) | ✓ | — |

`--calc lcse` always uses the AIMNet2 CPCM model (see [LCSE](lcse.md)).
`restrain_engine: ase` (restrained optimization) is closed-shell only.

## Checks applied by every model

Before a model computes anything, every molecule is checked against it. A molecule that
fails a check is left out of that model only:

- the log names it (`@ WARNING: <molecule>: ...`);
- the results keep it, with an `error_<label>` field (or `errors` in LCSE) stating the reason.

If **no** molecule of an input file can be computed with a model, the run stops with
`@ ERROR`.

| check | rule |
|---|---|
| **elements** | every element must be supported by the model: the `.pt` models report their own element list; the others are in the registry. The error names the unsupported elements |
| **charge** | models marked `charged: false` (MACE-OFF24) refuse charged molecules (`charge -2, but model mace-off24 is for neutral molecules only`) |
| **multiplicity** | the multiplicity must fit the electron count (odd number of electrons ↔ even multiplicity). Closed-shell models (all except `aimnet2-nse` and `mace-omol-0`) refuse multiplicity > 1, naming the open-shell models |

The ASE calculator used by `restrain_engine: ase` applies the same checks.

## Spin multiplicity

Only the open-shell models use the spin multiplicity: `aimnet2-nse` and `mace-omol-0`. For
every molecule it is taken from the first of:

1. the SD property `multiplicity` of the molecule (also `mult` or `spin_multiplicity`);
2. an `M  RAD` line: the radical electrons in the structure + 1;
3. the YAML key `mult`, one value for every molecule;
4. 1.

So the file decides whenever it says anything, and `mult` applies only to the molecules whose
file states neither form. A closed-shell molecule with none of these is a singlet. For XYZ and
SMILES input the sources are different again — see [Input files](inputs.md). For molecules with
multiplicity > 1 the results get a `multiplicity` field. LCSE refuses radicals: the CPCM model
is closed-shell.

## Long-range terms: dispersion and Coulomb

An AIMNet2 `.pt` file holds neither the dispersion nor the long-range Coulomb energy: the
`AIMNet2Calculator` of the `aimnet` package adds them from the model metadata when the model is
evaluated. Its own defaults cut DFT-D3 off at 15 Å, tapered from 12 Å
(`smoothing_fraction: 0.2`), and use `simple` long-range Coulomb (every pair) for systems
without a periodic cell.

A 15 Å cutoff is wide for a small molecule and narrow for a protein pocket, and it does not
cancel in an interaction energy: `E(PL) − E(P) − E(L)` is a difference of three systems whose
atoms sit at different distances, so each one discards a different part of the dispersion tail.
PergamoNN therefore asks for the **whole D3 sum** by default, and three keys control it:

| key | values | default | meaning |
|---|---|---|---|
| `gas_d3_range` | `full` / `default` | `full` | `full`: the whole sum, no cutoff (cutoff 10⁶ Å). `default`: aimnet's 15 Å cutoff |
| `gas_smoothing_fraction` | 0 ≤ *f* < 1 | `0.0` | width of the taper as a fraction of the cutoff: the taper runs from `cutoff × (1 − f)` to the cutoff. `0.0`: no taper |
| `gas_lr_coulomb` | `simple` / `dsf` / `ewald` / `pme` | `simple` | long-range Coulomb method. `simple` is every pair, which is what a molecule or a pocket needs; the others are for periodic systems |

Notes:

- The keys exist in `--calc opt`, `--calc instant`, `--calc pes` and `--calc binding`, and the
    settings block of the log shows the result as a `D3 / Coulomb` (binding: `gas D3 / Coulomb`)
    line. Nothing has to be given: the defaults above are what runs.
- They apply to the **`.pt` models** (registry engine `aimnet2_pt`). A `.jpt` model
    (AIMNet2-CPCM) carries its long-range terms inside the TorchScript, and ANI-2x has none, so
    for those the settings cannot be applied: they are ignored, with a warning if they were
    given as something other than the default. `--calc lcse` always uses the CPCM model, so it
    accepts the keys and reports them as ignored.
- `gas_d3_range: default` with `gas_smoothing_fraction: 0.2` reproduces aimnet's own
    behaviour exactly.
- **Absolute energies depend on this.** Dispersion is attractive, so the full sum lowers every
    total energy, and by a different amount for each system; results from runs with different
    `gas_d3_range` are comparable in neither absolute nor interaction energies.
- Cost: D3 without a cutoff is an all-pairs two-body sum, cheap next to a model evaluation.
    The `TIMINGS` section of the log shows what it costs in practice.

## Model files, downloads and checksums

- **Where the files are.** A file is looked for in `$PERGAMONN_MLIP_DIR` first when that is
    set, then in `mlip_models/<family>/` of the installed package; the first copy found is
    used, and a missing one is downloaded to the first of those folders. Every log records
    which folder each model came from. See
    [Installation: model files](installation.md#model-files).
- **Download on first use.** A missing file is downloaded from the URL in the registry.
- **Checksums.** Every file is checked once per run against its sha256 (and size). A
    mismatch is an error, and the file is never used.
- **URLs.** They point to the releases of the model authors:

    - AIMNet2 `.pt` files: the aimnetcentral model store (`storage.googleapis.com`);
    - AIMNet2-CPCM: the `ligand-strain-aimnet2` repository, pinned to one commit;
    - MACE models: `ACEsuit/mace-off` and the `mace-foundations` releases.

## Numerical notes

- **Absolute energies.** MACE total energies include fitted atomic reference energies and are
    not comparable with AIMNet2 absolute energies; relative energies are.
- **Rounding of the CPCM model.** The CPCM `.jpt` model returns float32 total energies, so
    its energies are rounded to about 0.002 eV (half a float32 step at these magnitudes). The
    `.pt` models and MACE (float64) are not affected.
- **ANI-2x precision.** ANI-2x sums its energies in float32.

## Licences and citations

Using a model means accepting its licence. Citing the models used is the user's
responsibility.

**MACE models: Academic Software License (ASL).** MACE-OFF24 and MACE-OMOL-0 are for
academic, non-commercial use only (<https://github.com/gabor1/ASL>). Every run that uses
one prints this block in the log and on the terminal, right after the settings:

```
=================================================================================
WARNING: YOU ARE USING A MACE POTENTIAL WITH AN ACADEMIC SOFTWARE LICENSE (ASL)
  model   : mace-off24 (MACE-OFF24 medium)
  license : Academic Software License, https://github.com/gabor1/ASL
  By using this model you accept the terms of the license. It may be used for academic,
  non-commercial research only. PLEASE MAKE SURE YOUR USE IS NON-COMMERCIAL.
=================================================================================
```

**References.**

- **MACE architecture.** I. Batatia, D. P. Kovács, G. N. C. Simm, C. Ortner, G. Csányi,
    *MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force
    Fields*, NeurIPS 2022, arXiv:2206.07697.
- **MACE-OFF.** D. P. Kovács et al., *MACE-OFF: Short-Range Transferable Machine Learning
    Force Fields for Organic Molecules*, arXiv:2312.15211.
- **MACE-OMOL-0.**

    - the MACE-OMOL release (`ACEsuit/mace-foundations`, release `mace_omol_0`);
    - the OMol25 data set: D. S. Levine et al., *The Open Molecules 2025 (OMol25) Dataset,
        Evaluations, and Models*, arXiv:2505.08762.

- **AIMNet2, AIMNet2-NSE, AIMNet2-Pd, AIMNet2-CPCM.** See the model repositories,
    <https://github.com/isayevlab/aimnetcentral> and
    <https://github.com/isayevlab/ligand-strain-aimnet2>, for the papers to cite and the
    licences.
- **ANI-2x.** C. Devereux et al., *Extending the Applicability of the ANI Deep Learning
    Molecular Potential to Sulfur and Halogens*, J. Chem. Theory Comput. 2020, 16, 4192.

## Using a model from Python

Every model has the same interface:

```python
import torch
from pergamonn.mlip.engrad import load_engrad_fn

fn = load_engrad_fn('aimnet2-2025', 'cpu')     # or 'aimnet2-2025:0', 'b973c_cpcm', 'mace-off24', 'ani2x'
E, F, q = fn(coord, numbers, charge)           # mult=... for open-shell models
```

| argument / result | shape and units |
|---|---|
| `coord` | (B, N, 3), Å |
| `numbers` | (B, N) atomic numbers; padding 0 (AIMNet2, MACE) or −1 (ANI) |
| `charge` | (B,) total charges |
| `mult` | optional (B,) multiplicities, for the open-shell models |
| `E` | energy, eV, float64 |
| `F` | forces, eV/Å |
| `q` | atomic charges, e (zeros for ANI and MACE) |

Other parts of the API:

- `pergamonn.mlip.engrad.EnGradASE` wraps any model as an ASE calculator.
- `pergamonn.mlip.registry` resolves names (`resolve`, `describe`, `n_members`) and manages
    the files (`ensure_files`).

## Adding a model

A new model of an existing engine needs only a registry entry, with:

- `description`, `engine`, `phase` (`gas` or `cpcm`, with `solvent:`), `level` and `label`;
- `members`, each with `file`, `url` and `sha256` (and optionally `size`);
- optionally `aliases`, `elements`, `charged: false`, `open_shell: true` and `license: ASL`.

The `label` is used in the result keys (`E_<label>_gas_hartrees`). A new kind of model needs a
wrapper with the interface above in `pergamonn/mlip/` (as `engrad_mace.py` for MACE).
