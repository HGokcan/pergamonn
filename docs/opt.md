# Optimization: `--calc opt`

`--calc opt` optimizes the geometry of every molecule of the input files, all molecules
together in one batch. There are two kinds:

| kind | settings | what is optimized |
|---|---|---|
| **local (full) optimization** | `restrain: False` (default) | every atom, to the nearest minimum |
| **restrained optimization** | `restrain: True` | everything except the restrained coordinates, which stay at their **input** values |

What a restrained optimization can hold (one kind per run):

| restraint | key | atoms per coordinate |
|---|---|---|
| selected dihedrals | `restrain_dih: [[i, j, k, l], ...]` | 4 |
| selected angles | `restrain_angle: [[i, j, k], ...]` | 3 |
| selected bonds | `restrain_bond: [[i, j], ...]` | 2 |
| all rotatable heavy-atom torsions | none of the three keys | found by RDKit (`rotor_source: rdkit`) or OpenEye (`rotor_source: openeye`) |

Atom indices are **0-based**, in the order of the atoms in the SDF file, and the same
indices are used for every molecule of the run. Conventions are those of ASE:

| coordinate | convention |
|---|---|
| dihedral | IUPAC sign, reported in [0, 360) degrees |
| angle | [0, 180] degrees |
| bond | Å |

## Examples

Local optimization of every SDF file of a folder with one AIMNet2 member:

```yaml
inp_dir: input_files
model_name: aimnet2-2025
ensemble: False
model_no: 0
out_dir: local_opt
logfile: local_opt.log
```

The C1–O2 bond of ethanol held at its input length:

```yaml
in_sdf: ethanol.sdf
restrain: True
restrain_bond: [[1, 2]]
out_dir: bond_restrained
```

All rotatable torsions held, in implicit water, with the ASE engine:

```yaml
in_sdf: ligands.sdf
Egas: False
Esol: True                   # the AIMNet2 CPCM model
restrain: True               # no restrain_* key: all rotatable heavy-atom torsions
restrain_engine: ase
out_dir: torsions_held
```

## How the optimization works

### The batched optimizer (default)

All molecules are optimized at once with FIRE (Bitzek et al., *PRL* 97, 170201 (2006), as in
ASE), with one optimizer state per molecule.

- **Padding.** Molecules of different sizes are padded. Padded atoms get zero force and do
    not count in the convergence criteria.
- **Convergence**, per molecule: the largest atomic force ≤ `fmax` **and** the RMS of the
    atomic force norms ≤ `frms` (eV/Å).
- **Step limit.** At most `max_iter` × `opt_steps` steps, with progress reported every
    `opt_steps` steps. A molecule that does not converge keeps its last structure and energy,
    with `Converged_<label>: false`.

**Restraints in the batched optimizer.**

- **Restraint energy.** Each restrained coordinate *q* with target *q₀* adds
    E = ½ k (q − q₀ + s)².
- **Augmented-Lagrangian rounds.** The shift *s* is updated between optimization rounds
    (s ← s + (q − q₀), the method of multipliers).

    - When a molecule has converged and a coordinate is further than the tolerance from its
        target, the shift is updated and the molecule is optimized again.
    - This repeats for up to `restrain_max_rounds` rounds.
    - The coordinate therefore ends at its target although k stays moderate.

- **Exact projection.** Molecules whose rounds stall are finished with an exact constraint
    projection (SHAKE-like correction of the positions, and FIRE on the projected forces), as
    ASE `FixInternals` does. An example of stalling rounds is two torsions about the same bond.
- **Final deviation**, at most `restrain_tol_deg` (angles, dihedrals) or `restrain_tol_bond`
    (bonds). It is reported per molecule.
- **Reported energies** are the potential's energies, without the restraint energy.

### The ASE engine

`restrain_engine: ase`, for restrained optimization only:

- **Optimizer.** ASE `LBFGS` or `BFGS` (`ase_optimizer`) with exact `FixInternals`
    constraints (tolerance `epsilon`), one molecule at a time, on the CPU. The convergence
    criterion is `fmax`.

    - `ase_optimizer: lbfgs` (default) is the limited-memory variant: cheap per step and the
      usual choice for a drug-like molecule.
    - `ase_optimizer: bfgs` uses the full Hessian: more memory and more work per step (it
      grows with the atom count squared), but often fewer steps on a small, stiff system.
    - The setting is read by the local and the restrained ASE paths alike. It does not touch
      the batched engines, which use FIRE.
- **Model.** The same model through an ASE calculator, so the results can be compared with
    the batched engine (the test suite does this).
- **Limitations.**

    - AIMNet2 / MACE closed-shell models only (`model: aimnet`).
    - Results are matched by molecule title, so titles must be unique.
    - `keep_aselogs: True` keeps ASE's optimizer logs.

The batched engine is much faster for many molecules and is the default.

## Models

An optimization uses **one** potential energy surface per model:

| settings | potential |
|---|---|
| `Egas: True` (default), `ensemble: True` | the gas ensemble of `model_name` (mean of the 4 members) |
| `ensemble: False, model_no: n` | member *n* of the gas model |
| `do_qbc: True` | each of the 4 members optimizes the molecules separately; `E_std` is the spread of the 4 minimum energies |
| `Egas: False` / `Esol: True` | the CPCM model `b973c_cpcm` (water) |
| `model_name: aimnet2-pd` | AIMNet2-Pd, CPCM(THF) |
| `model: ani` | the ANI-2x ensemble (gas phase) |

Rules:

- `Egas` and `Esol` cannot both be `True`.
- With `Esol`, `do_qbc` is switched off and the CPCM model is always the ensemble (warnings).
- `single_model` from old YAMLs is accepted but ignored: the choice follows `ensemble` and
    `do_qbc`.
- Molecules that fail a model check (elements, charge, multiplicity) are not optimized with
    that model ([Models](models.md#checks-applied-by-every-model)).

## Cross-checks against aimnetcentral and mace-torch

The test suite checks the optimizations against the packages that own the models, so a mistake
in PergamoNN's wrappers or optimizer shows up as a disagreement:
`test/local_optimization/cross_check_opt.py` takes the structure each run converged to and
recomputes its energy with aimnetcentral's `AIMNet2Calculator` (for `aimnet2-2025:0`) or
mace-torch's `MACECalculator` (for `mace-off24`) — a single point on a fixed geometry, so it
has to agree to 2·10⁻⁶ hartree — and then optimizes the same input again with the package's own
calculator and ASE LBFGS to the same `fmax`, which has to reach the same minimum (within
0.1 kcal/mol and 0.1 Å heavy-atom RMSD, the tolerances used for batched vs ASE). See
[Tests](tests.md).

## Settings

| key | meaning | default |
|---|---|---|
| `in_sdf`, `inp_path`, `inp_dir`, `out_path`, `out_dir`, `logfile` | input and paths ([Running PergamoNN](usage.md#paths)) | |
| `pickle_out` | file name | `pergamonn_optimization_results.pkl` |
| `overwrite_pickle` | rewrite the results pickle instead of merging | `False` |
| `model`, `model_name`, `ensemble`, `model_no`, `do_qbc`, `Egas`, `Esol` | the potential (above) | `aimnet`, `aimnet2-2025`, `True`, `0`, `False`, `True`, `False` |
| `fmax` | convergence: largest atomic force (eV/Å) | `0.003` |
| `frms` | convergence: RMS of the atomic forces (eV/Å) | `0.002` |
| `max_iter` | number of rounds of `opt_steps` steps | `100` |
| `opt_steps` | steps per round (progress report interval) | `50` |
| `restrain` | restrained optimization | `False` |
| `restrain_dih` / `restrain_angle` / `restrain_bond` | the coordinates to hold (one kind) | all rotatable torsions |
| `restrain_engine` | `batched` or `ase` | `batched` |
| `rotor_source` | torsion detection for "all torsions": `rdkit` or `openeye` | `rdkit` |
| `restrain_k_dih`, `restrain_k_angle` | restraint force constants (eV/rad²) | `20`, `50` |
| `restrain_k_bond` | restraint force constant (eV/Å²) | `50` |
| `restrain_tol_deg` | tolerance of angles and dihedrals (degrees) | `0.01` |
| `restrain_tol_bond` | tolerance of bonds (Å) | `1e-4` |
| `restrain_max_rounds` | augmented-Lagrangian rounds | `20` |
| `epsilon` | ASE `FixInternals` tolerance | `1e-7` |
| `ase_optimizer` | `engine: ase`: `lbfgs` or `bfgs` | `lbfgs` |
| `gas_d3_range` | `full` (the whole D3 sum) or `default` (aimnet's 15 Å cutoff) | `full` |
| `gas_smoothing_fraction` | width of the D3 taper, as a fraction of the cutoff | `0.0` |
| `gas_lr_coulomb` | long-range Coulomb: `simple`, `dsf`, `ewald` or `pme` | `simple` |
| `keep_aselogs` | keep the ASE optimizer logs | `False` |
| `check_structures` | check every optimized structure for broken / new bonds | `True` |
| `mult` | spin multiplicity of every molecule | from each molecule |
| `device`, `gpuid`, `batchsize_atoms` | [Running PergamoNN](usage.md#device-and-batch-size) | |

The three `gas_*` keys set the long-range terms of the `.pt` models (dispersion and Coulomb); the defaults ask for the whole D3 sum and need not be given. See [Models](models.md#long-range-terms-dispersion-and-coulomb).

`pes`, `scan_step`, `scan_min_val` and `scan_max_val` belong to `--calc pes` and are ignored
here, with a warning.

**All rotatable torsions** are found with the SMARTS `[!D1&!$(*#*)]-&!@[!D1&!$(*#*)]`
(single, non-ring bonds between non-terminal atoms that are not in a triple bond). For every
such bond, the dihedrals over its heavy-atom neighbours are held, without duplicates from
symmetric terminal groups or from rings. A molecule without any (ethanol, for instance) is
simply optimized fully.

## Outputs

All outputs are written to the output folder.

**The results pickle**: `{input file stem: {molecule: {key: value}}}`.

```text
results
├── '3nitrotyrosine'                            input file stem
│   └── '235719'                                molecule title
│       ├── 'E_<label>_hartrees'                energy after the optimization
│       ├── 'Converged_<label>'                 True / False
│       ├── 'fmax_<label>_eV_per_A'
│       ├── 'valid_structure_<label>'
│       ├── 'constrained_bond' / '_ang' / '_dih'          (restrained runs)
│       ├── 'constrained_bond_values' / ...               their targets
│       └── 'restraint_max_dev_<label>_A' / '_deg'
└── 'timings'                                   the run itself (reserved key)
```

Per model `<label>` (e.g. `aimnet2_2025_gas`, `aimnet2_2025_gas_0`, `b973c_cpcm`):

| key | meaning |
|---|---|
| `E_<label>_hartrees` | energy of the optimized structure |
| `Converged_<label>` | `True` / `False` |
| `fmax_<label>_eV_per_A` | largest final atomic force |
| `E_std_hartrees`, `E_std_kcal` | QBC spread of the 4 minimum energies (`do_qbc`) |
| `constrained_dih` / `constrained_ang` / `constrained_bond` | the restrained index lists |
| `constrained_*_values` | their target (input) values |
| `restraint_max_dev_<label>_deg` / `_A` | largest final deviation from a target; `None` when the molecule had nothing to hold (`restrain_tors: all` on a molecule without a rotatable bond) |
| `valid_structure_<label>` | `False` if a bond broke or formed (`check_structures`) |
| `multiplicity` | for multiplicity > 1 |
| `error_<label>` | why the molecule failed with that model |

Example (ethanol, C1–O2 held, member 0):

```python
{'E_aimnet2_2025_gas_0_hartrees': -154.97213, 'Converged_aimnet2_2025_gas_0': True,
  'fmax_aimnet2_2025_gas_0_eV_per_A': 0.00256, 'constrained_bond_values': [1.43106],
  'constrained_bond': [[1, 2]], 'restraint_max_dev_aimnet2_2025_gas_0_A': 6.5e-05,
  'valid_structure_aimnet2_2025_gas_0': True}
```

**The optimized structures**, in the output folder: `<stem>_local_min<suffix>.sdf` or
`<stem>_restrained_min<suffix>.sdf`.

- `<suffix>` is empty for an ensemble and `_n` for member *n*; with QBC there is one file
  per member.
- SD properties: `E_hartree`, `fmax_eV_per_A`, `Converged` and `error`.
- Every input molecule is written, converged or not.

The energies of a molecule that failed are `None`, with the reason in `error_<label>`. An
empty `constrained_*` list (`[]`) means the molecule had no coordinate of that kind to hold.

### The file itself

The results file is a pickle of plain python objects only — dicts, lists, floats, ints,
strings, bools and `None` — so it is read back anywhere, without PergamoNN, numpy or RDKit:

```python
import pickle

with open('opt_out/pergamonn_optimization_results.pkl', 'rb') as fh:
    results = pickle.load(fh)
```

Beside the input blocks the file has one reserved key, `timings`, with the stages and parts of
the run and the machine it ran on ([Timings](usage.md#timings)). Everything else at the top
level is an input file stem, so a reader that walks the results skips that one key:

```python
inputs = {k: v for k, v in results.items() if k != 'timings'}
```

A rerun merges into the file: the blocks of the input files it computed are replaced, the
others are kept, and `timings` describes the last run. `overwrite_pickle: True` rewrites the
file instead.

