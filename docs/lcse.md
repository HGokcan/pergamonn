# Ligand strain: `--calc lcse`

`--calc lcse` computes the **ligand conformational strain energy** (LCSE) of bound ligand
poses, for example ligands extracted from protein–ligand crystal structures or docking:

**LCSE = E(bound) − E(reference)**

| `lcse_type` | reference | reported as |
|---|---|---|
| `local` | the nearest minimum: a full, unrestrained minimization of the bound pose. No conformer search | `lcse_local_*` |
| `global` (default) | the global minimum of a conformer search; the local LCSE is reported as well | `lcse_global_*` and `lcse_local_*` |

The local LCSE is the strain to use in binding energy calculations. The global LCSE is the
full conformational penalty of the bound pose.

LCSE is always computed with the **AIMNet2 CPCM ensemble** (B97-3c/CPCM(water),
`b973c_cpcm`). Ligand strain should be computed in implicit solvent, so gas-phase models are
never used here.

- `Egas`, `Esol`, `ensemble`, `do_qbc`, `model_no` and `model: ani` are ignored, with a
    warning.
- For strain energies in the gas phase, see Auto3D (<https://github.com/isayevlab/Auto3D_pkg>).

## Example

```yaml
in_sdf: ligands.sdf
model_name: b973c            # the AIMNet2 CPCM ensemble (water)
lcse_type: global
conformer_engine: rdkit
nconf_max: 1000
keep_conformers: False
savedir: lcse_run
logfile: lcse_run.log
```

## How it is computed

### The bound energy

The input (bound) pose is optimized with **all rotatable heavy-atom torsions held** at
their input values, all at once.

- The torsions are detected as in [`--calc opt`](opt.md#settings).
- Bonds, angles and the hydrogen torsions (OH, NH, CH₃) relax.
- The torsions are held exactly by the batched optimizer, to `restrain_tol_deg`.
- The structure is converged to the tight stage-2 criteria (`fmax_2` / `frms_2`).

### The local minimum

A full minimization of the bound pose, to the same stage-2 criteria. Its heavy-atom RMSD to
the bound structure is reported.

### The global minimum (`lcse_type: global`)

**1. Unique ligands.** Ligands are grouped by canonical isomeric SMILES: same graph,
protonation state and stereochemistry.

- They are not grouped by InChIKey. The standard InChIKey normalizes mobile hydrogens, so
    different protonation states or tautomers would otherwise share one global minimum.
- Each unique ligand gets one conformer search. Poses of the same ligand share the result
    (`shared_with`).

**2. Conformers.**

- Engine: `conformer_engine: rdkit` (ETKDGv3, default) or `omega` (OpenEye OMEGA, licence
    needed).
- At most `nconf_max` conformers (default 1000), RMS pruning `conformer_rms` (0.3 Å), seed
    `conformer_seed`.
- A conformer is kept only if its bonds and stereochemistry match the bound ligand. It may
    have no broken or new bonds (covalent-radius check), and must have the same canonical
    isomeric SMILES assigned from 3D.

**3. The pool.** The local minima of the bound poses are added to the conformer pool. The
global minimum can therefore never lie above the local minimum: an incomplete search cannot
give a global LCSE smaller than the local one.

**4. Two-stage optimization** of the whole pool, all ligands of a file in one batch:

| | stage 1 (all conformers) | stage 2 (survivors) |
|---|---|---|
| convergence `fmax` / `frms` (eV/Å) | `fmax_1` / `frms_1` = 0.003 / 0.002 | `fmax_2` / `frms_2` = 0.0003 / 0.0002 |
| early removal when the forces are below (eV/Å) | `pre_fmax_1` / `pre_frms_1` = 0.01 / 0.005 | `pre_fmax_2` / `pre_frms_2` = 0.001 / 0.005 |
| … and the energy is above the lowest conformer of the ligand by (kcal/mol) | `pre_emax_1` = 10 | `pre_emax_2` = 3 |
| window kept for the next stage (kcal/mol) | `emax_1` = 5 | `emax_2` = 2 |
| maximum steps | `max_iter_1` × `opt_steps` = 100 × 50 | `max_iter_2` × `opt_steps` = 200 × 50 |

- **Early removal.** A conformer that is nearly converged but clearly too high to become
    the global minimum is stopped. This saves most of the time with 1000 conformers, and it is
    done per ligand.
- **Why two stages.** Strain is a small difference of two large energies. Both ends of the
    difference (the bound structure and the minima) are converged to 0.0003 eV/Å, so the
    difference is reliable. Doing this only for the low-energy survivors keeps the cost small.
- **The result.** The lowest valid structure after stage 2 is the global minimum.

These defaults are the two-stage protocol of the original LCSE work.

### Checks

- **Ligands.** Every ligand is checked against the CPCM model: elements, and closed shell
    (radicals are refused).
- **Bad entries.** A ligand without hydrogens, or an entry that cannot be read, is kept in
    the results with an error. The other ligands are computed.
- **Negative strain.** A negative LCSE (reference above the bound structure by more than
    0.01 kcal/mol) is reported as an error, since it points to a convergence problem.

## Settings

| key | meaning | default |
|---|---|---|
| `in_sdf` / `inpdir`, `parentdir`, `savedir`, `logfile` | input and paths ([Running PERGAMONN](usage.md)) | |
| `pickle_out` | file name | `pergamonn_lcse_results.pkl` |
| `overwrite_pickle` | rewrite the results pickle instead of merging | `False` |
| `structures_dir` | folder of the output SDFs (in `savedir`) | `lcse_structures` |
| `keep_conformers` | also write all stage-2 conformers | `False` |
| `model` / `model_name` | `aimnet` / `b973c` (the AIMNet2 CPCM ensemble) | `aimnet` / `b973c` |
| `lcse_type` | `global` or `local` | `global` |
| `conformer_engine` | `rdkit` or `omega` | `rdkit` |
| `nconf_max` | maximum number of conformers per unique ligand | `1000` |
| `conformer_rms` | RMS pruning of the conformers (Å) | `0.3` |
| `conformer_seed` | random seed of the conformer generation | `42` |
| `omega_use_gpu` | OMEGA on the GPU | `False` |
| `restrain_tol_deg` | tolerance of the held torsions (degrees) | `0.01` |
| `opt_steps` | steps per round | `50` |
| `fmax_1`, `frms_1`, `pre_fmax_1`, `pre_frms_1`, `pre_emax_1`, `emax_1`, `max_iter_1` | stage 1 (table above) | |
| `fmax_2`, `frms_2`, `pre_fmax_2`, `pre_frms_2`, `pre_emax_2`, `emax_2`, `max_iter_2` | stage 2 (table above) | |
| `device`, `gpuid`, `batchsize_atoms` | [Running PERGAMONN](usage.md#device-and-batch-size) | |

`gas_d3_range`, `gas_smoothing_fraction` and `gas_lr_coulomb` are accepted and
reported as ignored: LCSE always uses the AIMNet2-CPCM model, whose dispersion and
Coulomb terms are inside the model file. See [Models](models.md#long-range-terms-dispersion-and-coulomb).

**YAML files of the original strain code** still run:

- `fmax`, `frms`, `pre_fmax`, `pre_frms`, `pre_emax`, `emax` and `max_iter` are read as the
    stage-1 settings, and `out_json` as `pickle_out`, each with a warning.
- The old folder and workflow keys (`workdir`, `bound_dir`, `global_dir`, `local_dir`,
    `confdir`, `clean_conf`, ...) are ignored.

## Outputs

All outputs are written to `savedir`.

**The results pickle**: `{input file stem: {ligand: {...}}}`.

```text
results
├── 'lig_test'                       input file stem
│   └── 'NTM_2B7N_B_1002'            ligand title
│       ├── 'lcse_type'              'local' | 'global'
│       ├── 'model', 'charge'
│       ├── 'lcse_local_hartrees'    and '_kcal'
│       ├── 'lcse_global_hartrees'   and '_kcal'   (lcse_type: global)
│       ├── 'bound'                  the bound conformation
│       ├── 'local_min'              its local minimum
│       ├── 'global_min'             the global minimum and the conformer search
│       ├── 'properties'             RDKit descriptors of the bound ligand
│       └── 'errors'                 present only when something went wrong
└── 'timings'                        the run itself (reserved key)
```

| key | content |
|---|---|
| `lcse_type`, `model`, `charge` | how it was computed, and the ligand charge |
| `lcse_local_hartrees`, `lcse_local_kcal` | local LCSE |
| `lcse_global_hartrees`, `lcse_global_kcal` | global LCSE (`lcse_type: global`) |
| `bound` | `E_hartrees`, `converged`, `fmax_eV_per_A`, `valid_structure`, `n_torsions_held`, `torsion_max_dev_deg`, `torsions` |
| `local_min` | `E_hartrees`, `converged`, `fmax_eV_per_A`, `valid_structure`, `heavy_atom_rmsd_to_bound_A` |
| `global_min` | `E_hartrees`, `converged`, `fmax_eV_per_A`, `source`, `conformer_engine`, `n_conformers_generated`, `n_conformers_valid`, `n_stage1_converged`, `n_stage1_removed_early`, `n_stage2`, `n_within_emax_2`, `shared_with` |
| `properties` | RDKit descriptors of the bound ligand: `smiles`, `formula`, `inchikey`, `n_heavy`, `n_rotatable`, `aromatic_proportion`, `n_aromatic_rings`, `n_aliphatic_rings`, `n_aliphatic_heterocycles`, `n_aliphatic_carbocycles`, `n_acceptors`, `n_donors`, `n_single_bonds`, `n_double_bonds`, `n_triple_bonds`, `n_aromatic_bonds`, `mol_weight` |
| `errors` | what went wrong, if anything |

**Structures** in `structures_dir`:

- `<stem>_lcse_bound.sdf`, `<stem>_lcse_local_min.sdf` and `<stem>_lcse_global_min.sdf`;
- with `keep_conformers: True`, also `<stem>_lcse_conformers_<n>.sdf` (the stage-2
    conformers of each ligand).

A ligand that failed keeps its block with `errors` and `None` energies, and loses the blocks
that were never computed: a ligand that RDKit could not read has `lcse_type`, `model`, the
`None` strain values and `errors` only. `global_min.shared_with` lists the other ligands of
the file that share that global minimum (same stereochemistry and connectivity), and
`global_min.source` says which ligand's conformer it came from.

### The file itself

The results file is a pickle of plain python objects only — dicts, lists, floats, ints,
strings, bools and `None` — so it is read back anywhere, without PERGAMONN, numpy or RDKit:

```python
import pickle

with open('lcse_out/pergamonn_lcse_results.pkl', 'rb') as fh:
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

