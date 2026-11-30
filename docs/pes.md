# PES scans: `--calc pes`

`--calc pes` computes relaxed potential energy surface (PES) scans. One or two internal
coordinates of the same kind (dihedrals, angles or bonds) are set to a grid of values. At
each grid point everything else is optimized with the scan coordinates held.

| scan | settings |
|---|---|
| 1D dihedral | `restrain_dih: [[6, 7, 8, 2]]` |
| 2D dihedral | `restrain_dih: [[6, 7, 8, 2], [6, 7, 9, 4]]` |
| 1D / 2D angle | `restrain_angle: [[6, 7, 8]]` (or two triples) |
| 1D / 2D bond | `restrain_bond: [[7, 8]]` (or two pairs) |

Atom indices are 0-based, as in `--calc opt`. A scan has 1 or 2 coordinates; 3 or more stop
with `@ ERROR`. Every molecule of the input files is scanned, all grid points of all
molecules together in one batch.

## Example

A 1D scan of a CF₃ rotation in hexafluoroacetone, every 10°:

```yaml
in_sdf: hexafluoroacetone.sdf
model_name: aimnet2-2025
ensemble: False
model_no: 0
restrain_dih: [[6, 7, 8, 2]]
scan_min_val: -180
scan_max_val: 180
scan_step: 10
pes_start: lowest            # default
pes_preopt: mmff             # default
savedir: torsion_scan
logfile: torsion_scan.log
```

A bond scan with a MACE model:

```yaml
in_sdf: hexafluoroacetone.sdf
model_name: mace-off24
restrain_bond: [[7, 8]]
scan_min_val: 1.4
scan_max_val: 1.7
scan_step: 0.05
savedir: bond_scan
```

## The grid

- **Grid keys.** `scan_min_val`, `scan_max_val` and `scan_step` are required. Each is one
    number for all coordinates, or one per coordinate (`scan_min_val: [-180, 0]`). Floats are
    allowed, e.g. 0.05 Å for bonds.
- **Values.** The grid values are min, min + step, … up to max.
- **Full dihedral circles.** A dihedral range of 360° or more keeps one full circle:

    - the repeated end point (180° = −180°) is dropped, and the grid is periodic;
    - −180…180 in 10° steps gives 36 points per dihedral, so 36 × 36 = 1296 points in 2D.

- **2D grids.** A 2D grid is every combination of the two value lists, in row-major order
    (first coordinate outer).
- **Validity.** Angles must be in (0, 180] and bonds > 0. Other values are rejected when the
    settings are read.
- **Density.** 10° gives smooth 2D dihedral maps. 30° (12 × 12 = 144 points) is enough for a
    quick look.

## Every grid point is a restrained optimization

Each grid point uses the batched optimizer of [`--calc opt`](opt.md), with the grid values as
targets. How the scan coordinates are held is set by `pes_constraint`:

| `pes_constraint` | how the scan coordinates are held |
|---|---|
| `exact` (default) | exactly from the first step: SHAKE-like projection, and FIRE on the projected forces. The starts already sit on the grid values, so no penalty rounds are needed. Much faster at strained points (small angles, short bonds) |
| `penalty` | restraint penalties with augmented-Lagrangian rounds, finished with the exact projection if they stall, as in `--calc opt` |

The final deviation from the grid values is about 1e-6° for angles and dihedrals and about
1e-7 Å for bonds (tolerances `restrain_tol_deg`, `restrain_tol_bond`).

## Starting structures: `pes_start`

| `pes_start` | where each grid point starts |
|---|---|
| `independent` | every point starts from the input structure, with the scan coordinates set to the grid values (RDKit). Points can end in different conformers, which shows as jumps in the profile |
| `relaxed` | the point nearest the input values starts from the input. The others follow outward in waves, each from the optimized structure of an already finished neighbour. A classic relaxed scan; path-dependent |
| `lowest` (default) | `independent` first, then up to `pes_max_sweeps` sweeps (see below) |

How a `lowest` sweep works:

- It walks outward from the current lowest point and restarts every point from its lowest
    already-visited neighbour.
- A converged energy lower by more than `pes_improve_tol_kcal` replaces the old one.
- A lower conformer found at one point therefore spreads over the whole grid in one sweep.
- Sweeps stop early when nothing improves.

`lowest` with the MMFF pre-optimization (the defaults) gives the smoothest profiles.

If RDKit cannot set a coordinate (a ring bond, for example), the start keeps its value and
the restraint brings it to the target.

## MMFF pre-optimization: `pes_preopt`

With `pes_preopt: mmff` (default), for each molecule:

1. The input structure is optimized with MMFF94, unconstrained.
2. For each grid point, RDKit sets the scan coordinates to the grid values on that MMFF
      structure. MMFF then relaxes everything else, with the scan coordinates held by stiff
      MMFF restraints.
3. The MLIP restrained optimization starts from that MMFF structure. The energies in the
      outputs come from this step.
4. Restarts from neighbours (`relaxed`, and the `lowest` sweeps) start from MLIP structures
      and skip MMFF.

How to switch it off and check it:

- `pes_preopt: None` (or `null`, `none`, `False`) starts the MLIP directly from the input.
    Leaving the key out means MMFF.
- Molecules without MMFF parameters (some metals, unusual atom types) skip MMFF with a
    warning.
- The `pes_preopt` key and the log record what was used.

## Symmetry breaking: `pes_jitter`

**The problem.** Many input structures are exactly symmetric: methyl or CF₃ groups exactly
staggered, rings exactly flat. This is typical of PubChem 3D, OMEGA and RDKit embedding.

- Such a structure can sit on a saddle point, for example the top of a rotation barrier.
- The force along the motion that would break the symmetry is then exactly zero, so any
    force-following optimizer (FIRE, BFGS, MMFF) can stop there and report "converged".
- Setting an angle or a bond keeps the mirror plane, so in angle and bond scans every point
    can start on the saddle.

**What `pes_jitter` does.** Every start built from the input gets a small random
displacement (normal distribution, σ = `pes_jitter` Å per Cartesian component, default
0.05 Å). The scan coordinates are set afterwards, so they still land exactly on the grid
values.

| `pes_start` | starts that are displaced |
|---|---|
| `independent` | every grid point |
| `lowest` | every grid point in the first pass; sweep restarts are not |
| `relaxed` | only the first point; the broken symmetry carries over to the whole scan |

Properties:

- **Reproducible.** The seed is fixed per molecule and grid point, so runs can be repeated
    and every model of a run gets the same starts.
- **Cheap.** 0.05 Å (about 3 % of a C–C bond) is relaxed away within the first optimizer
    steps. It is far smaller than the distance between conformers, so a normal input lands in
    the same minimum as without it.
- **Recorded** as `pes_jitter_A` in the results.
- **Size.** Values above 0.3 Å give a warning; 0.01–0.1 Å is enough.
- **When to switch it off** (`pes_jitter: 0`): only to reproduce a run made without it, or
    when a symmetric stationary point must be kept.

## Models

As in [`--calc opt`](opt.md#models), the potential can be:

- the gas ensemble of `model_name`;
- one member (`ensemble: False, model_no`);
- the 4 members with `do_qbc`, which adds the spread of their energies per point;
- the CPCM model (`Esol: True`) or `aimnet2-pd`;
- a MACE model;
- ANI-2x (`model: ani`).

The element, charge and multiplicity checks are applied before the scan starts. Only the
batched optimizer is used (`restrain_engine: ase` is an error).

## Settings

| key | meaning | default |
|---|---|---|
| `restrain_dih` / `restrain_angle` / `restrain_bond` | the 1 or 2 scan coordinates | required |
| `scan_min_val`, `scan_max_val`, `scan_step` | the grid, per coordinate or for all | required |
| `pes_start` | `independent`, `relaxed` or `lowest` | `lowest` |
| `pes_max_sweeps` | sweeps of `lowest` | `3` |
| `pes_improve_tol_kcal` | energy gain that counts as an improvement (kcal/mol) | `0.01` |
| `pes_preopt` | `mmff` or `None` | `mmff` |
| `pes_jitter` | random displacement of the starts (Å); `0` = off | `0.05` |
| `pes_constraint` | `exact` or `penalty` | `exact` |
| `pes_plot` | write PNG plots (needs matplotlib) | `True` |
| `pickle_out` | file name | `pergamonn_pes_results.pkl` |
| `min_dir` | folder of the structures and plots (in `savedir`) | `pes_structures` |
| model, convergence, restraint and path keys | as in [`--calc opt`](opt.md#settings) (`fmax`, `frms`, `max_iter`, `opt_steps`, `restrain_k_*`, `restrain_tol_*`, `restrain_max_rounds`, `check_structures`, `mult`, `device`, ...) | |

Other keys and their effect:

- `restrain` and `pes` are always on; `False` is ignored with a warning.
- `rotor_source`, `epsilon` and `keep_aselogs` have no meaning for a scan and are ignored
    with a warning.
- `gas_d3_range` (default `full`), `gas_smoothing_fraction` (default `0.0`) and
    `gas_lr_coulomb` (default `simple`) set the long-range terms of the `.pt` models,
    as in `--calc opt`. See [Models](models.md#long-range-terms-dispersion-and-coulomb).

## Outputs

**Nothing is dropped.** Every grid point is in the results and in the SDF, in grid order.

- Failed points have `E_hartrees: None`, `Converged: False` and an entry in `errors`.
- Points that converged to a broken structure keep their energy, with
    `valid_structure: false`. An example is an epoxide-like bond forming at small O–C–C angles.

**The results pickle**, one block per input file and molecule:

```text
results
├── 'hexafluoroacetone'                 input file stem
│   └── '12695'                         molecule title
│       ├── 'scan'                      the grid (see below)
│       ├── 'pes_start'                 'lowest' | 'relaxed' | 'independent'
│       ├── 'pes_preopt'                'mmff' | None
│       ├── 'pes_jitter_A'              the jitter used before the first optimization
│       ├── 'start_point'               index of the point the scan started from
│       ├── 'results'
│       │   └── 'aimnet2_2025_gas_0'    one block per model label
│       │       ├── 'E_hartrees'        list, one entry per grid point
│       │       ├── ...                 the arrays below
│       │       ├── 'minimum'           {'point': 16, 'values': [-20.0], 'E_hartrees': ...}
│       │       └── 'structures'        the SDF of this model, relative to savedir
│       └── 'qbc'                       'E_std_hartrees' / 'E_std_kcal' per point (do_qbc)
└── 'timings'                           the run itself (reserved key)
```

The `scan` block:

| key | content |
|---|---|
| `kind` | `dihedral`, `angle` or `bond` |
| `unit` | `deg` for dihedrals and angles, `A` for bonds |
| `indices` | the 0-based atom indices, one list per scanned coordinate |
| `values` | the grid values of each coordinate |
| `periodic` | per coordinate: `True` for a full dihedral circle |
| `shape` | points per coordinate, e.g. `[36]` or `[12, 12]` |
| `order` | `'scan order'` (1D) or `'row-major, first coordinate outer'` (2D) |
| `points` | every grid point as a list of values, in the order of the arrays |

The arrays of `results.<label>`, all of length `len(points)` and in that order:

| key | content |
|---|---|
| `E_hartrees` | energy of each point, `None` if it failed |
| `dE_kcal` | relative to that model's lowest converged point |
| `Converged` | `True` / `False` per point |
| `fmax_eV_per_A` | largest atomic force at each point |
| `restraint_max_dev_deg` / `_A` | how far each point ended from its grid value |
| `start_from` | `None` for the input structure, otherwise the index of the neighbour point the optimization started from |
| `valid_structure` | `False` where a bond broke or formed. Present with `check_structures: True` (the default) |
| `errors` | the reason, for the points that failed. Present only when at least one point failed |

Beside the arrays:

- `minimum`: `{'point': <index>, 'values': [<scan values>], 'E_hartrees': <energy>}`, or
    `None` when no point of that model converged;
- `structures`: the path of that model's SDF, relative to `savedir`.

**Structures**: `min_dir/<stem>_<molecule>_pes<suffix>.sdf`.

- One entry per grid point, with the scan values, `E_hartree`, `dE_kcal`, `Converged` and
    `error` as SD properties.
- `<suffix>` is `_n` for member *n*, empty for an ensemble.

**Plots** (`pes_plot: True`): `min_dir/<stem>_<molecule>_pes*.png`.

- **1D.** Relative energy against the scan value, one line per model. Open markers are
    unconverged points; failed points leave a gap.
- **2D.** Filled contours (15 levels, `jet` colour map).

    - Complete grids are interpolated (bicubic, periodic for full dihedral circles).
    - Grids with failed points are drawn as computed, with those points blank.
    - Unconverged points are marked ×. The lowest point is not marked (the results carry it
      as `minimum` for each model).

The plots can be redrawn from the results file:

```bash
python pergamonn_utilities/plot_pes.py torsion_scan/pergamonn_pes_results.pkl \
       [--outdir plots] [--emax 30] [--cmap turbo]
```

- `--emax` caps the colour scale (kcal/mol). This is useful when strained regions reach
    hundreds of kcal/mol and wash out the rest.
- `--cmap` selects another matplotlib colour map.

### The file itself

The results file is a pickle of plain python objects only — dicts, lists, floats, ints,
strings, bools and `None` — so it is read back anywhere, without PERGAMONN, numpy or RDKit:

```python
import pickle

with open('torsion_scan/pergamonn_pes_results.pkl', 'rb') as fh:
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

