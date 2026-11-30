# Running PergamoNN

## Command line

```bash
pergamonn --calc <type> --config <settings.yaml>
```

| option | meaning |
|---|---|
| `--calc instant` | single-point properties ([Single points](instant.md)) |
| `--calc opt` | local or restrained geometry optimization ([Optimization](opt.md)) |
| `--calc pes` | relaxed 1D / 2D potential energy surface scans ([PES scans](pes.md)) |
| `--calc lcse` | ligand conformational strain energy ([LCSE](lcse.md)) |
| `--calc binding` | binding energy proxy of protein-ligand pairs ([Binding](binding.md)) |
| `--config FILE` | the YAML settings file (required for a calculation) |
| `--test [SUITE ...]` | run the test suites instead of a calculation ([Tests](tests.md)) |
| `-h`, `--help` | help; `pergamonn --test --help` prints the help of the tests |

`python pergamonn.py ...` in the package folder works the same way as `pergamonn ...`.

> **Note.** These five types and `--test` are what `--calc` accepts; anything else stops with
> an error naming them. The calculation types that are planned but not implemented
> (simulation, parametrization, explicit solvation, ML/MM, ...) are listed in
> `docs/TODO_documentation.md`. `--calc strain` is the old name of `--calc lcse` and stops
> with a message saying so. `--logfile` overrides `logfile` of the YAML for every type.

## The YAML file

All settings of a run are in one YAML file, as `key: value` lines. Unknown keys are not
fatal: they are reported as `@ WARNING: unknown setting 'x' is ignored` in the log, so a typo
shows up there.

A minimal file needs only the input:

```yaml
in_sdf: molecules.sdf
```

Everything else has a default. The [YAML reference](yaml_reference.md) lists every key of
every calculation type with its default; each calculation page explains its keys.

YAML details that matter here:

- `True` / `False` (also `true`, `yes`, `no`) for switches.
- Index lists are YAML lists of lists: `restrain_dih: [[6, 7, 8, 2]]`. A single flat list
    such as `[6, 7, 8, 2]` is accepted for one coordinate.
- Numbers may be written as `1e-4`, `0.0001` or `'0.0001'`.

## Input molecules

Molecules are read from SDF files: one or more molecules per file, with 3D coordinates and
all hydrogens.

| key | meaning |
|---|---|
| (nothing given) | every `*.sdf` file of the input folder, in alphabetical order |
| `in_sdf` | one file of the input folder, or several separated by commas: `in_sdf: a.sdf,b.sdf` (a YAML list also works) |

The input folder is `inp_path`/`inp_dir`, by default `input_files` next to the config YAML
([Paths](#paths)).

How the molecules are handled:

- **Formal charges** come from the SDF (the `CHG` lines or the atom block).
- **Spin multiplicity** comes from the SD property `multiplicity`, from the YAML key `mult`,
    or from the radicals in the structure (see [Models](models.md#spin-multiplicity)).
- **Molecule name.** Each molecule is identified by its title (the first line of its SDF
    entry).

    - An empty title becomes `mol_<index>`.
    - Repeated titles get `_<index>` appended. Each renaming is reported in the log.

- **Nothing is silently dropped.** Every molecule of the input appears in the outputs.

    - A molecule that cannot be computed (unsupported element, wrong charge for the model,
        impossible multiplicity, unreadable entry, failed optimization) keeps its place.
    - Its results are `null` / `false`, and the reason is stored in an `error...` field.

## Paths

Four keys, the same in every calculation type, and nothing else decides a folder:

| key | what it is | default |
|---|---|---|
| `inp_path` | base folder of the inputs | the folder of the config YAML |
| `inp_dir` | input folder inside `inp_path` | `input_files` |
| `out_path` | base folder of the outputs | the folder of the config YAML |
| `out_dir` | output folder inside `out_path` | the stem of the config YAML |
| `pickle_out`, `logfile` | names inside the output folder | a name per calculation type / no log file (printed to the terminal) |

So with the config file `/xxx/yyy/zzz/my_calc.yaml` and no path keys at all, the inputs are
read from `/xxx/yyy/zzz/input_files/` and everything is written to `/xxx/yyy/zzz/my_calc/`:

| the YAML says | inputs | outputs |
|---|---|---|
| (nothing) | `/xxx/yyy/zzz/input_files/` | `/xxx/yyy/zzz/my_calc/` |
| `inp_dir: my_inputs` | `/xxx/yyy/zzz/my_inputs/` | `/xxx/yyy/zzz/my_calc/` |
| `inp_path: /aaa/bbb/ccc` | `/aaa/bbb/ccc/input_files/` | `/xxx/yyy/zzz/my_calc/` |
| `inp_path: /aaa/bbb/ccc` + `inp_dir: my_inputs` | `/aaa/bbb/ccc/my_inputs/` | `/xxx/yyy/zzz/my_calc/` |
| `out_dir: my_outputs` | `/xxx/yyy/zzz/input_files/` | `/xxx/yyy/zzz/my_outputs/` |
| `out_path: /aaa/bbb/ccc` | `/xxx/yyy/zzz/input_files/` | `/aaa/bbb/ccc/my_calc/` |
| `out_path: /aaa/bbb/ccc` + `out_dir: my_outputs` | `/xxx/yyy/zzz/input_files/` | `/aaa/bbb/ccc/my_outputs/` |

**Everything goes into the one output folder.** The results pickle, the log, the optimized or
scanned structures, the pocket PDBs, the plots and the ASE optimizer logs are all written
straight into it. There is no folder inside it and no key to make one.

**The input files.** Without `in_sdf` (or, for `--calc binding`, `protein_pdb` + `in_sdf` or
`pairs`) every input of the input folder is used: each `*.sdf` of it, or for binding its
`<name>_protein.pdb` + `<name>_ligands.sdf` pairs. A file named in the YAML is taken from the
input folder, so `in_sdf: ethanol.sdf` means `<input folder>/ethanol.sdf`.

A relative `inp_path` or `out_path` is taken from the folder of the config YAML; an absolute
path, or an absolute `inp_dir` / `out_dir`, is used as it is, and `~` is accepted everywhere.
The output folder is created as needed. Without a config file — the settings handed over as a
dict from python — the current directory stands in for the YAML's folder and the calculation
type for its stem.

**The keys of the old scheme** — `parentdir`, `inpdir`, `savedir`, `min_dir`, `structures_dir` — are still read, with a warning: `parentdir` as `inp_path` and `out_path`, `inpdir` as `inp_dir`, `savedir` as `out_dir`. `min_dir` and `structures_dir` named a folder inside the output folder, which does not exist any more, so they are ignored.

**The results file.** The results are written to `pickle_out` in the output folder as a pickle of plain
python objects (dicts, lists, floats, strings, `None`), so it is read back without PergamoNN,
numpy or RDKit:

```python
import pickle

with open('water_out/pergamonn_instantaneous_results.pkl', 'rb') as fh:
    results = pickle.load(fh)
```

If the file exists, new results are merged into it: one block per input file, replaced if it
is already there. With `overwrite_pickle: True` the file is rewritten instead. The keys
`json_out` and `overwrite_json`, the names used while the results were JSON, are still read
as `pickle_out` and `overwrite_pickle`.

Beside the input blocks there is one reserved key, `timings` ([below](#timings)), holding the
timings and the environment of the last run that wrote the file.

## Device and batch size

| key | meaning | default |
|---|---|---|
| `device` | `cpu`, `gpu` / `cuda` (= `cuda:<gpuid>`), or `cuda:N` | `cpu` |
| `gpuid` | GPU number used with `device: gpu` | `0` |
| `batchsize_atoms` | maximum number of atoms evaluated together | CPU: 1024 per GB of RAM; GPU: 24576 |

What happens when molecules do not fit in one batch:

- Molecules are padded to the largest molecule of their batch.
- Padded atoms get zero force and do not change any result. The AIMNet2 `.pt` and MACE
    models receive only the real atoms.
- Single points and optimizations are split into batches automatically.
- Requesting CUDA on a machine without it stops with an error when the settings are read.

## The log file

With `logfile` set, everything goes to the log; without it, everything goes to the terminal.
A log contains, in order:

1. The PergamoNN header and the banner of the calculation type.
2. **The settings block**: every setting as used. This includes the input files, the
      model(s) with their files, `solvent : water (CPCM)` / `THF (CPCM)` / `none (gas phase)`,
      the long-range terms of the models (`D3 / Coulomb`, in binding `gas D3 / Coulomb`; see
      [Models](models.md#long-range-terms-dispersion-and-coulomb)), the model folder, the
      multiplicity source, the device and the output names.
3. **The `ENVIRONMENT` block**: date, host, operating system, CPU and memory, python, what
      torch can compute on (threads, CUDA devices, MPS), the installed PergamoNN, and the
      version of every package the calculations use (torch, aimnet, mace-torch, torchani,
      numpy, scipy, rdkit, ase, openmm, openff-toolkit, openmmforcefields, pyyaml). A log
      alone then says where and with what the numbers were produced.
4. A **licence warning** for models with a restricted licence (MACE, see
      [Models](models.md#licences-and-citations)). This block is also printed to the terminal.
5. The warnings found while reading the settings.
6. The progress of the run: per input file, per model, optimizer steps.
7. **The `TIMINGS` block** (see below).

## Timings

Every run times its own parts and **ends the log** with a table — the last section of the
file, printed after the results line and any warning, and printed as well when the run stops
with an error (the parts that did run are still reported):

```
TIMINGS
---------------------------------------------------------------------------------

the steps of the run, in order (they do not overlap)

stage                               calls     total s                  mean s   % of run
---------------------------------  ------  ----------  ----------  ----------  ---------
read ligands + MM set-up                1       0.512                   0.512        0.9
STEP 0 pocket selection                 1       0.402                   0.402        0.7
STEP 1 MM minimization + STEP 2 ...     1      11.451                  11.451       21.0
STEP 3 bound conformation               1       7.003                   7.003       12.9
STEP 4 interaction energies, gas        1      29.884                  29.884       54.9
STEP 5 desolvation, bound ligand        1       2.988                   2.988        5.5
STEP 6 local minima in CPCM             1       1.922                   1.922        3.5
...

the functions inside them. An indented row runs inside the row above it, and its
time is part of that row: only the self column may be added up, never total s.

part                                      calls     total s      self s      mean s   % of run
---------------------------------------  ------  ----------  ----------  ----------  ---------
model load                                    2       2.480       2.480       1.240        4.5
one protein + its ligands                     1      52.126       0.424      52.126        0.8
  MM minimization                             3      11.424      10.542       3.808       19.3
    ligand charges (MM)                       3       0.882       0.882       0.294        1.6
  pocket extraction                           3       0.063       0.063       0.021        0.1
  restrained minimization (batched)           1       3.557       0.001       3.557        0.0
    optimization (batched) [STEP 3]           1       3.556       0.100       3.556        0.2
      model calls in the optimizer [STEP 3]  46       3.456       3.456       0.075        6.3
  single points (gas/CPCM)                    1      33.362      33.362      33.362       61.1
  optimization (batched) [STEP 6]             1       3.263       0.097       3.263        0.2
    model calls in the optimizer [STEP 6]    68       3.166       3.166       0.047        5.8
...
```

Two views of the same run:

- **stages** are the steps the calculation announces in its own log (`STEP 4 interaction
    energy`). They do not overlap, so their times are a timeline and add up to the run. This is
    the view that answers "where did the hour go".
- **parts** are functions. One can sit inside another (`model calls in the optimizer` inside
    `optimization (batched)` inside `one protein + its ligands`): the indentation shows that
    nesting, a part's `total` includes what its nested parts took, and `self` is what is left
    for the part itself. **Never add up the `total` column** — a nested row's seconds are also
    in its parent's total. `self` is the column that adds up, and it adds up to the run.
- A function that the same run calls in **more than one step** gets one row per step, named
    after it: `optimization (batched) [STEP 3]` is the restrained minimization, `[STEP 6]` the
    local minima. Those rows do not overlap, so each one's `total` is that step's cost alone.
    A function used in a single step keeps its plain name.

| column | meaning |
|---|---|
| `calls` | how often that stage was reached / that part ran |
| `total s` | wall time of those calls, the parts nested inside included |
| `self s` | (parts only) `total` minus the time spent inside other timed parts |
| `mean s` | `total / calls` |
| `% of run` | share of the whole run: `total` for a stage, `self` for a part |

Both tables are in the order the run reached them — a parent before the parts nested in it —
not in the order `PARTS` happens to declare them. A part that this run never used is left out,
so the rows that are there are the ones that ran.

The same table is in the results file under `timings`, with the `ENVIRONMENT` block beside
it, so runs can be compared later without parsing logs:

```python
import pickle

with open('out/pergamonn_binding_results.pkl', 'rb') as fh:
    t = pickle.load(fh)['timings']

t['total_s']                      # the whole run, in seconds
t['stages']                       # the steps, in order, as a timeline
t['parts']['MM minimization']     # {'calls': 3, 'total_s': 61.44, 'self_s': 61.44, ...}
t['environment']['cpu']           # the machine it ran on
```

There is no setting to switch this on: the timers cost a few microseconds per call and are
always in place. The parts themselves are named in one place,
`pergamonn_utilities/benchmark.py`:

```python
PARTS = {
    'common': [('model load', 'pergamonn_mlip.engrad:load_engrad_fn'), ...],
    'binding': [('MM minimization', 'pergamonn_mm.complex_min:ComplexMinimizer.minimize'), ...],
}
```

Each entry is a name and the function (or method) it stands for; at the start of a run those
functions are replaced by timed versions of themselves, and the originals are put back at the
end. Timing one more part is one more line there — the functions themselves contain no timing
code. `common` is timed in every calculation type, the rest only in theirs, so `--calc opt`
never imports OpenMM just to time it. A part that this run never used is left out of the
table.

A stage is one line in the calculation itself, beside the print that announces the step:

```python
benchmark.stage('STEP 4 interaction energies, gas (PL, P, L)')
print(f'STEP 4 interaction energy, gas phase ({s.gas_key})', flush=True)
```

`stage()` closes the stage that is running and opens the next one, so the stages need no
indentation and cannot overlap. A stage reached once per ligand set is counted once per set
(`calls`), with the total over all of them. `--calc binding` is split this way today; the other
types have their parts only.

## Warnings and errors

| prefix | meaning |
|---|---|
| `@ WARNING:` | the run goes on: an ignored key, a setting changed by a rule, a molecule left out of one model, ... |
| `@ ERROR:` | the run stops (exit code 1) |

Common reasons for `@ ERROR:`:

- invalid settings, or a missing input file;
- a model file that fails its checksum;
- a file in which **no** molecule can be computed with the chosen model.

Settings are checked completely before any model is loaded, so a wrong setting fails at
once.

## Using PergamoNN from Python

Each calculation is a class that takes a YAML path or a dictionary:

```python
from pergamonn_opt_tools.calc_instantaneous import calc_instantaneous
from pergamonn_opt_tools.calc_optimization import calc_optimization
from pergamonn_opt_tools.calc_pes import calc_pes
from pergamonn_lcse.calc_lcse import calc_lcse

results = calc_instantaneous(config_dict={'in_sdf': 'water.sdf', 'do_qbc': True}).run()
```

`run()` returns the results that are written to the results pickle.

The models can also be used directly. See [Models](models.md#using-a-model-from-python).
