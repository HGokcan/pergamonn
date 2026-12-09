# Tests: `pergamonn --test`

PergamoNN ships with test suites that run every calculation type with small molecules and
check the results. They are self-contained: they check physical and internal consistency,
not agreement with earlier runs.

The suites are installed with the package, inputs only, and a run writes its results next to
them — `site-packages/pergamonn/test/<suite>/` for a copy install, your clone for an editable
one. So `pergamonn --test` needs write access there. In an installation owned by someone
else, clone the repository and run the suites from the clone; the repository also keeps the
results of a run on the developer's machine, to compare against by eye.

## Running the tests

```bash
pergamonn --test                         # every suite
pergamonn --test qbc lcse                # only these suites
pergamonn --test --clean --lcse          # suite names with or without "--", in any order
pergamonn --test --quick                 # skip the slow tests
pergamonn --test --gpu                   # every suite on the GPU (gpuid 0)
pergamonn --test --gpu --gpuid 1         # on GPU 1
pergamonn --test --cpu                   # back to the CPU
pergamonn --test --help                  # the list of suites and options
```

| option | effect | variable |
|---|---|---|
| `SUITE ...` | run only these suites | `SUITES='qbc lcse'` |
| `--gpu` | write `device: gpu` (and `gpuid`) into every test YAML, then run | |
| `--gpuid N` | with `--gpu`: which GPU (default 0) | |
| `--cpu` | put the test YAMLs back to the device each had before `--gpu` | |
| `--quick` | skip the slow tests: the MACE runs and the whole 2D PES suite | `QUICK=1` |
| `--clean` | delete the output folder of every test before running it | `CLEAN=1` |
| `--no-ase` | skip the ASE twins of the restrained optimizations and the batched-vs-ASE comparison | `ASE=0` |

The same can be run with bash, which also accepts these variables:

- `bash test/run_all_tests.sh` runs every suite.
- `bash test/<suite>/test_*.sh` runs one suite.
- Extra variables: `ONLY=pattern` (only the YAMLs matching the pattern), `PYTHON=...` (the
    interpreter) and `DASHBOARD=0` (no dashboard update).

The exit code is 0 only if every suite passed.

The first run downloads the model files (about 1 GB, of which 422 MB is MACE-OMOL-0).

## The device

Every test YAML says `device: 'cpu'`, so the suites run anywhere. `--gpu` rewrites that in
place — `device: gpu` plus `gpuid: N` — and `--cpu` puts back exactly what each line said
before, removing the `gpuid` lines `--gpu` added. Both are idempotent, and a round trip leaves
the files byte for byte as they were.

In place, and not in a copy, because a test writes its outputs beside its own config file: a
modified copy elsewhere would move every output with it. Two consequences worth knowing:

- The change lasts. After `--gpu`, a plain `pergamonn --test` keeps running on the GPU until
    `--cpu`. Run from a clone, the rewrite also shows up as 80 modified files in `git status`.
- Each line keeps its own comment, so a rewritten line can read `device: 'gpu'  # this test:
    CPU (runs on a laptop)   [set by pergamonn --test, was 'cpu']`. The bracketed part is how
    `--cpu` knows what to restore; the older comment is left alone.

`device: gpu` resolves to `cuda:<gpuid>`, so this needs a CUDA GPU. There is no MPS path: on
Apple silicon the NNPs run on the CPU, while OpenMM can still use the Mac GPU through OpenCL
(see [Installation](installation.md#install)).

The tolerances were set on CPU float64, so the first GPU run may report differences that are
real rather than regressions — `mm_pocket` already compares a GPU and a CPU minimization of the
same complex and skips when no GPU platform is installed.

## A basic installation

`bash install.sh --basic` leaves out the MM / MD packages, and three suites need them —
`binding`, `mm_pocket` and `score`, the ones whose runner sets `CALC=binding`:

- `pergamonn --test` reports those three as `SKIP`, runs the other 15, and exits 0. An
    installation without the MM packages is not a failed test run.
- `pergamonn --test binding`, or `bash test/binding/test_binding.sh`, is an error: you asked
    for a suite this installation cannot run, so it says which packages are missing.

See [Installation](installation.md#a-basic-installation).

## The suites

| suite | calculation | model(s) | input | what is tested |
|---|---|---|---|---|
| `mlip_models` | registry, models, `instant` | every registry model | water.sdf (+ test ligands, ethanol) | registry, downloads and checksums; element / charge / multiplicity checks; padding; ensemble = mean of the members; forces = −dE/dx; charges; ASE calculator; timing; water single points with aimnet2-2025:0, aimnet2-nse, mace-off24 and mace-omol-0, with an energy table in the log |
| `qbc` | `instant` | aimnet2-2025, members 0–3 | ethanol.sdf | QBC single points: the ensemble equals the mean of the members; the standard deviation |
| `instantaneous_props` | `instant` | wb97m ensemble and member 0; aimnet2-2025:0 and mace-off24 for the cross-checks | ethanol.sdf / a folder (water, ethanol) | single points from one file and from a folder, and **cross-checks against the packages that own the models**: the energy of aimnet2-2025:0 against aimnetcentral's own `AIMNet2Calculator` and of mace-off24 against mace-torch's own `MACECalculator`, on water and ethanol, to 2·10⁻⁶ hartree (0.0013 kcal/mol). A package that is not installed is skipped, not failed. The comparison is written to `cross_check.json` and shown as its own section of the suite in the dashboard |
| `solvation` | `instant` | b973c gas + b973c_cpcm | a folder (water, ethanol) | E_solvation = E(CPCM) − E(gas) < 0 |
| `local_optimization` | `opt` | aimnet2-2025:0; mace-off24, mace-omol-0 | a folder (water, ethanol, 3-nitrotyrosine) | local optimization; convergence; optimizer self-test; the batched and ASE engines compared on the same minima; and **cross-checks against the owning packages** (`cross_check_opt.py`): the package's energy of the converged structure against the one PergamoNN reports (to 2·10⁻⁶ hartree), and an independent optimization with the package's own calculator and ASE LBFGS that has to reach the same minimum (0.1 kcal/mol, 0.1 Å). Written to `cross_check_opt.json` for the dashboard |
| `restrained_optimization` | `opt` | aimnet2-2025:0 | ethanol.sdf, 3nitrotyrosine.sdf | ethanol: bond C1–O2, angle C0–C1–O2, dihedral C0–C1–O2–H3, all torsions (none in ethanol: checks that case). 3-nitrotyrosine (`MOL=nitrotyr`): one bond, one angle, one torsion and all 7 torsions over 4 rotatable bonds. Batched and ASE engines, compared with each other |
| `pes_scan_1d` | `pes` | aimnet2-2025:0; mace-off24, mace-omol-0 | hexafluoroacetone.sdf | dihedral scans with every `pes_start`, with and without MMFF, `penalty` constraint, no jitter; angle scan 100–140°; C–C bond scans with each MACE model; two inputs that must stop with `@ ERROR` |
| `pes_scan_2d` | `pes` | aimnet2-2025:0, ANI-2x | hexafluoroacetone.sdf | both CF₃ rotors at 30° (144 points), `lowest` and `relaxed` |
| `lcse` | `lcse` | b973c_cpcm | test ligands | local and global LCSE (RDKit, 50 conformers), bad inputs, expected errors and warnings. Also the rule that an LCSE needs a CPCM model: a gas-phase `model_name` stops the run with an `@ ERROR` naming the registry's CPCM models, `cpcm_model: True` is the only way past it and the log records that the claim came from the config file, and an open-shell molecule is dropped with a warning but keeps an entry in the results carrying the reason |
| `batching` | `instant`, `opt` | a stand-in potential (no model files) | four molecules of 3 to 9 atoms, written by the test, plus the ligand SDFs of `lcse` | that the grouping of the molecules into model calls does not change the answer: sorting by atom count is bit-identical for single points, the size buckets are bit-identical for an unrestrained optimization, and for a restrained one they agree to 1e-5 hartree but not exactly, because the augmented-Lagrangian penalty rounds are a batch-level loop. Also `_buckets` itself against brute force -- the partition it picks is the cheapest one by padded atoms plus `CALL_OVERHEAD_ATOMS` per model call, including the two cases a size ratio cannot see (one small molecule beside a medium one is worth grouping, twenty are not) -- and that the results are grouped back per input file whatever the buckets were. Seconds, no model files |
| `charge_mult` | `instant` | aimnet2-nse (the YAML runs; one of the two models that take a spin, the other being the 422 MB mace-omol-0); the self-test needs no model | `markers.sdf`, six molecules covering every way an SDF can state a charge or a multiplicity, the same molecules as XYZ, and two deliberately unmarked ones | where the charge and the multiplicity of every molecule come from: read from the SDF (and a `charge` in the config reported and ignored), the multiplicity order `multiplicity` SD property → `M  RAD` → config `mult` → 1 with the log naming which molecules each reached, a file that disagrees with itself taking the SD property with a warning, the XYZ order `in_charges` → comment line → config keys → 0 and 1 with both values required together, and the electron-parity check on both formats — including the trap that RDKit reads a radical with no marker as a closed-shell molecule, which parity catches and `mult` fixes |
| `smiles_input` | `opt` | aimnet2-nse (the YAML run, because the file holds a doublet and a triplet); the self-test needs no model | `ligands.smi`, seven molecules across all four row shapes, and four deliberately broken files | SMILES input, which only `--calc opt` takes: the rows read by where the numbers are (`name,smiles` / `smiles` / `name,smiles,charge,mult` / `smiles,charge,mult`), a charge read off the SMILES and a charge column checked against it (a disagreement is an `@ ERROR`), the multiplicity from the radical electrons with the ambiguous case announced, hydrogens added by RDKit (and a bracket atom keeping its radical), the geometry generated by ETKDG from a fixed seed with an MMFF cleanup, the molecules a bad SMILES or a failed embedding drops, the other four calculations refusing `.smi` each with its own reason, and the optimized structures coming back as an SDF |
| `open_shell` | `instant` | aimnet2-nse (4 × 9 MB); the self-test needs no model | a methyl radical and a triplet O₂ beside a closed-shell ethanol, as an SDF with `M  RAD` lines, as XYZ files with `in_charges`, and as a radical with no marker at all | radicals and triplets end to end: which models the registry marks `open_shell` (aimnet2-nse and mace-omol-0, both gas phase), the three ways a run learns a molecule is open shell (the file's own markers, `in_charges` or a comment line for XYZ, `mult` in the config for a file that states nothing), the assumed-spin warning when two radical electrons could also be an open-shell singlet, and a closed-shell model refusing those molecules while computing the rest |
| `xyz_input` | `instant`, `opt` | aimnet2-2025 (the YAML runs); the self-test needs no model | water, ethanol and acetate as one XYZ file each, plus a folder of deliberately broken ones | XYZ input: one molecule per file (a multi-frame file is an `@ ERROR`), the charge and the multiplicity from `in_charges`, then the comment line, then the config keys, then 0 and 1, with both values given together in every source; the electron-parity check dropping a molecule whose charge and multiplicity disagree (and recording it in the `_run` metadata); the bonds perceived from the coordinates, with orders for a closed-shell molecule and connectivity only for an open-shell one; `lcse` and `binding` refusing XYZ; and the extended XYZ the package writes |
| `units` | — | — | — | the conversion factors of `pergamonn/utilities/units.py`: inverses and derived factors, the values against `ase.units` and `scipy.constants`, no hard-coded factor anywhere else, the bohr / hartree model wrapper. Seconds, no model files |
| `mm_pocket` | the MM and pocket steps of `binding` | — | tyk2, bace | protonation states from the input hydrogens (HIP, CYX, CYM), ACE / NME caps, chain ends that are not NH₃⁺ / COO⁻ and a hetero group without `cofactor_sdf` (both must stop the run), waters removed, NAGL charges with the antechamber fallback, the cap hydrogens, the pocket charge, one sphere per ligand file, and the same tyk2 run on a GPU platform |
| `binding` | `binding` | aimnet2-2025 gas + b973c_cpcm | tyk2 (3 ligands) | the default route and `only_inter`: the energy terms and their arithmetic, the pocket, the structures written. The ASE and `opt_in_pocket` YAMLs are skipped (run them by hand) |
| `score` | `binding` with `extract_pocket: False` | aimnet2-2025 gas + b973c_cpcm | tyk2: two pocket conformations, one pose each | scoring a pocket that was minimized, extracted and capped beforehand: STEP 0–2 are skipped, the numbered `<base>_protein_<n>.pdb` + `<base>_ligand_<n>.sdf` inputs land under one results key with their `conformation`, the charge is read from the side chains (all seven HIS are named `HIS`; four are HIE, two HID, one HIP), `protein_charge` is required (an `@ ERROR` test leaves it out), and every other key is left at its default |

Every test is a YAML file in its suite folder. Every key in it is commented: what it does,
its default, and why the test uses that value.

## What is checked

`test/check_results.py` checks every results pickle:

- **Completeness.** Nothing is dropped: every input molecule (or grid point) is in the
    results, with no unexpected errors.
- **Energies** are finite.
- **Charges.** Atomic charges sum to the molecular charge.
- **QBC.** The ensemble energy equals the mean of the members, and the standard deviation
    is consistent.
- **Solvation.** E_solvation < 0.
- **Optimizations** converged (`fmax`), and the restraints held within their tolerance.
- **PES scans.** Every point converged; dE ≥ 0; the highest point of an angular scan is
    below 30 kcal/mol.

The self-test scripts of each suite (`self_test_*.py`) check the internals:

- finite-difference forces;
- padding invariance;
- restraint geometry;
- optimizer convergence;
- the open-shell and charge checks.

Tests named `expect_error_*` must stop with `@ ERROR`, and `expect_warning_*` must print the
expected warning.

## Logs and the dashboard

| file | content |
|---|---|
| `test/run_all_tests.log` | the environment (machine, Python, package versions, the `pergamonn` command) and the summary of every suite |
| `test/<suite>/test_*.log` | the full log of one suite: each step, its output and its result, and a summary |
| `test/<suite>/<test>/` | the outputs of one test YAML (results pickle, SDF, log, plots) |
| `test/tests_dashboard.html` | the last run of every suite in one page, for a web browser |

**The dashboard** (`test/tests_dashboard.html`) keeps the **last** run of every suite: running a
suite again, e.g. after a fix, replaces its previous run instead of adding to it, so the page
always shows where the tests stand now (`python test/dashboard.py <suite> --keep N` keeps the
last N runs of a suite and then also shows the change from the run before). For each run it
shows:

- **summary cards**: steps passed (and skipped), total time, date, PyTorch version;
- **Machine and packages**: the environment of the run;
- **Test Details**: one row per test YAML, with what the test does;
- **Test Steps**: every step with its status and time. A test step also shows its
    settings, the results table, the log, the output files and the plots.

The `restrained_optimization` suite also shows the batched-vs-ASE comparison: energy differences, heavy-atom RMSD and timings.

It is updated at the end of every suite run (`DASHBOARD=0` switches this off) and needs no
server: open the file directly.
