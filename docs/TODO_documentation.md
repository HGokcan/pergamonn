# TODO: material for the documentation

Notes collected while reworking the package, to be turned into the user
documentation (like `docs/instant_calculation_and_tests.html`). Each section
says which calculation it belongs to.

---

## `--calc pes`: relaxed potential energy surface scans

### What a scan is
- 1 or 2 internal coordinates of **one** kind are scanned: dihedrals
  (`restrain_dih`), angles (`restrain_angle`) or bonds (`restrain_bond`), with
  0-based atom indices. 3 or more coordinates stop with `@ ERROR`.
- Grid: `scan_min_val`, `scan_max_val`, `scan_step`, as one number for all
  coordinates or one per coordinate (`[-180, 0]`). Floats are allowed, e.g.
  0.1 Å for bonds.
  - Values are min, min + step, ... up to max.
  - A dihedral range of 360° or more keeps one full circle. The repeated end
    point (180° = −180°) is dropped and the grid wraps around (periodic).
  - Example: −180..180 in 10° steps gives 36 points per dihedral, so a 2D scan
    is 36 × 36 = 1296 points. The original code computed 37 × 37 = 1369,
    including the duplicate row and column.
  - Angles must be in (0, 180] and bonds > 0; anything else is rejected when
    the settings are read.
- A 2D grid is every combination of the two value lists, stored in row-major
  order (first coordinate outer).
- Grid density: 10° gives smooth 2D dihedral maps, and is what the original
  tests and the paper used. The test suite uses 30° (12 × 12 = 144 points)
  only to keep the tests fast.

### Every grid point is a restrained optimization
- Batched optimizer (FIRE). All points of all molecules run together in one
  batch.
- `pes_constraint: exact` (default): the scan coordinates are held exactly from
  the first step (SHAKE-like projection + FIRE on the projected forces). The
  starts already sit on the grid values, so no penalty rounds are needed. This
  is much faster on strained points (small angles, short bonds): the 1D angle
  scan took 63 s instead of 220 s.
- `pes_constraint: penalty`: restraint penalties with augmented-Lagrangian
  rounds, finished with the exact projection if they stall, as `--calc opt`
  does.
- Final deviation from the grid values: about 1e-6° for angles and dihedrals,
  about 1e-7 Å for bonds. The tolerance is `restrain_tol_deg` /
  `restrain_tol_bond`.

### Starting structures: `pes_start`
- `independent`: every point starts from the input structure, with the scan
  coordinates set to the grid values by RDKit. Points can end in different
  conformers, which shows up as jumps of about 3 kcal/mol in the profile (seen
  in the tests).
- `relaxed`: the grid point nearest the input value starts from the input; the
  others follow outward in waves, each from the optimized structure of an
  already finished neighbour. This is a classic relaxed scan. It is
  path-dependent, and a wrong first structure can carry along the scan.
- `lowest` (default): `independent` first, then up to `pes_max_sweeps`
  (default 3) sweeps.
  - Each sweep walks outward from the current lowest point and restarts every
    point from its lowest already-visited neighbour.
  - A converged energy lower by more than `pes_improve_tol_kcal` (default
    0.01) replaces the old one.
  - A lower conformer found at one point therefore spreads over the whole grid
    in one sweep.
  - Sweeps stop early when nothing improves.
- Recommendation from the tests: `lowest` with MMFF (the defaults) gave the
  smoothest profiles. `independent` and `relaxed` showed peaks at some points.

### MMFF pre-optimization: `pes_preopt`
- `pes_preopt: mmff` (default). For each molecule:
  1. MMFF94 optimization of the input structure, unconstrained.
  2. For each grid point, RDKit sets the scan coordinates to the grid values on
     that MMFF structure, then MMFF relaxes everything else with the scan
     coordinates held by stiff MMFF restraints.
  3. The NNP restrained optimization (AIMNet2 or ANI) starts from that MMFF
     structure. The energies in the results come from this step.
  4. Restarts from neighbours (`relaxed`, `lowest` sweeps) start from NNP
     structures and skip MMFF.
- `pes_preopt: None` (or `null`, `~`, `none`, `False`): no MMFF; the NNP starts
  straight from the input. Leaving the key out means MMFF (the default). YAML
  reads `None` as text, which the code treats as "off".
- Molecules without MMFF parameters (some metals, unusual atom types) skip MMFF
  with a warning.
- To check which was used: the log line `MMFF pre-optimization` and the results
  key `pes_preopt`.

### Symmetry breaking: `pes_jitter`
- Default 0.05 Å; `pes_jitter: 0` switches it off.
- **The problem.** Many input structures are exactly symmetric: methyl or CF₃
  groups exactly staggered, rings exactly flat, mirror planes kept exactly.
  This is typical of PubChem 3D, OpenEye/OMEGA and RDKit embedding.
  - Such a structure can be a saddle point, e.g. the top of a CF₃ rotation
    barrier.
  - The force along the motion that breaks the symmetry is then exactly zero.
    Any force-following optimizer (FIRE, BFGS, MMFF's minimizer) can stop
    there and report "converged".
  - Setting an angle or a bond keeps the mirror plane, so in angle and bond
    scans every point can start on the saddle.
- **Seen in the tests (hexafluoroacetone, PubChem CID 12695).** The input has
  both CF₃ groups at exactly 180°/±60°, the top of the rotation barrier.
  - `relaxed` torsion scan: the first point (60°, started from the input) sat
    3.6 kcal/mol too high. All other points came from rotated neighbours, which
    breaks the symmetry, and were correct. The result was a single spike.
  - Angle scan near the minimum (120°): 3.6 kcal/mol too high. The CF₃
    dihedrals stayed at 180.0/−58.8/58.8 instead of the true minimum
    (142/−98/21).
  - `lowest` fixed the torsion spike through its sweeps, but cannot fix angle
    or bond scans, where every point is symmetric.
  - The original code escaped only by chance, through MMFF and ASE numerical
    noise.
- **What it does.** Every start built from the input gets a random
  displacement (normal distribution, σ = `pes_jitter` per Cartesian component)
  before RDKit sets the scan coordinates and MMFF and the NNP relax it.
  - The scan coordinates are set after the displacement, so they still land
    exactly on the grid values.
  - Restarts from neighbours (already relaxed) are not displaced.
  - Fixed seed per molecule and grid point: runs are reproducible, and every
    model in a run gets the same starts.
  - Recorded as `pes_jitter_A` in the results and the `start jitter` line in the
    log. Values above 0.3 Å give a warning; 0.01–0.1 Å is enough.
- **Per `pes_start`:**

  | `pes_start` | starts that get the displacement |
  |---|---|
  | `independent` | every grid point |
  | `lowest` | every grid point in the first pass; sweep restarts no |
  | `relaxed` | only the first point; every later point starts from a relaxed neighbour, so the broken symmetry carries over to the whole scan |

  For `relaxed` angle and bond scans this matters most: without it, one
  symmetric start can leave the whole scan on the saddle.
- **Cost:** almost none. 0.05 Å is about 3% of a C–C bond and is relaxed away
  within the first few dozen optimizer steps. It is far smaller than the
  distance between conformers, so a normal input lands in the same minimum
  as without it.
- **General, not specific to the test molecule:** it is a safe default for
  every mode and molecule.
- **When to use `pes_jitter: 0`:** to reproduce a run made before this setting
  existed exactly, or when the starting structure is deliberately a symmetric
  stationary point that should be kept (unusual for a relaxed scan).
- MMFF alone does not replace it: a perfectly symmetric start also has zero
  force in MMFF.

### Nothing is silently dropped
- Every grid point is in the results and in the SDF, in grid order.
- Failed points have `E_hartrees: null`, `Converged: false` and an entry in
  `errors`.
- Points that converged to a broken structure keep their energy, with
  `valid_structure: false`. Example: at O–C–C = 30–60° an epoxide-like
  O6–C8 bond forms (1.42 Å at 30°).
- The original code dropped points silently: the 30, 45 and 60° angle points
  were missing from its JSON, and its plot script crashed with a `KeyError`.

### Outputs
- results pickle: one block per input file and molecule:
  - `scan`: kind, unit, indices, values, periodic, shape, order, points
  - `pes_start`, `pes_preopt`, `pes_jitter_A`, `start_point`
  - `results.<model>`: arrays in point order — `E_hartrees`, `dE_kcal`
    (relative to that model's lowest converged point), `Converged`,
    `fmax_eV_per_A`, `restraint_max_dev_<unit>`, `start_from` (null = input,
    otherwise the index of the neighbour point used), `valid_structure`,
    `errors`, `minimum`, `structures`
  - `qbc.E_std_*` with `do_qbc`
- SDF: `pes_structures/<stem>_<molecule>_pes<suffix>.sdf`, one entry per grid
  point, with the scan values, `E_hartree`, `dE_kcal`, `Converged` and `error`
  as SD properties.
- Plots (`pes_plot: True`, needs matplotlib), also available as
  `python pergamonn_utilities/plot_pes.py results.pkl`:
  - 1D: relative energy against the scan value, one line per model. Open
    markers are unconverged points; failed points leave a gap.
  - 2D: filled contours in the multicoloured `jet` map with 15 levels, like the
    original plots.
    - Complete grids are interpolated (bicubic, periodic for full dihedral
      circles) for smooth maps; grids with failed points are drawn as
      computed, with those points blank.
    - Unconverged points are marked ×. The lowest point is not marked (the results carry it
      as `minimum` for each model).
    - `--emax 30` caps the colour scale at 30 kcal/mol, useful when strained
      regions (small angles, short bonds) reach hundreds of kcal/mol and wash
      out the rest. `--cmap turbo` is an alternative rainbow.

### Bugs of the original PES code (fixed; mention in release notes)
- A bond scan did not hold the bond: C7–C8 was 1.264 Å at a 1.00 Å target and
  1.438 Å at 1.40 Å. The 2D bond scan restrained the second bond with the
  atoms of the first.
- Invalid or impossible points were dropped silently (angle scan 30–60°).
- Molecules in the same file overwrote each other.
- A float `scan_step` crashed `range()`.
- 3 coordinates gave a `NameError`.
- The ±180° point was computed twice.
- QBC was not handled.
- 1369 separate ASE runs instead of one batch.

---

## `--calc lcse`: ligand conformational strain energy (LCSE)

(Was `--calc strain` / `pergamonn_strain` in the original code; renamed. `--calc strain`
now stops with a message pointing to `lcse`. Code: `pergamonn_lcse/calc_lcse.py`,
`pergamonn_lcse/conformer_generator.py`.)

- LCSE = E(bound) − E(reference). It always uses the **AIMNet2 CPCM ensemble**
  (implicit water); gas-phase models are never used. `Egas`, `Esol`, `do_qbc` and
  `ensemble` are ignored with a warning.
- **Bound energy:** the input (bound) pose optimized with **all rotatable heavy-atom
  torsions held** at their input values, all at once.
  - Bonds, angles and the hydrogen torsions (OH, NH, CH₃) relax, as in the original code.
  - Uses the batched restrained optimizer validated for `--calc opt`, holding the torsions
    exactly from the first step.
  - Converged to the tight stage-2 criteria (`fmax_2` / `frms_2`).
- **`lcse_type: local`:** reference = full, unrestrained minimization of the bound
  structure (the nearest minimum). No conformer generation.
  - This is the LCSE to use later in binding energy calculations.
  - Reported as `lcse_local_*`.
- **`lcse_type: global`** (default): reference = global minimum from a conformer search.
  - Reported as `lcse_global_*`; the local LCSE is reported as well.
- **Conformers:** `conformer_engine: rdkit` (default, ETKDGv3) or `omega` (OpenEye,
  licence needed; settings of the original paper code).
  - `nconf_max` defaults to 1000; RMS pruning 0.3 Å.
  - A conformer is kept only if its bonds and stereochemistry match the bound ligand:
    no broken or new bonds (UFF radii check) and the same canonical isomeric SMILES
    assigned from 3D.
- **Unique ligands:** ligands are grouped by canonical isomeric SMILES (graph,
  protonation state, stereochemistry), not by InChIKey. The standard InChIKey normalizes
  mobile hydrogens, so different protonation states or tautomers could otherwise share
  one global minimum. Each unique ligand gets one conformer search; poses of the same
  ligand share the result (`shared_with`).
- **The local minima of the bound poses are added to the conformer pool**, so the
  global minimum can never lie above the local minimum: an incomplete search cannot
  give a global LCSE smaller than the local one.
- **Two-stage protocol** (defaults = the paper's values):

  | | stage 1 (all conformers) | stage 2 (survivors) |
  |---|---|---|
  | `fmax` / `frms` (eV/Å) | 0.003 / 0.002 | 0.0003 / 0.0002 |
  | early removal: forces below (eV/Å) | 0.01 / 0.005 | 0.001 / 0.005 |
  | early removal: above the lowest by (kcal/mol) | 10 | 3 |
  | window kept (kcal/mol) | 5 | 2 |
  | max steps | 100 × 50 | 200 × 50 |

  - Early removal: a conformer that is nearly converged but clearly too high to become
    the global minimum is stopped; this saves most of the time with 1000 conformers.
    It is done per ligand when many ligands run in one batch.
  - Why stage 2: strain is a small difference of two large energies. Both the bound
    structure and the minima are converged to 0.0003 eV/Å, so the difference is reliable;
    doing it only for the low-energy survivors keeps the cost small.
- **Old YAML keys** (`fmax`, `pre_fmax`, `emax`, `max_iter`, `out_json`, …) are read as
  the stage-1 settings with a warning. Old folder keys (`bound_dir`, `confdir`,
  `global_dir`, …) are ignored.
- **Outputs:**
  - results pickle, one block per ligand:
    - `lcse_local_hartrees/kcal`, `lcse_global_hartrees/kcal`
    - `bound`: energy, convergence, torsions held and their largest deviation
    - `local_min`: heavy-atom RMSD to the bound structure
    - `global_min`: source, number of conformers generated/valid, stage counts,
      `shared_with`
    - `properties`: RDKit descriptors
    - `errors`
  - SDFs in `lcse_structures/`: `<stem>_lcse_bound.sdf`, `_lcse_local_min.sdf`,
    `_lcse_global_min.sdf`; `keep_conformers: True` also writes all stage-2 conformers.
- A negative LCSE (reference above the bound structure, larger than 0.01 kcal/mol) is
  reported as an error: it points to a convergence problem.

---

## MLIP models (`mlip_models/`, `pergamonn_mlip/`) — implemented, to be validated on the laptop

- **Registry:** `mlip_models/registry.yaml` lists every model: engine (`aimnet2_pt`, `aimnet2_jpt`,
  `ani`), phase (gas / cpcm), label (used in the result keys), files with url + sha256 (+ size), elements,
  aliases. Files live in `mlip_models/<family>/` (now `mlip_models/aimnet2/`), or in
  `$PERGAMONN_MLIP_DIR`. A missing file is downloaded on first use and checked (sha256, size); a file
  that does not match is never used (error: remove it and it is downloaded again).
- **Model names:** `aimnet2-2025` (default gas model), `b973c`, `wb97m` (2024 AIMNet2, .pt),
  `b973c_cpcm` (the only CPCM model, .jpt), `ani2x`. Aliases: `aimnet2_2025`, `aimnet2-b973c`, ...
  `name:n` = member n alone. YAML: `model_name` selects the model; with a gas model the CPCM model is
  `b973c_cpcm` (water); `model_name: aimnet2-pd` is a CPCM model itself (THF). A wB97M-CPCM .jpt exists only in pergamonn-main (no public url); add it to the
  registry with a local path if wanted.
- **Ensembles:** the gas ensemble is the mean of its 4 .pt members (energy, forces, charges); the 4
  members are also the QBC models, so `--calc instant` with do_qbc computes the members once and
  the ensemble as their mean. `ensemble: False, model_no: n` = member n.
- **.pt models** run through `aimnet.calculators.AIMNet2Calculator` (pip install aimnet, needs
  torch >= 2.10). The calculator adds the external full Coulomb and DFT-D3 the .pt metadata asks
  for. PergamoNN sends each padded batch as one flat list of real atoms with `mol_idx` (the
  calculator's packed input), so padding never enters the model on CPU or GPU. The CPCM `.jpt` has
  Coulomb and D3 inside (as before).
- **Element check (every model):** `.pt` models report their `implemented_species`; the `.jpt` and
  ANI elements are in the registry. A molecule with an unsupported element is not computed and gets
  an error naming the elements (instant: `error_<label>`; opt / pes: `error_<label>` / all points
  failed; lcse: `errors`). The ASE calculator (`restrain_engine: ase`) refuses such molecules too.
- **Open shell (aimnet2-nse):** `model_name: aimnet2-nse` (wB97M-D3, 4 .pt members, downloaded on
  first use) uses the spin multiplicity; instant, opt (batched engine) and pes work with it, LCSE
  does not (CPCM is closed-shell). Multiplicity per molecule (`pergamonn_mlip/spin.py`), first of:
  SD property `multiplicity` (or `mult` / `spin_multiplicity`) of the molecule; YAML `mult` (one
  value for every molecule); radical electrons + 1 from the structure (`M  RAD` lines). Checked for
  every model like the elements: the multiplicity must fit the electron count (odd electrons <->
  even multiplicity), and closed-shell models (all others, CPCM included) refuse multiplicity > 1
  with an error naming aimnet2-nse. `restrain_engine: ase` is closed-shell only. The results get
  `multiplicity` for molecules with multiplicity > 1. Test suite for NSE: to do (the user).
- **Pd (aimnet2-pd):** AIMNet2-Pd is a CPCM model (B97-3c/CPCM(**THF**), trained for Pd
  organometallics; elements H B C N O F Si P S Cl Se Br Pd I, **no As**), 4 .pt members, downloaded
  on first use. Selected like every model, with `model_name: aimnet2-pd` (instant, opt, pes): it is
  then the only potential, CPCM(THF) (Esol is switched on, Egas off; do_qbc and
  compute_solvation are not available, there is no gas-phase Pd model). LCSE keeps the water CPCM
  model. Every run log shows `solvent: water (CPCM)`, `THF (CPCM)` or `none (gas phase)` in its
  settings block. Test suite for Pd: to do (the user).
- **restrain_engine: ase** now uses one ASE calculator around the same model wrapper as the
  batched engine (`pergamonn_mlip.engrad.EnGradASE`), for every model.
- **Tests:** `test/mlip_models/test_mlip.sh` (registry, downloads, element check, padding,
  ensemble = mean of members, forces = -dE/dx, charges, ASE calculator, timing; OFFLINE=1 for the
  registry part only); `compare_jpt_pt.py` (one-off: old .jpt of pergamonn-main vs the .pt files of
  b973c / wb97m); instant: `gas_default_model_...` and `unsupported_element_with_file` with
  `check_new_models.py`. All other test YAMLs keep `model_name: b973c`, so their comparisons with the
  original code check the .pt models against the old .jpt results.
- **Still to do:** replace the CPCM .jpt by a .pt when the lab provides it (one registry entry);
  QBC for CPCM (the CPCM .jpt also returns `energy_std`); MACE / UMA / FeNNix-Bio1 entries (new
  engines in `pergamonn_mlip/engrad.py`); GPU benchmark (CUDA).

---

## MACE potentials — implemented, to be validated on the laptop

**Models** (registry entries, `engine: mace`, need `pip install mace-torch`; added to environment.yml):
- `mace-off24`: MACE-OFF24 medium (`mace_off24/MACE-OFF24_medium.model`, github.com/ACEsuit/mace-off,
  18.4 MB). SPICE v1 + v2, wB97M-D3(BJ)/def2-TZVPPD, 10 elements (H C N O F P S Cl Br I), 6 A
  cutoff, **neutral molecules only**, closed-shell.
- `mace-omol-0`: MACE-OMOL-0 extra-large (`MACE-omol-0-extra-large-1024.model`, mace-foundations
  release `mace_omol_0`, needs mace-torch >= 0.3.14). OMol25 (100M), wB97M-V/def2-TZVPD, 83
  elements, charge and spin (MACE `spin` = multiplicity, same as PergamoNN's mult).
- Skipped for now: MACE-POLAR-1 (needs MACE from the GitHub main branch + graph_electrostatics);
  materials models (MACE-MP / MPA / OMAT / MATPES); MACE-MDP (dipoles only); MACE-MH-0/1.

**Code:**
- `pergamonn_mlip/engrad_mace.py`: `EnGrad_MACE` (load the .model with mace-torch; graph built on
  the device from the padded batch: edges within the model's r_max, one-hot elements, batch /
  ptr, zero cell / shifts; total_charge and total_spin (= mult) per molecule; forces mapped back
  to (B, N, 3)). `engrad.py` imports it only when a MACE model is loaded, so PergamoNN runs
  without mace-torch when no MACE model is used.
- Registry fields: `license: ASL` (both), `charged: false` (OFF24), `open_shell: true` (OMOL-0).
- Charge check (models with `charged: false`): the formal charge of every molecule is computed;
  charged molecules are left out, each named in the log (`@ WARNING: <name>: charge -2, but model
  mace-off24 is for neutral molecules only; not computed`) and kept in the results with
  error_<label>; if no molecule is left, the run stops with `@ ERROR`.
- ASL warning block in every run log (and the terminal), right after the settings section:
  ```
  =================================================================================
  WARNING: YOU ARE USING A MACE POTENTIAL WITH AN ACADEMIC SOFTWARE LICENSE (ASL)
    model   : mace-off24 (MACE-OFF24 medium)
    license : Academic Software License, https://github.com/gabor1/ASL
    By using this model you accept the terms of the license. It may be used for academic,
    non-commercial research only. PLEASE MAKE SURE YOUR USE IS NON-COMMERCIAL.
  =================================================================================
  ```
  (no citation in the log: citing is the user's responsibility)
- Tests: test_mlip.sh picks the models up from the registry; filter the test molecules by charge
  (OFF24); run the CH3 open-shell check for OMOL-0 too.
- compute_solvation with a MACE gas model (wB97M gas vs B97-3c CPCM): the level-of-theory warning
  (kept; the user may make it an error later).
- Every model check (elements, charge, multiplicity): failing molecules are left out and named in
  the log; if no molecule of a file can be computed with a model, the run stops with `@ ERROR`.
- sha256 of both files pinned in the registry (OFF24 18,375,569 bytes; OMOL-0 422,242,640 bytes).
  MACE returns no atomic charges here: instant writes no atomic_charges_<label> for MACE models.

**For the documentation (license and citations, the user's responsibility to follow):**
- All three MACE molecular models here are under the **Academic Software License (ASL)**:
  academic, non-commercial use only (https://github.com/gabor1/ASL); downloading / using the
  models means accepting it. MACE-MP-0 materials models are MIT, not used here.
- MACE-OFF23/24: Kovacs, Moore, Browning, Batatia, Horton, Pu, Kapil, Witt, Magdau, Cole, Csanyi,
  "MACE-OFF: Short Range Transferable Machine Learning Force Fields for Organic Molecules",
  arXiv:2312.15211 (J. Am. Chem. Soc. version to check); training data doi:10.17863/CAM.107498.
- MACE-OMOL-0: cite the MACE-OMOL release (mace-foundations, MACE v0.3.14 notes) and the OMol25
  dataset paper (Levine et al., "The Open Molecules 2025 (OMol25) Dataset, Evaluations, and
  Models", arXiv:2505.08762); check the reference the MACE developers ask for.
- MACE architecture: Batatia, Kovacs, Simm, Ortner, Csanyi, "MACE: Higher Order Equivariant
  Message Passing Neural Networks for Fast and Accurate Force Fields", NeurIPS 2022
  (arXiv:2206.07697).
- MACE-POLAR-1 (when added): Batatia et al., arXiv:2602.19411.
- Note for users: MACE total energies include fitted atomic reference energies (E0s) and are not
  comparable with AIMNet2 absolute energies; relative energies are.

---

## `--calc binding`: the pocket selection (`rcut`, `pocket_extend`, `pocket_fill_gap`)

**Written up in `docs/binding.md`** (the page, the YAML reference section, the nav and the
calculation lists of index.md / usage.md). What is below was the material for it; keep it for
the parts that are summarized rather than explained in full on the page.

### The sphere
- One sphere per protein-ligand **pair**, not per ligand: the bounding box over the
  atoms of **all** ligands / poses of the SDF is built first, and the sphere is its
  centre with radius `R = rcut + d`, where `d` is half the box diagonal.
  `rcut` (default 8 Å) is therefore the distance kept around the ligand region, not
  the radius itself.
- Logged as, e.g., `R = 16.75 A (rcut 8.0 + d 8.75)`.
- Consequence to document: the more the poses are spread out, the larger `d` and the
  larger the pocket. Poses of one binding site give a small `d`; ligands sitting in
  two different sites give a sphere covering both.
- The selection is made **once**, on the input protein, and the same residues are then
  cut from every ligand's own MM-minimized protein, so every ligand of the pair gets
  exactly the same protein atoms in the same order (checked by the test suite).

### `pocket_extend` (default 1) and `pocket_fill_gap` (default 3)
The residues whose atoms fall inside the sphere are only the starting set; two repairs
along the chain follow, so the pocket is chemically sensible rather than a raw
geometric cut:

| step | setting | what it does |
|---|---|---|
| direct hit | - | every residue with at least one atom inside the sphere |
| extension | `pocket_extend: 1` | adds that many residues on **each** side of every selected residue, along the chain (peptide-bond connectivity, per chain segment) |
| gap filling | `pocket_fill_gap: 3` | if two selected stretches are separated by at most that many residues, the gap is filled instead of being left out |

- Why: without them the cut often falls right next to a selected side chain, which
  leaves one-residue islands, more cut bonds and more cap hydrogens, and takes the
  residue's own backbone away from it.
- `pocket_extend: 0` + `pocket_fill_gap: 0` reproduces the plain geometric selection;
  the two numbers below are then equal.

### The two residue counts in the results (`pocket` block)
- `n_residues_in_sphere`: the direct hits, before extension and gap filling.
- `n_residues`: what is actually cut out and used, i.e. after both steps.
- Example from a tyk2 run: `n_residues_in_sphere: 94`, `n_residues: 133` - 39 residues
  of chain-continuity padding. The difference grows with `pocket_extend` and with a
  ragged pocket surface.
- Chain ends of the cut are capped with H along the broken bond (link-atom H, bond
  lengths C 1.09, N 1.01, S 1.34, O 0.96 Å); the cap hydrogens are written next to
  their own residue in the PDB, not appended at the end of the file.

### `notes` in the results
- Per-ligand warnings, normally an empty list. Currently filled only when
  `E_conformation < -0.01 kcal/mol`, i.e. the local minimum ended up above the bound
  structure, which can only be a convergence artefact; the note gives the value and
  the `fmax_conformer` in use. (To decide later: make it an error instead.)

---

## ASE restrained minimization: the FixInternals epsilon (document this prominently)

**For the user documentation of `engine: ase` (`--calc opt`, `--calc binding`) and of LCSE.**

- The torsions of one rotatable bond are restrained as **several dihedrals**: `rdkit_torsions`
  (like the original `get_tors`) builds every heavy-atom combination around the bond, minus
  symmetric duplicates. tyk2's jmc_23 has 11 dihedrals over 6 rotatable bonds, one bond
  carrying three of them. No dihedral is duplicated; they share a central bond, and
  restraining all of them pins the angles at the two central atoms as well as the rotation.
- That makes the constraint set nearly linearly dependent, and ASE's `FixInternals` projection
  then **fails at a tight `epsilon`**: `ValueError: FixInternals.adjust_positions did not
  converge`. The batched engine is unaffected (exact projection, SHAKE-like).
- **It is not a count rule**, which is the part to highlight: 3-nitrotyrosine survives 6
  constraints at epsilon 1e-7 and fails at 7; jmc_23 already fails at 4. Removing the
  redundancy (one dihedral per bond) makes both work at 1e-7. So how tight is too tight
  depends on the geometry's distance from degeneracy, not only on the number of rotatable
  bonds -- a drug-like ligand with 5-10 rotors will usually need a looser epsilon.
- **The workaround, in both engines' code:** retry with `epsilon` x10, up to 7 attempts
  (`pergamonn_opt_tools/restrained_min_performer.py` has always done this for `--calc opt`;
  `pergamonn_binding/calc_binding.py` does it since this round, and reports the epsilon used
  as `bound.ase_epsilon`). Measured on the test ligands:

  | molecule | dihedrals / rotatable bonds | epsilon needed | torsions held to |
  |---|---|---|---|
  | 3-nitrotyrosine | 7 / 4 | 1e-6 (2nd attempt) | 3e-07 deg |
  | tyk2 jmc_23 | 11 / 6 | 1e-2 (6th attempt) | 1.8e-03 deg |
  | tyk2 ejm_49 | 11 / 6 | 1e-2 (6th attempt) | 6.8e-03 deg |
  | lcse 5RP_6MC0 | 14 / 6 | 1e-1 (7th attempt) | 8e-03 deg |

- **What to warn users about:** a loose epsilon still holds the torsions inside the default
  `restrain_tol_deg` of 0.01 deg in every case measured, but 5RP at 8e-03 and ejm_49 at
  6.8e-03 are close to it. So with `engine: ase` on a flexible ligand the restraints are held
  about four orders of magnitude less tightly than with `engine: batched` (1e-07 deg), the
  structure around them relaxes slightly more, and the bound energies differ accordingly
  (0.02-0.14 A heavy-atom RMSD between the engines on the tyk2 ligands). The results always
  carries `bound.torsion_max_dev_deg` and `bound.ase_epsilon`, and a note appears when the
  deviation exceeds `restrain_tol_deg`. **Recommend `engine: batched` for flexible ligands**
  and keep ASE for cross-checks and small molecules.
- **The recommendation the documentation should give: use the default `engine: batched`, not
  `engine: ase`.** The batched engine holds the restraints exactly (SHAKE-like projection, no
  epsilon to tune and no retries), takes every molecule of a file in one batch, and runs on a
  GPU; ASE works one molecule at a time on the CPU and, on a flexible ligand, ends up holding
  the torsions four orders of magnitude less tightly. `engine: ase` is there to cross-check the
  batched engine and for small molecules -- say so wherever the engine is documented
  (`--calc opt`, `--calc binding`, the YAML reference), and keep `batched` as the default in
  every example.
- Still open: whether to offer `one dihedral per rotatable bond` as an ASE restraint mode. It
  converges at the tightest epsilon, but it is a different restraint (the other dihedrals about
  the bond drift up to 10 deg), so the two engines would no longer compute the same thing.

---

## Units (`pergamonn_utilities/units.py`)

- **One place for every conversion factor.** No module writes a conversion number of its own
  any more; `units.py` holds them and the rest of the package imports from it. The `units`
  test suite fails if a literal appears anywhere else (it greps the package), which is how the
  rule stays true.
- **Values: CODATA 2018, hard-coded on purpose.** `ase.units` and `scipy.constants` follow
  whichever CODATA edition that version adopted (scipy moved to CODATA 2022), so taking the
  factors from them would move published energies in the last digits after a dependency
  upgrade. The suite compares against both to 1e-7 instead, as a typo check.
- **The units PergamoNN works in:** coordinates angstrom, model energies eV, model forces
  eV/angstrom (so `fmax` / `frms` of every optimizer are eV/angstrom), results reported in
  hartree with kcal/mol for differences, and the MM step in kJ/mol through OpenMM's own
  `openmm.unit` objects (no manual factor).
- **A model in other units** (bohr coordinates, hartree energies -- a QM-style interface, some
  foundation models): its registry entry gets

      units:
        length: bohr        # default angstrom
        energy: hartree     # default eV

  and `pergamonn_mlip.engrad.EnGrad_Units` wraps it: coordinates are converted on the way in,
  energy and forces on the way out, so nothing above the wrapper changes. Without the block a
  model is angstrom / eV and nothing is converted, which is every model in the registry today.
  The force factor is the one to get right: hartree/bohr -> eV/angstrom is
  HARTREE2EV / BOHR2ANGSTROM = 51.422..., not HARTREE2EV. The neighbour-list wrapper's Coulomb
  cutoff (15 A) is converted into the model's length unit as well.
- **The dashboard** is a standalone HTML page with its own JavaScript copy of HARTREE2KCAL;
  `test/dashboard.py` writes it into the page from `units.py` (`@@H2K@@`), so there is still
  one source.

---

## Planned: XYZ input (not implemented)

The ligand readers take SDF only: `in_sdf`, or every `*.sdf` of the input folder,
read with RDKit's `SDMolSupplier`. The charge of each molecule comes from the file,
as the sum of the formal charges RDKit reads from the SDF charge block
(`Chem.GetFormalCharge`), so the user never has to state it.

XYZ has elements and coordinates and nothing else: no bonds, no formal charges.
So reading it needs two things.

- **The charge must be given by the user**, per molecule. An XYZ file carries no
  charge, and guessing it from the geometry is not reliable: the NNPs take the total
  charge as an input, and a wrong charge gives a wrong energy silently, with no
  warning anywhere. So an XYZ input without a charge has to stop with `@ ERROR`,
  not default to 0. Needs a key for it (a scalar for one molecule, a list or a
  mapping of file/title to charge for several), and a decision on multi-molecule
  (multi-frame) XYZ files, where each frame needs its own charge.
- **Bond perception**, for everything downstream that needs a molecule graph rather
  than a point cloud: `structure_valid` (the bond/clash check), MMFF
  pre-optimization in `--calc pes`, the SDF writers, and the atom indices the
  restraint keys refer to. Options: RDKit's `DetermineBonds`
  (`rdDetermineBonds.DetermineBondsWithoutHydrogens` / `DetermineConnectivity`,
  which takes the charge as an argument), or distance-based connectivity like
  `pergamonn_protein_tools.pocket` already uses for the pocket. The pure NNP paths
  (`--calc instant`, single points) need only elements, coordinates and the charge,
  so XYZ could be enabled there first and for the paths that need a graph later.

Note the plan is per molecule, not per calculation: `--calc binding` reads the
protein as PDB and the ligands as SDF, so an XYZ ligand there would still need the
charge key, while the protein side is unaffected.

---

## Planned calculation types (not implemented)

Moved here from the `--calc` help text of `pergamonn.py`, which now lists only the five
types that work (binding, lcse, opt, instant, pes). The branches for `extract`, `combine`,
`MMmin` and `parametrize` were removed as well: they imported modules that are not part of
this package (`pergamonn_protein_tools.extract_subprot`, `amber_openmm_tools`,
`pergamonn_parametrize`), so they could only stop with a ModuleNotFoundError. `extract` is
now a step of `--calc binding` (the pocket selection); `MMmin` is its MM step (OpenMM, not
amber/sander); `combine` is not needed, the protein and the ligands are read separately.
An unknown `--calc` now stops with `@ ERROR` instead of doing nothing.

The original notes, verbatim:

```
           * extract for extracting substructure 
               (WORKS BUT I NEED TO FIND SMARTER WAY TO CAPPED PDB WRITING) 
               part of pergamonn_protein_tools  
           * instant for instantaneous energies. Allows doing;
                + QBC (FOR GAS MODELS)
                + GAS
                + CPCM
                + SOLVATION ENERGY (E_CPCM - E_GAS)
                Outputs a json file and sdf file for inputs which has 
                information about energies and predicted charges (per model)   
                
           * combine for combining protein PDB with ligands. 
             It uses amber-openmm combo to do it.
               NEEDS TESTING    
               will be part of pergamonn_protein_tools or amber_openmm_tools
           * MMmin to perform minimization with amber. 
               NEEDS TESTING
               part of amber_openmm_tools. I may remove this later but keeping it for now
           * sim to perform simulation 
               HAVE CODE FOR ASE BUT ISNT IMPLEMNTATED YET
               will be part of pergamonn_sim ???
               need to implement all options for thermostate barostat etc         
           * pes scan bonds/angles/dihedrals. 
               HAVE CODE BUT ISNT IMPLEMNTATED YET
               will be part of pergamonn_opt_tools
           * parametrize for parametrizing dihedrals for MD
               HAVE CODE BUT ISNT IMPLEMNTATED YET, AND IT NEEDS TESTS
               not exists but will be part of pergamonn_parametrize
           * charge for partial charges of atoms
               HAVE CODE BUT ISNT IMPLEMNTATED YET
               will be part of pergamonn_utilities (or opt_tools ?)
           * opt for optimization (full/torsional restrains)
               HAVE REQUIRED MODULES ALREADY, NEED TO IMPLEMENT THE OPTION   
               will be part of pergamonn_opt_tools
           * global for global minima search 
               (almost same with auto3d but since I have machinery I will add option,
                and maybe in log file I can say 
                using machinery that is tested for ligand strain 
                but for a more detailed search check auto3d)
               HAVE REQUIRED MODULES ALREADY, NEED TO IMPLEMENT THE OPTION  
               will be part of pergamonn_opt_tools  
           * nngbsa (?) for averaging interaction energy and/or binding free energy
               NEED TO CHECK      
               will be part of pergamonn_binding
           * mlmm THIS IS STILL UNDER DEVELOPMENT
               will be part of ??? maybe pergamonn_mlmm
           * reaction
               WHEN REACTION POTENTIAL IS DEVELOPED
               MAYBE WILL DO SOMETHING LIKE UMBRELLA SAMPLING ???
           * solvation for solvation energy
               CURRENTLY I DO THIS BY AIMNET CPCM AND GAS MODELS 
               WHEN inter IS CALCULATION TYPE
               SO IT IS IMPLICIT SOLVENT. BUT FOR EXPLICIT
               NEED IMPLEMNTING (KINDA LIKE TINKER PAPER)       
               IT CAN GET BETTER WHEN WE HAVE ML/MM TOO
```

---

## Tests (all suites)

`pergamonn --test` (or `bash test/run_all_tests.sh`) runs every suite; `pergamonn --test qbc lcse` some, with
--quick / --clean / --no-ase for QUICK=1 / CLEAN=1 / ASE=0. The bash runner (SUITES='qbc solvation' for some; CLEAN=1, ONLY=pattern,
QUICK=1, ASE=0, PYTHON=..., DASHBOARD=0). Every suite runner (test/<suite>/test_*.sh) uses
test/lib_tests.sh and writes one combined log plus its run in test/tests_dashboard.html (the last
run of each suite only: a rerun replaces it, --keep N for more). No comparison
with earlier runs: checks are self-contained (test/check_results.py: nothing dropped, no errors,
energies finite, charges sum to the molecular charge, QBC ensemble = mean of the members, E_solvation
= E(CPCM) - E(gas) < 0, optimizations converged, restraints held, PES points converged and smooth).

| suite | model(s) | input | what |
|---|---|---|---|
| mlip_models | every registry model | water.sdf (+ lig_test, ethanol for the model checks) | self_test_mlip.py; water single point per model (aimnet2-2025:0, aimnet2-nse, mace-off24, mace-omol-0; aimnet2-pd skipped: no Pd SDF yet); print_energies.py table |
| qbc | aimnet2-2025 members 0-3 | ethanol.sdf | single point with do_qbc |
| instantaneous_props | wb97m ensemble and member 0 | ethanol.sdf / input_files/ (water, ethanol) | single points |
| solvation | b973c gas + b973c_cpcm, ensembles | input_files/ | compute_solvation |
| local_optimization | aimnet2-2025:0; mace-off24, mace-omol-0 | input_files/ | self_test_local_opt.py; local optimization (MACE runs skipped with QUICK=1) |
| restrained_optimization | aimnet2-2025:0 | ethanol.sdf | bond C1-O2, angle C0-C1-O2, dihedral C0-C1-O2-H3, all torsions (none in ethanol: checks that case), batched + ASE twins; compare_engines.py |
| pes_scan_1d | aimnet2-2025:0; mace-off24, mace-omol-0 | hexafluoroacetone.sdf | dihedral O6=C7-C8-F2 at 10 deg: lowest, independent, relaxed, no preopt (lowest, relaxed), penalty constraint, no jitter; angle O6=C7-C8 100-140 deg (aimnet2-2025:0, relaxed); C7-C8 bond 1.4-1.7 A with each MACE model (QUICK skips); two expect_error inputs |
| pes_scan_2d | aimnet2-2025:0, ANI-2x | hexafluoroacetone.sdf | both CF3 rotors, 30 deg (144 points), lowest and relaxed with MMFF preopt (whole suite skipped with QUICK=1) |
| lcse | b973c_cpcm | lcse/input_files | unchanged |

Test YAMLs: every key commented (what it does, its default, why the test uses its value).

---

## YAML keys per calculation type, and which test YAML covers each one

One table per calculation type, listing every key that can be given in a YAML file:

- **column 1** — the key, with the older names still read for it in brackets;
- **column 2** — the test YAMLs that set the key (`<suite>/<file>.yaml`, only the suites that
    run this calculation type), or, when no test sets it, its default and the other values it
    accepts. A key with no default has to be given;
- **column 3** — what the key controls.

The second column doubles as test coverage: a key whose cell shows a default is a key no test
exercises. Counts are given under each heading.

### `--calc instant`

24 keys, 16 of them set by at least one test YAML.

| key | test YAML, or the default when no test sets it | what it controls |
|---|---|---|
| `inp_path` | default: the folder of the config YAML | base folder of the inputs |
| `inp_dir` | default `input_files` | input folder inside `inp_path` |
| `in_sdf` | `instantaneous_props/wb97m_ensemble_file.yaml`, `instantaneous_props/wb97m_single_model0_file.yaml`, `mlip_models/water_aimnet2_2025_m0.yaml`, `mlip_models/water_b973c_cpcm.yaml`, `mlip_models/water_mace_off24.yaml`, `qbc/qbc_aimnet2_2025_file.yaml` | input SDF file(s) of the input folder, comma separated or a YAML list |
| `out_path` | default: the folder of the config YAML | base folder of the outputs |
| `out_dir` | default: the stem of the config YAML | output folder inside `out_path`; every output goes straight into it |
| `logfile` | `instantaneous_props/cross_aimnet2_2025_m0.yaml`, `instantaneous_props/cross_mace_off24.yaml`, `instantaneous_props/wb97m_ensemble_dir.yaml`, `instantaneous_props/wb97m_ensemble_file.yaml` *(+7 more)* | log file, in the output folder |
| `pickle_out` (`json_out`) | `instantaneous_props/cross_aimnet2_2025_m0.yaml`, `instantaneous_props/cross_mace_off24.yaml`, `instantaneous_props/wb97m_ensemble_dir.yaml`, `instantaneous_props/wb97m_ensemble_file.yaml` *(+7 more)* | results pickle, in the output folder |
| `overwrite_pickle` (`overwrite_json`) | `instantaneous_props/cross_aimnet2_2025_m0.yaml`, `instantaneous_props/cross_mace_off24.yaml`, `instantaneous_props/wb97m_ensemble_dir.yaml`, `instantaneous_props/wb97m_ensemble_file.yaml` *(+7 more)* | rewrite the results pickle instead of merging into it |
| `model` | `instantaneous_props/cross_aimnet2_2025_m0.yaml`, `instantaneous_props/cross_mace_off24.yaml`, `instantaneous_props/wb97m_ensemble_dir.yaml`, `instantaneous_props/wb97m_ensemble_file.yaml` *(+7 more)* | model family (`aimnet` = every registry model) |
| `model_name` | `instantaneous_props/cross_aimnet2_2025_m0.yaml`, `instantaneous_props/cross_mace_off24.yaml`, `instantaneous_props/wb97m_ensemble_dir.yaml`, `instantaneous_props/wb97m_ensemble_file.yaml` *(+7 more)* | registry model or alias ([Models](models.md)) |
| `ensemble` | `instantaneous_props/cross_aimnet2_2025_m0.yaml`, `instantaneous_props/wb97m_ensemble_dir.yaml`, `instantaneous_props/wb97m_ensemble_file.yaml`, `instantaneous_props/wb97m_single_model0_dir.yaml` *(+6 more)* | gas ensemble (`False`: member `model_no`) |
| `model_no` | `instantaneous_props/cross_aimnet2_2025_m0.yaml`, `instantaneous_props/wb97m_single_model0_dir.yaml`, `instantaneous_props/wb97m_single_model0_file.yaml`, `mlip_models/water_aimnet2_2025_m0.yaml` | member used with `ensemble: False` |
| `egas` (`Egas`) | `instantaneous_props/cross_aimnet2_2025_m0.yaml`, `instantaneous_props/cross_mace_off24.yaml`, `instantaneous_props/wb97m_ensemble_dir.yaml`, `instantaneous_props/wb97m_ensemble_file.yaml` *(+7 more)* | gas-phase energy |
| `esol` (`Esol`) | `instantaneous_props/cross_aimnet2_2025_m0.yaml`, `instantaneous_props/cross_mace_off24.yaml`, `instantaneous_props/wb97m_ensemble_dir.yaml`, `instantaneous_props/wb97m_ensemble_file.yaml` *(+7 more)* | CPCM energy |
| `do_qbc` | `instantaneous_props/cross_aimnet2_2025_m0.yaml`, `instantaneous_props/cross_mace_off24.yaml`, `instantaneous_props/wb97m_ensemble_dir.yaml`, `instantaneous_props/wb97m_ensemble_file.yaml` *(+7 more)* | the 4 gas members and their standard deviation |
| `compute_solvation` | `solvation/solvation_b973c_cpcm_dir.yaml` | E(CPCM) − E(gas) |
| `write_forces` | default `False` | forces and fmax in the results |
| `device` | `instantaneous_props/cross_aimnet2_2025_m0.yaml`, `instantaneous_props/cross_mace_off24.yaml`, `instantaneous_props/wb97m_ensemble_dir.yaml`, `instantaneous_props/wb97m_ensemble_file.yaml` *(+7 more)* | compute device |
| `gpuid` | default `0` | GPU used with `device: gpu` |
| `batchsize_atoms` | no default | atoms per batch |
| `mult` (`multiplicity`) | no default; int ≥ 1 | spin multiplicity of every molecule |
| `gas_d3_range` | `instantaneous_props/wb97m_ensemble_dir.yaml` | DFT-D3 range of the `.pt` models: the whole sum, or aimnet's 15 Å cutoff |
| `gas_smoothing_fraction` | `instantaneous_props/wb97m_ensemble_dir.yaml` | width of the D3 taper as a fraction of the cutoff; `0.0`: none |
| `gas_lr_coulomb` | `instantaneous_props/wb97m_ensemble_dir.yaml` | long-range Coulomb method of the `.pt` models |

### `--calc opt`

42 keys, 23 of them set by at least one test YAML.

| key | test YAML, or the default when no test sets it | what it controls |
|---|---|---|
| `inp_path` | default: the folder of the config YAML | base folder of the inputs |
| `inp_dir` | default `input_files` | input folder inside `inp_path` |
| `in_sdf` | `restrained_optimization/angle_aimnet2_2025_m0.yaml`, `restrained_optimization/angle_aimnet2_2025_m0_ase.yaml`, `restrained_optimization/bond_aimnet2_2025_m0.yaml`, `restrained_optimization/bond_aimnet2_2025_m0_ase.yaml` *(+12 more)* | input SDF file(s) of the input folder, comma separated or a YAML list |
| `out_path` | default: the folder of the config YAML | base folder of the outputs |
| `out_dir` | default: the stem of the config YAML | output folder inside `out_path`; every output goes straight into it |
| `logfile` | `local_optimization/local_aimnet2_2025_m0_ase.yaml`, `local_optimization/local_aimnet2_2025_m0_dir.yaml`, `local_optimization/local_mace_off24_dir.yaml`, `local_optimization/local_mace_omol_0_dir.yaml` *(+16 more)* | log file, in the output folder |
| `pickle_out` (`json_out`) | `local_optimization/local_aimnet2_2025_m0_ase.yaml`, `local_optimization/local_aimnet2_2025_m0_dir.yaml`, `local_optimization/local_mace_off24_dir.yaml`, `local_optimization/local_mace_omol_0_dir.yaml` *(+16 more)* | results pickle, in the output folder |
| `overwrite_pickle` (`overwrite_json`) | `local_optimization/local_aimnet2_2025_m0_ase.yaml`, `local_optimization/local_aimnet2_2025_m0_dir.yaml`, `local_optimization/local_mace_off24_dir.yaml`, `local_optimization/local_mace_omol_0_dir.yaml` *(+16 more)* | rewrite the results pickle instead of merging into it |
| `model` | `local_optimization/local_aimnet2_2025_m0_ase.yaml`, `local_optimization/local_aimnet2_2025_m0_dir.yaml`, `local_optimization/local_mace_off24_dir.yaml`, `local_optimization/local_mace_omol_0_dir.yaml` *(+16 more)* | model family (`aimnet` = every registry model) |
| `model_name` | `local_optimization/local_aimnet2_2025_m0_ase.yaml`, `local_optimization/local_aimnet2_2025_m0_dir.yaml`, `local_optimization/local_mace_off24_dir.yaml`, `local_optimization/local_mace_omol_0_dir.yaml` *(+16 more)* | registry model or alias ([Models](models.md)) |
| `egas` (`Egas`) | `local_optimization/local_aimnet2_2025_m0_ase.yaml`, `local_optimization/local_aimnet2_2025_m0_dir.yaml`, `local_optimization/local_mace_off24_dir.yaml`, `local_optimization/local_mace_omol_0_dir.yaml` *(+16 more)* |  |
| `esol` (`Esol`) | `local_optimization/local_aimnet2_2025_m0_ase.yaml`, `local_optimization/local_aimnet2_2025_m0_dir.yaml`, `local_optimization/local_mace_off24_dir.yaml`, `local_optimization/local_mace_omol_0_dir.yaml` *(+16 more)* |  |
| `ensemble` | `local_optimization/local_aimnet2_2025_m0_ase.yaml`, `local_optimization/local_aimnet2_2025_m0_dir.yaml`, `local_optimization/local_mace_off24_dir.yaml`, `local_optimization/local_mace_omol_0_dir.yaml` *(+16 more)* | as in instant |
| `model_no` | `local_optimization/local_aimnet2_2025_m0_ase.yaml`, `local_optimization/local_aimnet2_2025_m0_dir.yaml`, `restrained_optimization/angle_aimnet2_2025_m0.yaml`, `restrained_optimization/angle_aimnet2_2025_m0_ase.yaml` *(+14 more)* | as in instant |
| `do_qbc` | `local_optimization/local_aimnet2_2025_m0_ase.yaml`, `local_optimization/local_aimnet2_2025_m0_dir.yaml`, `local_optimization/local_mace_off24_dir.yaml`, `local_optimization/local_mace_omol_0_dir.yaml` *(+16 more)* | each of the 4 members optimizes separately |
| `fmax` | `local_optimization/local_aimnet2_2025_m0_ase.yaml`, `local_optimization/local_aimnet2_2025_m0_dir.yaml`, `local_optimization/local_mace_off24_dir.yaml`, `local_optimization/local_mace_omol_0_dir.yaml` *(+16 more)* | convergence: largest atomic force |
| `frms` | default `0.002`; values: eV/Å | convergence: RMS force |
| `max_iter` | `local_optimization/local_aimnet2_2025_m0_ase.yaml`, `restrained_optimization/nitrotyr_angle_m0.yaml`, `restrained_optimization/nitrotyr_angle_m0_ase.yaml`, `restrained_optimization/nitrotyr_bond_m0.yaml` *(+5 more)* | rounds of `opt_steps` steps |
| `opt_steps` | `restrained_optimization/nitrotyr_angle_m0.yaml`, `restrained_optimization/nitrotyr_angle_m0_ase.yaml`, `restrained_optimization/nitrotyr_bond_m0.yaml`, `restrained_optimization/nitrotyr_bond_m0_ase.yaml` *(+4 more)* | steps per round |
| `device` | `local_optimization/local_aimnet2_2025_m0_ase.yaml`, `local_optimization/local_aimnet2_2025_m0_dir.yaml`, `local_optimization/local_mace_off24_dir.yaml`, `local_optimization/local_mace_omol_0_dir.yaml` *(+16 more)* | compute device |
| `gpuid` | default `0` | GPU used with `device: gpu` |
| `batchsize_atoms` | no default | atoms per batch |
| `restrain` | `local_optimization/local_aimnet2_2025_m0_ase.yaml`, `local_optimization/local_aimnet2_2025_m0_dir.yaml`, `local_optimization/local_mace_off24_dir.yaml`, `local_optimization/local_mace_omol_0_dir.yaml` *(+16 more)* | restrained optimization |
| `restrain_dih` | `restrained_optimization/nitrotyr_tors_sel_m0.yaml`, `restrained_optimization/nitrotyr_tors_sel_m0_ase.yaml`, `restrained_optimization/tors_sel_aimnet2_2025_m0.yaml`, `restrained_optimization/tors_sel_aimnet2_2025_m0_ase.yaml` | dihedrals to hold |
| `restrain_angle` | `restrained_optimization/angle_aimnet2_2025_m0.yaml`, `restrained_optimization/angle_aimnet2_2025_m0_ase.yaml`, `restrained_optimization/nitrotyr_angle_m0.yaml`, `restrained_optimization/nitrotyr_angle_m0_ase.yaml` | angles to hold |
| `restrain_bond` | `restrained_optimization/bond_aimnet2_2025_m0.yaml`, `restrained_optimization/bond_aimnet2_2025_m0_ase.yaml`, `restrained_optimization/nitrotyr_bond_m0.yaml`, `restrained_optimization/nitrotyr_bond_m0_ase.yaml` | bonds to hold |
| `engine` (`restrain_engine`) | `local_optimization/local_aimnet2_2025_m0_ase.yaml`, `restrained_optimization/angle_aimnet2_2025_m0.yaml`, `restrained_optimization/angle_aimnet2_2025_m0_ase.yaml`, `restrained_optimization/bond_aimnet2_2025_m0.yaml` *(+13 more)* | batched \| ase (both local and restrained) |
| `rotor_source` | default `rdkit`; values: `rdkit` / `openeye` | torsion detection for "all torsions" |
| `restrain_k_dih` | default `20.0`; values: eV/rad² | dihedral restraint constant |
| `restrain_k_angle` | default `50.0`; values: eV/rad² | angle restraint constant |
| `restrain_k_bond` | default `50.0`; values: eV/Å² | bond restraint constant |
| `restrain_tol_deg` | default `0.01` | tolerance of angles and dihedrals |
| `restrain_tol_bond` | default `0.0001` | tolerance of bonds |
| `restrain_max_rounds` | default `20` | augmented-Lagrangian rounds |
| `epsilon` | default `1e-07` | ASE `FixInternals` tolerance |
| `keep_aselogs` | default `False` | keep the ASE optimizer logs |
| `ase_optimizer` | default `lbfgs`; values: `lbfgs` / `bfgs` | `engine: ase`: the ASE optimizer |
| `gas_d3_range` | `local_optimization/local_aimnet2_2025_m0_dir.yaml` | DFT-D3 range of the `.pt` models: the whole sum, or aimnet's 15 Å cutoff |
| `gas_smoothing_fraction` | `local_optimization/local_aimnet2_2025_m0_dir.yaml` | width of the D3 taper as a fraction of the cutoff; `0.0`: none |
| `gas_lr_coulomb` | `local_optimization/local_aimnet2_2025_m0_dir.yaml` | long-range Coulomb method of the `.pt` models |
| `check_structures` | default `True` | flag structures with broken or new bonds |
| `mult` (`multiplicity`) | no default; int ≥ 1 | spin multiplicity of every molecule |

### `--calc pes`

53 keys, 27 of them set by at least one test YAML.

| key | test YAML, or the default when no test sets it | what it controls |
|---|---|---|
| `pickle_out` (`json_out`) | `pes_scan_1d/angle_1D_aimnet2_2025_m0.yaml`, `pes_scan_1d/bond_1D_mace_off24.yaml`, `pes_scan_1d/bond_1D_mace_omol_0.yaml`, `pes_scan_1d/expect_error_angle_range.yaml` *(+12 more)* | results pickle, in the output folder |
| `restrain` | default `True` | always on |
| `pes` | default `True` | always on |
| `scan_step` | `pes_scan_1d/angle_1D_aimnet2_2025_m0.yaml`, `pes_scan_1d/bond_1D_mace_off24.yaml`, `pes_scan_1d/bond_1D_mace_omol_0.yaml`, `pes_scan_1d/expect_error_angle_range.yaml` *(+12 more)* | grid step |
| `scan_min_val` | `pes_scan_1d/angle_1D_aimnet2_2025_m0.yaml`, `pes_scan_1d/bond_1D_mace_off24.yaml`, `pes_scan_1d/bond_1D_mace_omol_0.yaml`, `pes_scan_1d/expect_error_angle_range.yaml` *(+12 more)* | first grid value |
| `scan_max_val` | `pes_scan_1d/angle_1D_aimnet2_2025_m0.yaml`, `pes_scan_1d/bond_1D_mace_off24.yaml`, `pes_scan_1d/bond_1D_mace_omol_0.yaml`, `pes_scan_1d/expect_error_angle_range.yaml` *(+12 more)* | last grid value |
| `pes_start` | `pes_scan_1d/angle_1D_aimnet2_2025_m0.yaml`, `pes_scan_1d/bond_1D_mace_off24.yaml`, `pes_scan_1d/bond_1D_mace_omol_0.yaml`, `pes_scan_1d/torsion_1D_independent.yaml` *(+10 more)* | starting structures |
| `pes_preopt` | `pes_scan_1d/angle_1D_aimnet2_2025_m0.yaml`, `pes_scan_1d/bond_1D_mace_off24.yaml`, `pes_scan_1d/bond_1D_mace_omol_0.yaml`, `pes_scan_1d/torsion_1D_independent.yaml` *(+10 more)* | MMFF pre-optimization |
| `pes_max_sweeps` | `pes_scan_1d/torsion_1D_lowest.yaml`, `pes_scan_1d/torsion_1D_lowest_no_preopt.yaml`, `pes_scan_1d/torsion_1D_lowest_penalty.yaml`, `pes_scan_2d/torsion_2D_aimnet2_2025_m0_lowest.yaml`, `pes_scan_2d/torsion_2D_ani_lowest.yaml` | sweeps of `lowest` |
| `pes_improve_tol_kcal` | default `0.01`; values: kcal/mol | improvement threshold of a sweep |
| `pes_plot` | default `True` | PNG plots |
| `pes_constraint` | `pes_scan_1d/torsion_1D_lowest_penalty.yaml` | how the scan coordinates are held |
| `pes_jitter` | `pes_scan_1d/torsion_1D_independent_no_jitter.yaml` | random displacement of the starts (`0` = off) |
| `inp_path` | default: the folder of the config YAML | base folder of the inputs |
| `inp_dir` | default `input_files` | input folder inside `inp_path` |
| `in_sdf` | `pes_scan_1d/angle_1D_aimnet2_2025_m0.yaml`, `pes_scan_1d/bond_1D_mace_off24.yaml`, `pes_scan_1d/bond_1D_mace_omol_0.yaml`, `pes_scan_1d/expect_error_angle_range.yaml` *(+12 more)* | input SDF file(s) of the input folder, comma separated or a YAML list |
| `out_path` | default: the folder of the config YAML | base folder of the outputs |
| `out_dir` | default: the stem of the config YAML | output folder inside `out_path`; every output goes straight into it |
| `logfile` | `pes_scan_1d/angle_1D_aimnet2_2025_m0.yaml`, `pes_scan_1d/bond_1D_mace_off24.yaml`, `pes_scan_1d/bond_1D_mace_omol_0.yaml`, `pes_scan_1d/expect_error_angle_range.yaml` *(+12 more)* | log file, in the output folder |
| `overwrite_pickle` (`overwrite_json`) | `pes_scan_1d/angle_1D_aimnet2_2025_m0.yaml`, `pes_scan_1d/bond_1D_mace_off24.yaml`, `pes_scan_1d/bond_1D_mace_omol_0.yaml`, `pes_scan_1d/expect_error_angle_range.yaml` *(+12 more)* | rewrite the results pickle instead of merging into it |
| `model` | `pes_scan_1d/angle_1D_aimnet2_2025_m0.yaml`, `pes_scan_1d/bond_1D_mace_off24.yaml`, `pes_scan_1d/bond_1D_mace_omol_0.yaml`, `pes_scan_1d/expect_error_angle_range.yaml` *(+12 more)* | model family (`aimnet` = every registry model) |
| `model_name` | `pes_scan_1d/angle_1D_aimnet2_2025_m0.yaml`, `pes_scan_1d/bond_1D_mace_off24.yaml`, `pes_scan_1d/bond_1D_mace_omol_0.yaml`, `pes_scan_1d/expect_error_angle_range.yaml` *(+10 more)* | registry model or alias ([Models](models.md)) |
| `egas` (`Egas`) | `pes_scan_1d/angle_1D_aimnet2_2025_m0.yaml`, `pes_scan_1d/bond_1D_mace_off24.yaml`, `pes_scan_1d/bond_1D_mace_omol_0.yaml`, `pes_scan_1d/expect_error_angle_range.yaml` *(+12 more)* |  |
| `esol` (`Esol`) | `pes_scan_1d/angle_1D_aimnet2_2025_m0.yaml`, `pes_scan_1d/bond_1D_mace_off24.yaml`, `pes_scan_1d/bond_1D_mace_omol_0.yaml`, `pes_scan_1d/torsion_1D_independent.yaml` *(+10 more)* |  |
| `ensemble` | `pes_scan_1d/angle_1D_aimnet2_2025_m0.yaml`, `pes_scan_1d/bond_1D_mace_off24.yaml`, `pes_scan_1d/bond_1D_mace_omol_0.yaml`, `pes_scan_1d/expect_error_angle_range.yaml` *(+12 more)* |  |
| `model_no` | `pes_scan_1d/angle_1D_aimnet2_2025_m0.yaml`, `pes_scan_1d/expect_error_angle_range.yaml`, `pes_scan_1d/expect_error_three_coords.yaml`, `pes_scan_1d/torsion_1D_independent.yaml` *(+8 more)* |  |
| `do_qbc` | `pes_scan_1d/angle_1D_aimnet2_2025_m0.yaml`, `pes_scan_1d/bond_1D_mace_off24.yaml`, `pes_scan_1d/bond_1D_mace_omol_0.yaml`, `pes_scan_1d/expect_error_angle_range.yaml` *(+12 more)* |  |
| `fmax` | `pes_scan_1d/angle_1D_aimnet2_2025_m0.yaml`, `pes_scan_1d/bond_1D_mace_off24.yaml`, `pes_scan_1d/bond_1D_mace_omol_0.yaml`, `pes_scan_1d/torsion_1D_independent.yaml` *(+10 more)* |  |
| `frms` | default `0.002` |  |
| `max_iter` | default `100` |  |
| `opt_steps` | default `50` |  |
| `device` | `pes_scan_1d/angle_1D_aimnet2_2025_m0.yaml`, `pes_scan_1d/bond_1D_mace_off24.yaml`, `pes_scan_1d/bond_1D_mace_omol_0.yaml`, `pes_scan_1d/expect_error_angle_range.yaml` *(+12 more)* | compute device |
| `gpuid` | default `0` | GPU used with `device: gpu` |
| `batchsize_atoms` | no default | atoms per batch |
| `restrain_dih` | `pes_scan_1d/expect_error_three_coords.yaml`, `pes_scan_1d/torsion_1D_independent.yaml`, `pes_scan_1d/torsion_1D_independent_no_jitter.yaml`, `pes_scan_1d/torsion_1D_lowest.yaml` *(+8 more)* | scan coordinates |
| `restrain_angle` | `pes_scan_1d/angle_1D_aimnet2_2025_m0.yaml`, `pes_scan_1d/expect_error_angle_range.yaml` | scan coordinates |
| `restrain_bond` | `pes_scan_1d/bond_1D_mace_off24.yaml`, `pes_scan_1d/bond_1D_mace_omol_0.yaml` | scan coordinates |
| `engine` (`restrain_engine`) | default `batched` | batched \| ase (both local and restrained) |
| `rotor_source` | default `rdkit` | 'rdkit' (default) or 'openeye' (needs a licence) |
| `restrain_k_dih` | default `20.0` | eV/rad^2 |
| `restrain_k_angle` | default `50.0` | eV/rad^2 |
| `restrain_k_bond` | default `50.0` | eV/A^2 |
| `restrain_tol_deg` | default `0.01` |  |
| `restrain_tol_bond` | default `0.0001` | A |
| `restrain_max_rounds` | default `20` |  |
| `epsilon` | default `1e-07` | ASE FixInternals tolerance |
| `keep_aselogs` | default `False` |  |
| `ase_optimizer` | default `lbfgs` | engine: ase -- lbfgs \| bfgs |
| `gas_d3_range` | `pes_scan_1d/torsion_1D_lowest.yaml` | DFT-D3 range of the `.pt` models: the whole sum, or aimnet's 15 Å cutoff |
| `gas_smoothing_fraction` | `pes_scan_1d/torsion_1D_lowest.yaml` | width of the D3 taper as a fraction of the cutoff; `0.0`: none |
| `gas_lr_coulomb` | `pes_scan_1d/torsion_1D_lowest.yaml` | long-range Coulomb method of the `.pt` models |
| `check_structures` | default `True` |  |
| `mult` (`multiplicity`) | no default | spin multiplicity of every molecule (pergamonn_mlip.spin) |

### `--calc lcse`

36 keys, 12 of them set by at least one test YAML.

| key | test YAML, or the default when no test sets it | what it controls |
|---|---|---|
| `inp_path` | default: the folder of the config YAML | base folder of the inputs |
| `inp_dir` | default `input_files` | input folder inside `inp_path` |
| `in_sdf` | `lcse/bad_inputs_local.yaml`, `lcse/expect_error_lcse_type.yaml`, `lcse/expect_error_missing_input.yaml`, `lcse/expect_warning_gas_model.yaml`, `lcse/global_rdkit_lig_test.yaml`, `lcse/local_lig_test.yaml` | input SDF file(s) of the input folder, comma separated or a YAML list |
| `out_path` | default: the folder of the config YAML | base folder of the outputs |
| `out_dir` | default: the stem of the config YAML | output folder inside `out_path`; every output goes straight into it |
| `logfile` | `lcse/bad_inputs_local.yaml`, `lcse/expect_error_lcse_type.yaml`, `lcse/expect_error_missing_input.yaml`, `lcse/expect_warning_gas_model.yaml`, `lcse/global_rdkit_lig_test.yaml`, `lcse/local_lig_test.yaml` | log file, in the output folder |
| `pickle_out` (`json_out`, `out_json`) | `lcse/bad_inputs_local.yaml`, `lcse/expect_error_lcse_type.yaml`, `lcse/expect_error_missing_input.yaml`, `lcse/expect_warning_gas_model.yaml`, `lcse/global_rdkit_lig_test.yaml`, `lcse/local_lig_test.yaml` | results pickle, in the output folder |
| `overwrite_pickle` (`overwrite_json`) | `lcse/bad_inputs_local.yaml`, `lcse/expect_error_lcse_type.yaml`, `lcse/expect_error_missing_input.yaml`, `lcse/expect_warning_gas_model.yaml`, `lcse/global_rdkit_lig_test.yaml`, `lcse/local_lig_test.yaml` | rewrite the results pickle instead of merging into it |
| `keep_conformers` | `lcse/global_rdkit_lig_test.yaml` | write the stage-2 conformers |
| `model` | `lcse/bad_inputs_local.yaml`, `lcse/expect_error_lcse_type.yaml`, `lcse/expect_error_missing_input.yaml`, `lcse/expect_warning_gas_model.yaml`, `lcse/global_rdkit_lig_test.yaml`, `lcse/local_lig_test.yaml` | model family (`aimnet` = every registry model) |
| `model_name` | `lcse/bad_inputs_local.yaml`, `lcse/expect_error_lcse_type.yaml`, `lcse/expect_error_missing_input.yaml`, `lcse/expect_warning_gas_model.yaml`, `lcse/global_rdkit_lig_test.yaml`, `lcse/local_lig_test.yaml` | registry model or alias ([Models](models.md)) |
| `device` | `lcse/bad_inputs_local.yaml`, `lcse/expect_error_lcse_type.yaml`, `lcse/expect_error_missing_input.yaml`, `lcse/expect_warning_gas_model.yaml`, `lcse/global_rdkit_lig_test.yaml`, `lcse/local_lig_test.yaml` | compute device |
| `gpuid` | default `0` | GPU used with `device: gpu` |
| `batchsize_atoms` | no default | atoms per batch |
| `lcse_type` | `lcse/bad_inputs_local.yaml`, `lcse/expect_error_lcse_type.yaml`, `lcse/expect_error_missing_input.yaml`, `lcse/expect_warning_gas_model.yaml`, `lcse/global_rdkit_lig_test.yaml`, `lcse/local_lig_test.yaml` | reference structure |
| `conformer_engine` | `lcse/global_rdkit_lig_test.yaml` | conformer generator |
| `nconf_max` | `lcse/bad_inputs_local.yaml`, `lcse/expect_error_lcse_type.yaml`, `lcse/expect_error_missing_input.yaml`, `lcse/expect_warning_gas_model.yaml`, `lcse/global_rdkit_lig_test.yaml`, `lcse/local_lig_test.yaml` | conformers per unique ligand |
| `conformer_rms` | default `0.3` | RMS pruning |
| `conformer_seed` | `lcse/global_rdkit_lig_test.yaml` | random seed |
| `omega_use_gpu` | default `False` | OMEGA on the GPU |
| `restrain_tol_deg` | default `0.01` | tolerance of the held torsions |
| `opt_steps` | default `50` | steps per round |
| `fmax_1` (`fmax`) | default `0.003`; values: eV/Å | stage-1 convergence |
| `frms_1` (`frms`) | default `0.002`; values: eV/Å | stage-1 convergence |
| `pre_fmax_1` (`pre_fmax`) | default `0.01`; values: eV/Å | stage-1 early removal: force thresholds |
| `pre_frms_1` (`pre_frms`) | default `0.005`; values: eV/Å | stage-1 early removal: force thresholds |
| `pre_emax_1` (`pre_emax`) | default `10.0`; values: kcal/mol | stage-1 early removal: energy above the lowest |
| `emax_1` (`emax`) | default `5.0`; values: kcal/mol | stage-1 window kept |
| `max_iter_1` (`max_iter`) | default `100` | stage-1 rounds |
| `fmax_2` | default `0.0003`; values: eV/Å | stage-2 convergence (also bound and local minimum) |
| `frms_2` | default `0.0002`; values: eV/Å | stage-2 convergence (also bound and local minimum) |
| `pre_fmax_2` | default `0.001`; values: eV/Å | stage-2 early removal: force thresholds |
| `pre_frms_2` | default `0.005`; values: eV/Å | stage-2 early removal: force thresholds |
| `pre_emax_2` | default `3.0`; values: kcal/mol | stage-2 early removal: energy above the lowest |
| `emax_2` | default `2.0`; values: kcal/mol | stage-2 window |
| `max_iter_2` | default `200` | stage-2 rounds |

### `--calc binding`

57 keys, 39 of them set by at least one test YAML.

| key | test YAML, or the default when no test sets it | what it controls |
|---|---|---|
| `inp_path` | default: the folder of the config YAML | base folder of the inputs |
| `inp_dir` | default `input_files` | input folder inside `inp_path` |
| `protein_pdb` | `binding/binding_ase.yaml`, `binding/binding_default.yaml`, `binding/binding_opt_in_pocket.yaml` | one pair |
| `in_sdf` | `binding/binding_ase.yaml`, `binding/binding_default.yaml`, `binding/binding_opt_in_pocket.yaml` | one pair |
| `cofactor_sdf` | no default | one pair |
| `pairs` | `binding/binding_only_inter.yaml` | `[[protein.pdb, ligands.sdf(, cofactor.sdf)], ...]` |
| `out_path` | default: the folder of the config YAML | base folder of the outputs |
| `out_dir` | default: the stem of the config YAML | output folder inside `out_path`; every output goes straight into it |
| `logfile` | `binding/binding_ase.yaml`, `binding/binding_default.yaml`, `binding/binding_only_inter.yaml`, `binding/binding_opt_in_pocket.yaml`, `score/expect_error_no_charge.yaml`, `score/score_default.yaml` | log file, in the output folder |
| `pickle_out` (`json_out`) | `binding/binding_ase.yaml`, `binding/binding_default.yaml`, `binding/binding_only_inter.yaml`, `binding/binding_opt_in_pocket.yaml`, `score/expect_error_no_charge.yaml`, `score/score_default.yaml` | results pickle, in the output folder |
| `overwrite_pickle` (`overwrite_json`) | `binding/binding_ase.yaml`, `binding/binding_default.yaml`, `binding/binding_only_inter.yaml`, `binding/binding_opt_in_pocket.yaml`, `score/expect_error_no_charge.yaml`, `score/score_default.yaml` | rewrite the results pickle instead of merging into it |
| `model` | `binding/binding_default.yaml` | model family (`aimnet` = every registry model) |
| `model_name` | `binding/binding_ase.yaml`, `binding/binding_default.yaml`, `binding/binding_only_inter.yaml`, `binding/binding_opt_in_pocket.yaml` | registry model or alias ([Models](models.md)) |
| `ensemble` | `binding/binding_default.yaml` | gas model: the ensemble, or one member |
| `model_no` | default `0`; bool, int | gas model: the ensemble, or one member |
| `device` | `binding/binding_ase.yaml`, `binding/binding_default.yaml`, `binding/binding_only_inter.yaml`, `binding/binding_opt_in_pocket.yaml` | compute device |
| `gpuid` | `binding/binding_opt_in_pocket.yaml` | GPU used with `device: gpu` |
| `batchsize_atoms` | no default | atoms per batch |
| `gas_d3_range` | `binding/binding_default.yaml` | DFT-D3 range of the `.pt` models: the whole sum, or aimnet's 15 Å cutoff |
| `gas_smoothing_fraction` | `binding/binding_default.yaml` | width of the D3 taper as a fraction of the cutoff; `0.0`: none |
| `gas_lr_coulomb` | `binding/binding_default.yaml` | long-range Coulomb method of the `.pt` models |
| `rcut` | `binding/binding_default.yaml`, `binding/binding_opt_in_pocket.yaml` | pocket sphere: R = `rcut` + half the ligand-box diagonal |
| `pocket_extend` | `binding/binding_default.yaml` | residues added on each side along the chain |
| `pocket_fill_gap` | `binding/binding_default.yaml` | gaps up to this many residues are filled |
| `opt_in_pocket` | `binding/binding_default.yaml`, `binding/binding_only_inter.yaml`, `binding/binding_opt_in_pocket.yaml` | optimize pocket + ligand instead of the ligand alone |
| `free_cutoff` | `binding/binding_opt_in_pocket.yaml` | `opt_in_pocket`: free side chains within this sphere (+ d) |
| `fmax_pocket` | `binding/binding_opt_in_pocket.yaml` | `opt_in_pocket`: convergence of the free atoms |
| `frms_pocket` | `binding/binding_opt_in_pocket.yaml` | `opt_in_pocket`: convergence of the free atoms |
| `engine` | `binding/binding_ase.yaml`, `binding/binding_default.yaml`, `binding/binding_only_inter.yaml`, `binding/binding_opt_in_pocket.yaml` | optimizer (use the default; see [Binding](binding.md#engines-and-devices)) |
| `fmax_conformer` | `binding/binding_ase.yaml`, `binding/binding_default.yaml`, `binding/binding_opt_in_pocket.yaml` | bound and local minimization (`frms`: batched only) |
| `frms_conformer` | `binding/binding_default.yaml`, `binding/binding_opt_in_pocket.yaml` | bound and local minimization (`frms`: batched only) |
| `max_iter` | `binding/binding_ase.yaml`, `binding/binding_default.yaml`, `binding/binding_only_inter.yaml`, `binding/binding_opt_in_pocket.yaml` | largest steps per molecule = `max_iter` × `opt_steps` |
| `opt_steps` | `binding/binding_default.yaml` | largest steps per molecule = `max_iter` × `opt_steps` |
| `restrain_tol_deg` | `binding/binding_default.yaml` | tolerance of the held torsions |
| `epsilon` | `binding/binding_ase.yaml` | `engine: ase`: FixInternals projection threshold |
| `rotor_source` | default `rdkit`; values: `rdkit` / `openeye` | which toolkit finds the torsions held in STEP 3 |
| `perform_mm_min` | default `True` | `False`: the inputs are already minimized, no OpenMM is used ([Binding](binding.md#inputs-that-are-already-minimized-perform_mm_min-false)) |
| `extract_pocket` | `score/expect_error_no_charge.yaml`, `score/score_default.yaml` | `False`: the input PDB is the pocket already; implies `perform_mm_min: False`, and open backbone atoms are capped with H |
| `pocket_residues` | default `[]` | the pocket with `perform_mm_min: False`: `[A:896, A:897, 900]`. Required then, ignored (with a warning) otherwise |
| `protein_charge` | `score/score_default.yaml` | `perform_mm_min: False`: charge of the protein residues of the pocket. Required then |
| `cofactor_charge` | no default; values: int / list | its charge(s); the pocket charge is `protein_charge + cofactor_charge` |
| `cofactor_residue_no` | no default; values: int / list | `perform_mm_min: False`: the cofactor's residue number(s) in the PDB |
| `cofactor_residue_name` | no default; values: name / list | its residue name(s), e.g. `HEM`. Given together with the number(s) |
| `ase_optimizer` | default `lbfgs`; values: `lbfgs` / `bfgs` | `engine: ase`: the ASE optimizer, for the ligand and the pocket alike |
| `only_inter` | `binding/binding_default.yaml`, `binding/binding_only_inter.yaml` | stop after `E_interaction` |
| `mm_device` | `binding/binding_ase.yaml`, `binding/binding_default.yaml`, `binding/binding_only_inter.yaml`, `binding/binding_opt_in_pocket.yaml` | OpenMM platform (independent of `device`) |
| `mm_precision` | default `mixed`; values: `mixed` / `single` / `double` | OpenMM precision (falls back to single) |
| `protein_ff` | `binding/binding_default.yaml` | protein force field of the MM step |
| `ligand_ff` | `binding/binding_default.yaml` | ligand / cofactor force field (`openff-2.x` selectable) |
| `charge_methods` | `binding/binding_default.yaml` | charge methods, in order |
| `implicit` | `binding/binding_default.yaml` | implicit solvent of the MM step |
| `mm_restrain` | `binding/binding_default.yaml` | MM positional restraints |
| `mm_k_restraint` | default `100.0`; values: kJ/mol/nm² | force constant of those restraints |
| `mm_tolerance` | default `10.0`; values: kJ/mol/nm | MM convergence |
| `mm_nsteps` | `binding/binding_ase.yaml`, `binding/binding_default.yaml`, `binding/binding_only_inter.yaml`, `binding/binding_opt_in_pocket.yaml` | MM minimization steps |
| `keep_water` | `binding/binding_default.yaml` | keep the crystal waters |
| `mm_verbose` | default `False` | let the OpenFF / openmmforcefields INFO lines through |

---

## Editing the Markdown pages: previews that match GitHub (tooling note, not page content)

The pages in `docs/` are read in three places (GitHub, the MkDocs site in
`docs_html/`, Read the Docs) and the renderers disagree most on **tables**, which
these pages use heavily. So it is worth writing them next to a preview. Options,
most GitHub-accurate first:

| tool | how | fidelity to GitHub | notes |
|---|---|---|---|
| **grip** | `pipx install grip` (or `pip install grip`), then `grip docs/binding.md` → <http://localhost:6419>, reloads on save | exact | renders through GitHub's own Markdown API, so GFM alerts, tables and task lists come out byte-identical. Needs network; unauthenticated it is rate-limited to 60 renders/hour, `grip --user <you> --pass <token>` lifts that. Edit in any editor; the browser is the preview |
| **VS Code** | open the file, `Cmd+K V` for a side-by-side preview that scroll-syncs with the editor | close | markdown-it, not GitHub's renderer: GFM alerts (`> [!NOTE]`) and some table edge cases differ. The *Markdown Preview Github Styling* extension brings the CSS much closer |
| **Typora / MacDown** | split pane or WYSIWYG | approximate | nicest to write in, furthest from GitHub's exact output |
| **GitHub itself** | edit in the web UI (Preview tab), or press `.` on the repo for `github.dev` | exact | means working in the browser / pushing first |
| **`mkdocs serve`** | <http://127.0.0.1:8000>, live reload | n/a (different target) | this is the check for how the page looks **on the site**, not on GitHub. Run it when touching `mkdocs.yml` or the nav; `mkdocs build` writes `docs_html/` |

Recommendation: **grip** while writing a page (it settles the table questions),
then `mkdocs serve` once before committing, since the site is the other place the
same Markdown has to look right.

A one-off GitHub-style preview of every page in `docs/` was also generated in
this session (left/right file strip, GitHub CSS, light and dark); it is a
snapshot, not an editor, so for day-to-day editing use one of the tools above.
