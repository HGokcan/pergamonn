# Changes from the original code

What is new or different in this version of PergamoNN compared with the original
`pergamonn-main` code.

## Package and command line

- **Installation.** PergamoNN is an installable package: `pip install -e .`, run by
    `environment.yml`, gives the `pergamonn` command.
- **Tests.** `pergamonn --test` runs the test suites, with `--quick`, `--clean` and
    `--no-ase`.
- **Renamed calculation type.** `--calc strain` is now `--calc lcse`, and the package
    `pergamonn_strain` is now `pergamonn.lcse`. `--calc strain` stops with a message pointing
    to `lcse`.
- **Settings are checked first.** Settings are validated before any model is loaded.

    - Invalid values stop with `@ ERROR`.
    - Unknown or ignored keys are reported as `@ WARNING`.

## Models

- **The registry.** Models are selected by name from `mlip_models/registry.yaml`. Files are
    downloaded on first use and checked against their sha256. Before this, files had to be
    copied by hand into `aimnet_models/`.
- **New default gas model.** `aimnet2-2025`. The AIMNet2 gas models now use the `.pt` files
    run by the `aimnet` package, instead of the TorchScript `.jpt` files.
- **New models:**

    - AIMNet2-NSE (open-shell, spin multiplicity);
    - AIMNet2-Pd (CPCM, THF);
    - MACE-OFF24 and MACE-OMOL-0;
    - ANI-2x through the same interface.

- **Model checks.** Every model checks elements, charge and spin multiplicity. Molecules
    that fail are left out of that model and reported, instead of crashing the run or giving
    meaningless energies.
- **Logs.** Every log states the solvent (`water (CPCM)`, `THF (CPCM)`,
    `none (gas phase)`), and prints a licence warning for MACE models.
- **One model interface.** The batched engines and the ASE engine use the same model
    wrapper, so they compute the same potential.
- **A single member is labelled with its number.** `--calc instant` with
    `ensemble: False` now writes `E_<model>_gas_<n>_hartrees` (and `atomic_charges_<model>_gas_<n>`)
    instead of the ensemble's `E_<model>_gas_hartrees`, as `--calc opt` and `--calc pes` already
    did. Results written before this change keep the old key.
- **Four path keys, one output folder.** `inp_path` / `inp_dir` say where the inputs come
    from (default: `input_files` next to the config YAML) and `out_path` / `out_dir` where the
    outputs go (default: the stem of the config YAML next to it), the same in every calculation
    type. Every output -- the results pickle, the log, the structures and the plots -- is
    written straight into that one folder; the old `min_dir`, `structures_dir` subfolders are
    gone. `parentdir`, `inpdir` and `savedir` are still read, with a warning
    ([Running PergamoNN](usage.md#paths)).
- **Protonation states are read from the side chains.** The formal charge of a pocket residue
    comes from the hydrogens that are there, not from the residue name: a histidine named `HIS`
    is typed HID, HIE or HIP from its ring hydrogens, and the same holds for `ASH`, `GLH`,
    `LYN`, `AR0`, `CYM`, `CYX`, `TYM` and deprotonated serine or threonine. The original code
    read ARG as +1 and TYR, SER and THR as neutral whatever hydrogens the file had. The log
    lists the residues whose state differs from their name
    ([Binding](<binding.md#inputs-that-are-already-minimized-perform_mm_min-false>)).
- **Long-range terms are set by PergamoNN.** The dispersion and long-range Coulomb energies of
    the `.pt` models are added by `aimnet`, which by default cuts DFT-D3 off at 15 Å with a
    taper from 12 Å. That cutoff does not cancel in an interaction energy over a protein
    pocket, so `gas_d3_range` (default `full`: the whole sum), `gas_smoothing_fraction`
    (default `0.0`: no taper) and `gas_lr_coulomb` (default `simple`) now ask aimnet for the
    settings PergamoNN wants, in every calculation type
    ([Models](models.md#long-range-terms-dispersion-and-coulomb)). The original code left
    aimnet's defaults in place, so absolute and interaction energies from it are not comparable
    with these; `gas_d3_range: default` with `gas_smoothing_fraction: 0.2` reproduces them.

## Calculations

- **The results file is a pickle.** Every calculation type writes `pickle_out` in its output folder, a
    pickle of plain python objects (dicts, lists, floats, strings, `None`), instead of the JSON
    the original code wrote; the default name is `pergamonn_<calc>_results.pkl`. The old keys
    `json_out` and `overwrite_json` are still read as `pickle_out` and `overwrite_pickle`.
- **Every log says where it ran, and how long each part took.** After the settings block each
    log has an `ENVIRONMENT` section (machine, CPU, memory, python, torch devices, package
    versions) and ends with a `TIMINGS` table of the parts of the run; both are also kept in
    the results file under `timings`. The parts are named in one list,
    `pergamonn/utilities/benchmark.py`, and timed by wrapping those functions at run start,
    so no calculation code contains a timer.
- **Nothing is dropped.** Every input molecule and every PES grid point is kept in the
    outputs, with its error if it failed.
- **QBC in `--calc instant`.** The ensemble is computed as the mean of the four members,
    instead of evaluating the same networks twice.
- **`--calc opt`.**

    - The batched restrained optimizer holds dihedrals, angles and bonds, using
        augmented-Lagrangian restraints and an exact projection.
    - The ASE engine is kept for comparison.

- **`--calc pes`** was rewritten:

    - all points of all molecules run in one batch;
    - exact constraints;
    - the `pes_start` modes `independent`, `relaxed` and `lowest`;
    - MMFF pre-optimization;
    - symmetry-breaking jitter;
    - periodic grids;
    - QBC;
    - 1D and 2D plots.

- **`--calc lcse`:**

    - local and global LCSE;
    - unique ligands by canonical isomeric SMILES instead of InChIKey;
    - the local minima are added to the conformer pool;
    - the two-stage protocol with early removal, in one batch for all ligands;
    - RDKit (default) or OMEGA conformers.

- **The SDF reader** no longer merges an entry into the next one when the blank line before
    `$$$$` is missing.

## Bugs of the original PES code (fixed)

- A bond scan did not hold the bond: C7–C8 was 1.264 Å at a 1.00 Å target. A 2D bond scan
    restrained the second bond with the atoms of the first.
- Invalid or impossible points were dropped silently. In the 30–60° angle scan, the plot
    script then crashed with a `KeyError`.
- Molecules in the same file overwrote each other.
- A float `scan_step` crashed `range()`; 3 coordinates gave a `NameError`.
- The ±180° point was computed twice: 37 × 37 = 1369 points instead of 36 × 36 = 1296.
- QBC was not handled.
- Every grid point was a separate ASE run; they are now one batch.

## Tests

- **New suites.** The test suites were rebuilt around small molecules (water, ethanol,
    hexafluoroacetone; drug-like ligands for LCSE).
- **Self-contained checks.** The tests check consistency (no comparison with earlier runs).
- **Commented YAMLs.** Every test YAML is fully commented.
- **The dashboard.** `test/tests_dashboard.html` collects the last run of every suite (a rerun replaces it).
