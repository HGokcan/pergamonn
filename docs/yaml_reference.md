# YAML reference

Every key read by each calculation type, with its default. Unknown keys are reported in the
log and ignored. Explanations are on the page of each calculation type.

## Keys shared by every calculation type

| key | type | default | meaning |
|---|---|---|---|
| `in_path` | path | folder of the config YAML | base folder of the inputs |
| `in_dir` | path | `input_files` | input folder inside `in_path` |
| `out_path` | path | folder of the config YAML | base folder of the outputs |
| `out_dir` | path | stem of the config YAML | output folder inside `out_path`; every output goes straight into it |
| `in_mol` | file(s) | every `*.sdf` of the input folder | input file(s) of the input folder, comma separated or a YAML list; SDF, XYZ or SMILES ([Input files](inputs.md)). `in_sdf` is the old name and still works |
| `charge` | int or map | from each molecule | XYZ input only: the charge of every molecule, or a mapping of file name to charge; given together with `mult`. Reported and ignored for SDF and SMILES, which state their own ([Input files](inputs.md)) |
| `in_charges` | file | none | XYZ input only: a YAML mapping each input file to its charge and multiplicity, `acetate.xyz: {charge: -1, mult: 1}`; when given, `charge` and `mult` are ignored |
| `logfile` | file | none (terminal) | log file, in the output folder |
| `pickle_out` | file | per type (below) | results pickle, in the output folder |
| `overwrite_pickle` | bool | `False` | rewrite the results pickle instead of merging into it |
| `json_out`, `overwrite_json` | | | the old names of the two keys above, still read |
| `model` | `aimnet` / `ani` | `aimnet` | model family (`aimnet` = every registry model) |
| `model_name` | name | `aimnet2-2025` (lcse: `b973c`) | registry model or alias ([Models](models.md)) |
| `device` | `cpu` / `gpu` / `cuda` / `cuda:N` | `cpu` | compute device |
| `gpuid` | int | `0` | GPU used with `device: gpu` |
| `batchsize_atoms` | int | CPU: 1024 per GB of RAM; GPU: 24576 | atoms per batch |
| `gas_d3_range` | `full` / `default` | `full` | DFT-D3 range of the `.pt` models: the whole sum, or aimnet's 15 Å cutoff |
| `gas_smoothing_fraction` | 0 ≤ *f* < 1 | `0.0` | width of the D3 taper as a fraction of the cutoff; `0.0`: none |
| `gas_lr_coulomb` | `simple` / `dsf` / `ewald` / `pme` | `simple` | long-range Coulomb method of the `.pt` models |

The three `gas_*` keys apply to the AIMNet2 `.pt` models, whose dispersion and Coulomb
terms are added by `aimnet`; a `.jpt` model (AIMNet2-CPCM) and ANI-2x carry or lack their
own and ignore them. The defaults need not be given
([Models](models.md#long-range-terms-dispersion-and-coulomb)).

## `--calc instant`

[Single points](instant.md). `pickle_out` default: `pergamonn_instantaneous_results.pkl`.

| key | type | default | meaning |
|---|---|---|---|
| `ensemble` | bool | `True` | gas ensemble (`False`: member `model_no`) |
| `model_no` | 0–3 | `0` | member used with `ensemble: False` |
| `Egas` (`egas`) | bool | `True` | gas-phase energy |
| `Esol` (`esol`) | bool | `False` | CPCM energy |
| `do_qbc` | bool | `False` | the 4 gas members and their standard deviation |
| `compute_solvation` | bool | `False` | E(CPCM) − E(gas) |
| `write_forces` | bool | `False` | forces and fmax in the results |
| `mult` (`multiplicity`) | int ≥ 1 or map | from each molecule | spin multiplicity: for SDF, the molecules whose file states none; for XYZ, every molecule or a mapping of file name to value, given together with `charge` ([Input files](inputs.md)) |

## `--calc opt`

[Optimization](opt.md). `pickle_out` default: `pergamonn_optimization_results.pkl`.

| key | type | default | meaning |
|---|---|---|---|
| `ensemble`, `model_no` | | `True`, `0` | as in instant |
| `Egas`, `Esol` | bool | `True`, `False` | gas or CPCM potential (not both) |
| `do_qbc` | bool | `False` | each of the 4 members optimizes separately |
| `single_model` | bool | — | old key, accepted and ignored |
| `fmax` | eV/Å | `0.003` | convergence: largest atomic force |
| `frms` | eV/Å | `0.002` | convergence: RMS force |
| `max_iter` | int | `100` | rounds of `opt_steps` steps |
| `opt_steps` | int | `50` | steps per round |
| `restrain` | bool | `False` | restrained optimization |
| `restrain_dih` | list of 4-index lists | — | dihedrals to hold |
| `restrain_angle` | list of 3-index lists | — | angles to hold |
| `restrain_bond` | list of 2-index lists | — | bonds to hold |
| `restrain_engine` | `batched` / `ase` | `batched` | restrained optimizer |
| `rotor_source` | `rdkit` / `openeye` | `rdkit` | torsion detection for "all torsions" |
| `restrain_k_dih` | eV/rad² | `20` | dihedral restraint constant |
| `restrain_k_angle` | eV/rad² | `50` | angle restraint constant |
| `restrain_k_bond` | eV/Å² | `50` | bond restraint constant |
| `restrain_tol_deg` | degrees | `0.01` | tolerance of angles and dihedrals |
| `restrain_tol_bond` | Å | `1e-4` | tolerance of bonds |
| `restrain_max_rounds` | int | `20` | augmented-Lagrangian rounds |
| `epsilon` | | `1e-7` | ASE `FixInternals` tolerance |
| `ase_optimizer` | `lbfgs` / `bfgs` | `lbfgs` | `engine: ase`: the ASE optimizer |
| `keep_aselogs` | bool | `False` | keep the ASE optimizer logs |
| `check_structures` | bool | `True` | flag structures with broken or new bonds |
| `mult` (`multiplicity`) | int ≥ 1 or map | from each molecule | spin multiplicity: for SDF, the molecules whose file states none; for XYZ, every molecule or a mapping of file name to value, given together with `charge` ([Input files](inputs.md)) |

## `--calc pes`

[PES scans](pes.md). Every `--calc opt` key except `rotor_source`, `epsilon`, `keep_aselogs`
and `ase_optimizer` (the scans have no ASE path), plus the keys below. `pickle_out` default: `pergamonn_pes_results.pkl`;


| key | type | default | meaning |
|---|---|---|---|
| `restrain_dih` / `restrain_angle` / `restrain_bond` | 1 or 2 index lists | required | scan coordinates |
| `scan_min_val` | number or list | required | first grid value |
| `scan_max_val` | number or list | required | last grid value |
| `scan_step` | number or list | required | grid step |
| `pes_start` | `independent` / `relaxed` / `lowest` | `lowest` | starting structures |
| `pes_max_sweeps` | int | `3` | sweeps of `lowest` |
| `pes_improve_tol_kcal` | kcal/mol | `0.01` | improvement threshold of a sweep |
| `pes_preopt` | `mmff` / `None` | `mmff` | MMFF pre-optimization |
| `pes_jitter` | Å | `0.05` | random displacement of the starts (`0` = off) |
| `pes_constraint` | `exact` / `penalty` | `exact` | how the scan coordinates are held |
| `pes_plot` | bool | `True` | PNG plots |
| `pes`, `restrain` | bool | `True` | always on |

## `--calc lcse`

[LCSE](lcse.md). `pickle_out` default: `pergamonn_lcse_results.pkl`. Always the AIMNet2 CPCM
ensemble; `Egas`, `Esol`, `ensemble`, `do_qbc`, `single_model` and `model_no` are ignored
with a warning, and so are `gas_d3_range`, `gas_smoothing_fraction` and `gas_lr_coulomb` (the
CPCM model carries its own long-range terms).

| key | type | default | meaning |
|---|---|---|---|
| `keep_conformers` | bool | `False` | write the stage-2 conformers |
| `lcse_type` | `global` / `local` | `global` | reference structure |
| `conformer_engine` | `rdkit` / `omega` | `rdkit` | conformer generator |
| `nconf_max` | int | `1000` | conformers per unique ligand |
| `conformer_rms` | Å | `0.3` | RMS pruning |
| `conformer_seed` | int | `42` | random seed |
| `omega_use_gpu` | bool | `False` | OMEGA on the GPU |
| `restrain_tol_deg` | degrees | `0.01` | tolerance of the held torsions |
| `opt_steps` | int | `50` | steps per round |
| `fmax_1`, `frms_1` | eV/Å | `0.003`, `0.002` | stage-1 convergence |
| `pre_fmax_1`, `pre_frms_1` | eV/Å | `0.01`, `0.005` | stage-1 early removal: force thresholds |
| `pre_emax_1` | kcal/mol | `10` | stage-1 early removal: energy above the lowest |
| `emax_1` | kcal/mol | `5` | stage-1 window kept |
| `max_iter_1` | int | `100` | stage-1 rounds |
| `fmax_2`, `frms_2` | eV/Å | `0.0003`, `0.0002` | stage-2 convergence (also bound and local minimum) |
| `pre_fmax_2`, `pre_frms_2` | eV/Å | `0.001`, `0.005` | stage-2 early removal: force thresholds |
| `pre_emax_2` | kcal/mol | `3` | stage-2 early removal: energy above the lowest |
| `emax_2` | kcal/mol | `2` | stage-2 window |
| `max_iter_2` | int | `200` | stage-2 rounds |

Old keys of the original strain code:

| old key | read as |
|---|---|
| `fmax`, `frms`, `pre_fmax`, `pre_frms`, `pre_emax`, `emax`, `max_iter` | the stage-1 keys (`fmax_1`, ...) |
| `out_json` | `pickle_out` |
| `workdir`, `bound_dir`, `global_dir`, `local_dir`, `confdir`, `epsilon`, `keep_aselogs`, `clean_conf`, `clean_all`, `conformer_device`, `calc_type`, `write_strain_json` | ignored |

## `--calc binding`

[Binding energy proxy](binding.md). `pickle_out` default: `pergamonn_binding_results.pkl`.
The gas model is `model_name`; the CPCM model is always `b973c_cpcm`, and `b973c_cpcm_nb`
with `opt_in_pocket: True`.

| key | type | default | meaning |
|---|---|---|---|
| (the input folder) | | `input_files` | its `<name>_protein.pdb` + `<name>_ligands.sdf` [+ `<name>_cofactor.sdf`] pairs are used when no file is named |
| `protein_pdb`, `in_mol`, `cofactor_sdf` | files | — | one pair |
| `pairs` | list | — | `[[protein.pdb, ligands.sdf(, cofactor.sdf)], ...]` |
| `ensemble`, `model_no` | bool, int | `True`, `0` | gas model: the ensemble, or one member |
| `rcut` | Å | `8.0` | pocket sphere: R = `rcut` + half the ligand-box diagonal |
| `pocket_extend` | int | `1` | residues added on each side along the chain |
| `pocket_fill_gap` | int | `3` | gaps up to this many residues are filled |
| `opt_in_pocket` | bool | `False` | optimize pocket + ligand instead of the ligand alone |
| `free_cutoff` | Å | `3.0` | `opt_in_pocket`: free side chains within this sphere (+ d) |
| `fmax_pocket`, `frms_pocket` | eV/Å | `0.01`, `0.005` | `opt_in_pocket`: convergence of the free atoms |
| `engine` | `batched` / `ase` | `batched` | optimizer (use the default; see [Binding](binding.md#engines-and-devices)) |
| `fmax_conformer`, `frms_conformer` | eV/Å | `0.03`, `0.015` | bound and local minimization (`frms`: batched only) |
| `max_iter`, `opt_steps` | int | `500`, `50` | largest steps per molecule = `max_iter` × `opt_steps` |
| `restrain_tol_deg` | degrees | `0.01` | tolerance of the held torsions |
| `epsilon` | float | `1.0e-7` | `engine: ase`: FixInternals projection threshold |
| `ase_optimizer` | `lbfgs` / `bfgs` | `lbfgs` | `engine: ase`: the ASE optimizer, for the ligand and the pocket alike |
| `rotor_source` | `rdkit` / `openeye` | `rdkit` | which toolkit finds the torsions held in STEP 3 |
| `perform_mm_min` | bool | `True` | `False`: the inputs are already minimized, no OpenMM is used ([Binding](binding.md#inputs-that-are-already-minimized-perform_mm_min-false)) |
| `extract_pocket` | bool | `True` | `False`: the input PDB is the pocket already; implies `perform_mm_min: False`, and open backbone atoms are capped with H |
| `pocket_residues` | list | — | the pocket with `perform_mm_min: False`: `[A:896, A:897, 900]`. Required then, ignored (with a warning) otherwise |
| `protein_charge` | int | — | `perform_mm_min: False`: charge of the protein residues of the pocket. Required then |
| `cofactor_residue_no` | int / list | `None` | `perform_mm_min: False`: the cofactor's residue number(s) in the PDB |
| `cofactor_residue_name` | name / list | `None` | its residue name(s), e.g. `HEM`. Given together with the number(s) |
| `cofactor_charge` | int / list | `0` | its charge(s); the pocket charge is `protein_charge + cofactor_charge` |
| `only_inter` | bool | `False` | stop after `E_interaction` |
| `protein_ff` | name | `ff14sb` | protein force field of the MM step |
| `ligand_ff` | name | `gaff-2.11` | ligand / cofactor force field (`openff-2.x` selectable) |
| `charge_methods` | list | `[nagl, am1bcc]` | charge methods, in order |
| `implicit` | `obc2` / `none` | `obc2` | implicit solvent of the MM step |
| `mm_restrain` | `backbone` / `heavy` / `none` | `backbone` | MM positional restraints |
| `mm_k_restraint` | kJ/mol/nm² | `100` | force constant of those restraints |
| `mm_nsteps` | int | `1000` | MM minimization steps |
| `mm_tolerance` | kJ/mol/nm | `10` | MM convergence |
| `mm_device` | `auto` / `cpu` / `gpu` / ... | `auto` | OpenMM platform (independent of `device`) |
| `mm_precision` | `mixed` / `single` / `double` | `mixed` | OpenMM precision (falls back to single) |
| `keep_water` | bool | `False` | keep the crystal waters |
| `mm_verbose` | bool | `False` | let the OpenFF / openmmforcefields INFO lines through |

## Environment variables

| variable | meaning |
|---|---|
| `PERGAMONN_MLIP_DIR` | folder of the model files (default: `mlip_models/` of the package) |
| `OE_LICENSE` | OpenEye licence file (`rotor_source: openeye`, `conformer_engine: omega`) |
