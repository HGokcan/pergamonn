# Binding energy proxy: `--calc binding`

`--calc binding` estimates how strongly a ligand binds to a protein, from NNP energies:

**E_binding_proxy = E_interaction + E_desolvation + E_conformation**

It is a **proxy**, not a binding free energy: it is a sum of electronic energy terms, with
**no entropy**, no explicit solvent and no sampling. Use it to rank poses and ligands of the
same system, not as an absolute ΔG.

One run takes a protein and its ligands (several protein–ligand pairs are allowed) and does
everything in one go, in memory: MM minimization, the pocket, the bound conformation of the
ligand, the three energy terms. Nothing is written until the end.

| term | what it is | model |
|---|---|---|
| `E_interaction` | E(PL) − E(P) − E(L) in the gas phase, at the bound geometry | `model_name` (default `aimnet2-2025`) |
| `E_desolvation` | E_gas(L) − E_CPCM(L) of the bound ligand: the price of taking it out of water | gas model and `b973c_cpcm` |
| `E_conformation` | E_CPCM(bound) − E_CPCM(local minimum): the strain of the bound conformer | `b973c_cpcm` |

`E_desolvation` is positive (desolvating costs energy) and `E_conformation` is positive (the
bound conformer sits above its own minimum); `E_interaction` is negative for a ligand that
binds. The cofactor, when there is one, is part of **P**.

## Example

```yaml
inpdir: pairs                # <name>_protein.pdb + <name>_ligands.sdf [+ <name>_cofactor.sdf]
model_name: aimnet2-2025     # the gas model; CPCM is always b973c_cpcm (water)
device: cpu                  # cpu | gpu | cuda:N
rcut: 8.0                    # pocket: sphere radius = rcut + half the ligand-box diagonal
opt_in_pocket: False         # the default route: the ligand alone, torsions held
savedir: binding_run
logfile: binding_run.log
```

```
pergamonn --calc binding --config binding.yaml
```

## Input

The protein is used **as it is**: its hydrogens decide the protonation states, and its chain
ends must be NH₃⁺ / COO⁻ (or ACE / NME caps), otherwise the run stops. Ligands come with
explicit hydrogens.

Three ways to say what to compute, in this order of precedence:

| keys | what it reads |
|---|---|
| `inpdir` | every `<name>_protein.pdb` with its `<name>_ligands.sdf` (and `<name>_cofactor.sdf`, if present) in that folder |
| `protein_pdb` + `in_sdf` (+ `cofactor_sdf`) | one pair |
| `pairs` | a list: `[[protein.pdb, ligands.sdf]]`, or `[[protein.pdb, ligands.sdf, cofactor.sdf]]` |

Paths are relative to `parentdir` (default: the folder you run from). The protein file names
must be unique: they name the outputs, with a trailing `_protein` removed
(`tyk2_protein.pdb` → `tyk2`).

**Cofactors.** Any hetero group in the PDB that is not a ligand, a water or an ion must be
given as an SDF (`cofactor_sdf`, or `<name>_cofactor.sdf`): PERGAMONN takes its bonds,
charge and protonation from that file. A hetero group without one stops the run, so a
cofactor can never be guessed wrongly. Crystal waters are removed (`keep_water: True` keeps
them) and ions are kept.

## How it is computed

### 1. The pocket, once per pair

The box over **all** ligands of the SDF is built first, and the pocket sphere is its centre
with radius **R = `rcut` + d**, where d is half the box diagonal. So `rcut` is the distance
kept around the ligand region, not the radius itself. The more the poses are spread out, the
larger d and the larger the pocket.

The residues whose atoms fall inside the sphere are only the starting set; two repairs along
the chain follow:

| step | setting | what it does |
|---|---|---|
| direct hits | — | every residue with at least one atom inside the sphere |
| extension | `pocket_extend` (1) | adds that many residues on **each** side of every selected residue |
| gap filling | `pocket_fill_gap` (3) | fills a gap of at most that many residues between two selected stretches |

Without them the cut often falls right next to a selected side chain, leaving one-residue
islands, more cut bonds and more cap hydrogens. The results report both counts:
`n_residues_in_sphere` (direct hits) and `n_residues` (what is actually cut out). Setting
both to 0 makes them equal.

The selection is made **once**, on the input protein, and the same residues are then cut from
every ligand's own minimized protein — so every ligand of a pair gets exactly the same
protein atoms in the same order, which is what makes the energies comparable.

### 2. MM minimization (OpenMM)

Each protein–ligand(–cofactor) complex is minimized before the pocket is cut:

- **Protein**: Amber `ff14sb`. **Ligand and cofactor**: GAFF 2.11 (`ligand_ff: openff-2.x`
    selectable), with **NAGL** charges (`openff-gnn-am1bcc-1.0.0.pt`); AM1-BCC through
    sqm/antechamber only if NAGL fails.
- **Implicit solvent**: OBC2 (`implicit: none` for vacuum).
- **Restraints**: the backbone is held with 100 kJ/mol/nm² (`mm_restrain: heavy | none`).
- L-BFGS to `mm_tolerance` (kJ/mol/nm) or `mm_nsteps` steps.
- Every molecule is parameterized **once per run**: the same ligand in several poses is
    parameterized once and its charges reused.
- `mm_device: auto` picks CUDA, HIP, Metal, OpenCL or CPU; mixed precision falls back to
    single if the platform refuses it.

### 3. The pocket of each minimized complex

The residues chosen in step 1 are cut out of the minimized protein and the cut bonds are
capped with hydrogens along the broken bond (C–H 1.09, N–H 1.01, S–H 1.34, O–H 0.96 Å). The
cap hydrogens are written next to their own residue, so the PDB keeps a sensible order.

The pocket charge is the sum of the MM residue charges.

### 4. The bound conformation

| `opt_in_pocket` | what is optimized | model |
|---|---|---|
| `False` (default) | the ligand alone in CPCM, with **all rotatable heavy-atom torsions held** at their MM values. Bonds, angles and the hydrogen torsions relax to the NNP | `b973c_cpcm` |
| `True` | the **pocket + ligand together**: the ligand and the side chains (everything but CA, C, N, O) of the amino acids within a sphere of `free_cutoff` + d are free, all else is frozen. The optimized ligand is the bound conformation | `b973c_cpcm_nb` |

`opt_in_pocket: True` relaxes the pose inside the pocket, which is more realistic and much
more expensive (a pocket is thousands of atoms). It needs the neighbour-list CPCM model
`b973c_cpcm_nb`, whose file is not in the public release and has to be copied in by hand.

### 5–7. The energies

`E_interaction` is computed in the **gas phase** on three systems with the same coordinates:
the pocket with the bound ligand (PL), the pocket alone (P), and the bound ligand alone (L).
Because P and PL share one geometry, the large absolute energies cancel.

`E_desolvation` and `E_conformation` then come from the CPCM model, on the bound ligand and on
its local minimum (an unrestrained CPCM minimization started from the bound conformer).

`only_inter: True` stops after `E_interaction`: no desolvation, no conformation, no proxy.

## Engines and devices

`engine: batched` (default) optimizes every ligand of a file at once, on the CPU or a GPU.
`engine: ase` runs ASE LBFGS, one molecule at a time, on the CPU.

**Use the default `batched`.** The batched engine holds the restraints exactly; ASE's
`FixInternals` has to loosen its `epsilon` on a flexible ligand (the torsions of one rotatable
bond come as several dihedrals, which makes the constraint set nearly linearly dependent), so
it holds them about four orders of magnitude less tightly. PERGAMONN retries with `epsilon`
×10 up to seven times and reports the value that worked as `bound.ase_epsilon`; a note appears
if the deviation exceeds `restrain_tol_deg`. `engine: ase` is there to cross-check the batched
engine and for small molecules.

`device` (and `gpuid`) set the device of the NNP; `mm_device` is the OpenMM platform. They are independent: the
MM step can run on the CPU while the NNP runs on a GPU.

## Settings

| key | meaning | default |
|---|---|---|
| `inpdir` / `protein_pdb` + `in_sdf` + `cofactor_sdf` / `pairs`, `parentdir`, `savedir`, `logfile` | input and paths ([Running PERGAMONN](usage.md)) | |
| `pickle_out` | file name | `pergamonn_binding_results.pkl` |
| `overwrite_pickle` | rewrite the results pickle instead of merging | `False` |
| `structures_dir` | folder of the output structures (in `savedir`) | `binding_structures` |
| `model` / `model_name` | `aimnet` / the **gas** model; CPCM is always `b973c_cpcm` | `aimnet` / `aimnet2-2025` |
| `ensemble`, `model_no` | gas model: the ensemble, or one member | `True`, `0` |
| `device`, `gpuid`, `batchsize_atoms` | the NNP ([Running PERGAMONN](usage.md#device-and-batch-size)) | `cpu` |
| `rcut` | pocket: R = `rcut` + half the ligand-box diagonal (Å) | `8.0` |
| `pocket_extend`, `pocket_fill_gap` | chain repairs of the selection (residues) | `1`, `3` |
| `opt_in_pocket` | optimize the pocket + ligand instead of the ligand alone | `False` |
| `free_cutoff` | `opt_in_pocket`: free side chains within this sphere (Å, + d) | `3.0` |
| `fmax_pocket`, `frms_pocket` | `opt_in_pocket`: convergence of the free atoms (eV/Å) | `0.01`, `0.005` |
| `engine` | `batched` or `ase` | `batched` |
| `fmax_conformer`, `frms_conformer` | bound and local minimization (eV/Å; `frms` is batched only) | `0.03`, `0.015` |
| `max_iter`, `opt_steps` | largest steps per molecule = `max_iter` × `opt_steps` | `500`, `50` |
| `restrain_tol_deg` | tolerance of the held torsions (degrees) | `0.01` |
| `epsilon` | `engine: ase`: FixInternals projection threshold | `1.0e-7` |
| `only_inter` | stop after `E_interaction` | `False` |
| `protein_ff`, `ligand_ff` | MM force fields (`gaff-2.11` or `openff-2.x`) | `ff14sb`, `gaff-2.11` |
| `charge_methods` | charge methods, in order | `[nagl, am1bcc]` |
| `implicit` | implicit solvent of the MM step (`obc2` or `none`) | `obc2` |
| `mm_restrain`, `mm_k_restraint` | MM positional restraints (`backbone`, `heavy`, `none`; kJ/mol/nm²) | `backbone`, `100` |
| `mm_nsteps`, `mm_tolerance` | MM minimization steps and tolerance (kJ/mol/nm) | `1000`, `10` |
| `mm_device`, `mm_precision` | OpenMM platform and precision | `auto`, `mixed` |
| `keep_water` | keep the crystal waters | `False` |
| `mm_verbose` | let the OpenFF / openmmforcefields INFO lines through | `False` |

## Outputs

All outputs are written at the end, into `savedir`.

**The results pickle**: `{protein: {ligand: {...}}}`, where the protein name has a trailing `_protein`
removed.

```text
results
├── 'tyk2'                        protein name (tyk2_protein.pdb -> 'tyk2')
│   ├── 'jmc_23'                  ligand title from the SDF
│   │   ├── 'E_PL_gas_hartrees'   ... the energies and the three terms
│   │   ├── 'ligand_charge', 'pocket_charge', 'n_atoms', 'models'
│   │   ├── 'bound'               how the bound conformation was obtained
│   │   ├── 'local_min'           the free ligand minimum in CPCM
│   │   ├── 'mm'                  the MM step
│   │   ├── 'pocket'              the sphere and the residue counts
│   │   ├── 'files'               the structures written for this ligand
│   │   └── 'notes', 'errors'
│   ├── 'ejm_47'
│   └── 'ejm_49'
└── 'timings'                     the run itself (reserved key)
```

| key | content |
|---|---|
| `E_PL_gas_hartrees`, `E_P_gas_hartrees`, `E_L_gas_hartrees` | the three gas-phase energies |
| `E_L_cpcm_hartrees`, `E_L_local_min_cpcm_hartrees` | the bound ligand and its local minimum, in CPCM |
| `E_interaction_gas_hartrees` / `_kcal` | E(PL) − E(P) − E(L) |
| `E_desolvation_hartrees` / `_kcal` | E_gas(L) − E_CPCM(L) |
| `E_conformation_hartrees` / `_kcal` | E_CPCM(bound) − E_CPCM(local minimum) |
| `E_binding_proxy_hartrees` / `_kcal` | the sum of the three |
| `ligand_charge`, `pocket_charge`, `n_atoms` | charges, and the atom counts of PL, P and L |
| `models` | the models used (gas, cpcm, and the pocket model with `opt_in_pocket`) |
| `bound` | `method`, `engine`, `converged`, `fmax_eV_per_A`, `heavy_atom_rmsd_to_mm_A`, and either `n_torsions_held` / `torsion_max_dev_deg` / `ase_epsilon`, or `n_free_pocket_atoms` / `max_move_free_pocket_atoms_A` / `max_move_frozen_pocket_atoms_A` |
| `local_min` | `converged`, `fmax_eV_per_A`, `heavy_atom_rmsd_to_bound_A` |
| `mm` | `charge_method`, `platform`, `cofactor` (the SDF, or `null`), `cofactor_charge`, `protein_charge`, `N_protein_atoms`, `N_cofactor_atoms` |
| `pocket` | `rcut_A`, `d_A`, `R_sphere_A`, `centre`, `n_residues`, `n_residues_in_sphere`, `n_atoms` |
| `files` | the structures written for this ligand, relative to `savedir` |
| `notes`, `errors` | warnings about this ligand, and what went wrong |

With `only_inter: True` the desolvation, conformation and proxy keys, and `local_min`, are
absent.

A ligand that failed keeps its block with the reason in `errors` and without the blocks that
were never reached. `pocket` is the same sphere for every ligand of one input file, so those
values repeat; `mm.cofactor` and the two cofactor keys are `None` when the pair has no
cofactor.

### The file itself

The results file is a pickle of plain python objects only — dicts, lists, floats, ints,
strings, bools and `None` — so it is read back anywhere, without PERGAMONN, numpy or RDKit:

```python
import pickle

with open('binding_out/pergamonn_binding_results.pkl', 'rb') as fh:
    results = pickle.load(fh)
```

Beside the input blocks the file has one reserved key, `timings`, with the stages and parts of
the run and the machine it ran on ([Timings](usage.md#timings)). Everything else at the top
level is a protein name, so a reader that walks the results skips that one key:

```python
inputs = {k: v for k, v in results.items() if k != 'timings'}
```

A rerun merges into the file: the blocks of the input files it computed are replaced, the
others are kept, and `timings` describes the last run. `overwrite_pickle: True` rewrites the
file instead.


**Structures** in `structures_dir`, with XXX the protein name and Y the ligand:

| file | content |
|---|---|
| `XXX_Y_pocket_min.pdb` (`_pocket_opt.pdb` with `opt_in_pocket`) | the pocket, protein residues only, with its cap hydrogens |
| `XXX_Y_cofactor_min.sdf` (`_opt.sdf`) | the cofactor, when the pair has one |
| `XXX_Y_ligand_bound.sdf` | the bound conformation |
| `XXX_Y_ligand_local_min.sdf` | its local minimum in CPCM |

## What to watch

- **No entropy, no sampling.** One pose in, one number out. Compare ligands of the same
    protein; do not read the value as a ΔG.
- **Mixed levels of theory.** `E_desolvation` is a difference of a gas model and the B97-3c
    CPCM model. With `model_name: aimnet2-2025` (B97-3c) they match; with another gas model
    PERGAMONN warns.
- **Charges.** The pocket charge comes from the MM residue charges and the ligand charge from
    the SDF. An odd electron count means they do not add up: the run stops for that ligand
    with a message naming both charges, since the models are closed-shell.
- **A ligand with no rotatable bond** gets an unrestrained minimization as its bound
    conformation, so `E_conformation` is 0 by construction. The log says so.
- **A negative `E_conformation`** (the local minimum above the bound structure) is a
    convergence artefact and is reported in `notes`.
- **The pocket is a model of the protein.** It has no long-range electrostatics beyond the
    sphere and no solvent around it; `rcut` is the knob, and a larger sphere costs memory
    quadratically with the dense CPCM model.

## Tests

`test/binding/` runs the default route and `only_inter` on tyk2 (3 ligands), then checks the
results and the structures:

```
pergamonn --test binding
cd test/binding && bash test_binding.sh
ONLY=binding_ase.yaml bash test_binding.sh            # the ASE engine, by hand
ONLY=binding_opt_in_pocket.yaml bash test_binding.sh  # the pocket optimization, by hand
```

The MM and pocket steps have their own suite, with more detailed checks (protonation states,
caps, cofactors, bad inputs, CPU against GPU): `pergamonn --test mm_pocket`.
