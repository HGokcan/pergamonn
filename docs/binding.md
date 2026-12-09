# Binding energy proxy: `--calc binding`

`--calc binding` is the only calculation type that needs the MM / MD packages — `openmm`,
`openmmforcefields`, `openff-toolkit`, `openff-nagl`, `openff-nagl-models` and `ambertools`.
It checks for all six before it starts and stops with a message naming any that are absent, so
a run never gets half way and then fails on a force field. `bash install.sh --basic` leaves
that group out; [Installation](installation.md#a-basic-installation) has the one command that
adds it back.

`--calc binding` estimates how strongly a ligand binds to a protein, from NNP energies:

The energy is a **proxy** to the binding energy, not a binding free energy: it is the sum of electronic energy terms of interaction, desolvation of ligand, and ligand's conformational change upon binding .

**E_binding_proxy = E_interaction + E_desolvation + E_conformation**

There is no explicit solvent, no sampling, and **no entropy** term. 

It can be used to rank poses and ligands of the same system after molecular docking, and should not be confused with an absolute ΔG.  

One run takes a protein and its poses/ligands (several protein–ligand pairs are allowed) and does
everything in one go in memory:
   * Identifying residues within the cutoff using all bound ligands
   * MM minimization (to ensure no steric clash exists),
   * Extraction of the pocket (residues within a cutoff),
   * Calculations of the bound conformation (all torsions are restrained to ensure proper bound conformer)
   * Local ligand conformational strain energy
   * Desolvation energy (electronic)

Nothing is written until the end.

**Energy Terms:**

| term | what it is | model |
|---|---|---|
| `E_interaction` | E(PL) − E(P) − E(L) in the gas phase, at the bound geometry | `model_name` (default `aimnet2-2025`) |
| `E_desolvation` | E_gas(L) − E_CPCM(L) of the bound ligand: penalty, the price of taking it out of water | gas model and `b973c_cpcm` |
| `E_conformation` | E_CPCM(bound) − E_CPCM(local minimum): penalty, the strain of the bound conformer | `b973c_cpcm` |

`E_desolvation` is positive (desolvating costs energy) and `E_conformation` is positive (the
bound conformer sits above its own minimum); `E_interaction` is negative for a ligand that
binds. The cofactor, when there is one, is part of **P**.

## Example

```yaml
in_dir: pairs                # <name>_protein.pdb + <name>_ligands.sdf [+ <name>_cofactor.sdf]
model_name: aimnet2-2025     # the gas model; CPCM is always b973c_cpcm (water)
device: cpu                  # cpu | gpu | cuda:N
rcut: 8.0                    # pocket: sphere radius = rcut + half the ligand(s) bounding box diagonal
opt_in_pocket: False         # the default route: the ligand alone, torsions held
out_dir: binding_run
logfile: binding_run.log
```

```
pergamonn --calc binding --config binding.yaml
```

## Input

* The pipeline does not handle unprotonated species. It is the user's responsibility to provide protonated protein/cofactor/ligand.
* If the ends of the protein is not NH₃⁺ / COO⁻ (or ACE / NME caps), the run stops since the classical forcefields can identify only the zwitterion or ACE/NME caps. 
* If cofactor exists, the SDF file of it should also be provided, which means that the pdb file should contain pure protein, not protein+cofactor.  
* Ligands should be in SDF files, and come with explicit hydrogens.
* Protein PDB files should be named as ***_protein.pdb**, and ligand files should be ***_ligands.sdf** to ensure the protein-ligand matching. If cofactor exists it should be named as ***cofactor.sdf**.

Three ways to provide input files, in this order of precedence:

| keys | what it reads |
|---|---|
| (nothing named) | every `<name>_protein.pdb` with its `<name>_ligands.sdf` (and `<name>_cofactor.sdf`, if present) in the input folder |
| `protein_pdb` + `in_mol` (+ `cofactor_sdf`) | one pair |
| `pairs` | a list: `[[protein.pdb, ligands.sdf]]`, or `[[protein.pdb, ligands.sdf, cofactor.sdf]]` |

The files are taken from the input folder (`in_path`/`in_dir`, by default `input_files` next
to the config YAML). The protein file names
must be unique: they name the outputs, with a trailing `_protein` removed
(`tyk2_protein.pdb` → `tyk2`).

**Cofactors.** Any hetero group in the PDB that is not a ligand must be
given as an SDF (`cofactor_sdf`, or `<name>_cofactor.sdf`): PergamoNN takes its bonds,
charge and protonation from that file. A hetero group without this SDF file stops the run, so a
cofactor can never be guessed wrongly. 

* NEEDS CHECKING: Crystal waters are removed (`keep_water: True` keeps them) and ions are kept.

### Inputs that are already minimized (`perform_mm_min: False`)

If the complexes have been minimized elsewhere, `perform_mm_min: False` skips STEP 1 and 2 of
the MM route: no OpenMM is loaded at all, the protein and the poses are used exactly as they
are in the files, and the pocket is **the residues you give**:

```yaml
perform_mm_min: False
pocket_residues: [A:896, A:897, A:898, A:900, 905]   # the pocket, exactly these residues
protein_charge: 4                     # charge of the protein residues of the pocket
# a cofactor, if the pocket holds one (all three keys together):
cofactor_residue_no: 401
cofactor_residue_name: HEM
cofactor_charge: -1
```

Every such run carries a warning in its log, because the MM step is what normally removes a
clash before an NNP ever sees the structure. What a clash costs depends on `opt_in_pocket`, so
the warning says the one that applies:

- `opt_in_pocket: False` (default) — only the ligand is minimized, so a clash is never relaxed:
    it stays in the pocket + ligand single point as a very high energy, and `E_interaction` and
    the proxy come out wrong. One ligand's `E_interaction` far from the others is the sign.
- `opt_in_pocket: True` — the pocket and the ligand are optimized together, so a clash can turn
    into real reactivity (a bond formed or broken) and the energies then describe another
    chemical species. `valid_structure` and the written structures are where that shows.

**The charges are yours in this mode**, because there is no force field to take them from:

| key | meaning |
|---|---|
| `protein_charge` | the charge of the protein residues of the pocket. Required: without it the run stops |
| `cofactor_residue_no`, `cofactor_residue_name` | the cofactor's residue number and name in the PDB, given together (one each, or a list of each). `None` when there is no cofactor |
| `cofactor_charge` | its charge, `0` if not given (with a warning). Without a cofactor it is `0`, and a non-zero value with no cofactor is an error |
| the pocket charge | `protein_charge + cofactor_charge`, printed in the log as `charge +1 (protein_charge +2 + cofactor_charge -1)` |

PergamoNN still sums the residue-name rules as a check: if that sum differs from your
`protein_charge`, the log gets a warning with both numbers and **your** value is used. The
closed-shell check still applies, so a charge of the wrong parity stops that ligand with the
odd-electron message.

**The protonation state comes from the side chain, not from the residue name.** A pocket
prepared by hand usually keeps the name `HIS` whether the residue is HID, HIE or HIP, and the
same happens with `ASP`/`ASH`, `GLU`/`GLH`, `LYS`/`LYN`, `ARG`/`AR0`, `CYS`/`CYM` and
`TYR`/`TYM`. PergamoNN therefore reads the hydrogens that are actually there — HD1 and HE2 on a
histidine ring means HIP, HD1 alone HID, HE2 alone HIE; a guanidinium missing one of HE, HH11,
HH12, HH21, HH22 is neutral; a lysine without all three HZ is LYN; a cysteine without HG is CYM
unless it is in a disulfide; a tyrosine without HH is TYM; and a serine or threonine without
HG / HG1 is deprotonated. The residue name only says whether the residue is an amino acid at
all (Amber and CHARMM state names are both understood). The log lists every residue whose state
differs from its name, e.g. `protonation read from the side chains: HIS 1:18 -> HIP`, and the
sum is what the `protein_charge` cross-check compares against.

**Every residue of the pocket has to be accounted for.** Protein residues (protonation and
terminal variants included: `ASH`, `GLH`, `LYN`, `HID`, `HIE`, `HIP`, `AR0`, `CYM`, `CYX`,
`TYM`, `ACE`, `NME`) and water are known. Anything else — a cofactor, a metal, a second ligand left in the
PDB — stops the run with a message naming the residues and the three keys to give for them. A
declared cofactor that is not in the pocket is an error too. Residues outside the pocket are
not checked: they play no part in any energy.

With a cofactor, no separate cofactor SDF is written in this mode: its atoms stay in the
pocket PDB, and the results carry `mm.cofactor_charge` and `mm.N_cofactor_atoms`. Without a
cofactor the results hold no cofactor keys at all.

| | |
|---|---|
| format | `101`, `'101'`, `A:101`, `A:101B` (insertion code). Without a chain the residue must be in one chain only, otherwise the run stops and asks for the chain |
| what is cut | exactly those residues, with cap hydrogens at the cut bonds. `rcut`, `pocket_extend` and `pocket_fill_gap` play no part, and the results report `rcut_A`, `d_A` and `R_sphere_A` as `None` with `selection: pocket_residues` |
| charges | read from the side chains (the protonation of `ASP`/`GLU`/`HIS`/`LYS`/`ARG`/`CYS`/`TYR`, the termini, ions), not from an MM system; the names in the file are not trusted for the state. Check the protonation of your PDB: an odd electron count stops that ligand with a message naming both charges |
| every input | the same residues are cut from **every** input PDB, and the log says so. A PDB that does not hold one of them stops the run when the settings are read, before any model is loaded |
| cofactor | a cofactor SDF is refused in this mode (its charge would need the MM parametrization). Keep the cofactor in the minimized PDB and name its residue in `pocket_residues` |
| the results | `mm.performed: False`, with `charge_method` and `platform` `None`, and the bound conformation is compared with the input pose (`heavy_atom_rmsd_to_input_A` instead of `heavy_atom_rmsd_to_mm_A`) |

### The input is already the pocket (`extract_pocket: False`)

If the PDB you give **is** the extracted pocket, `extract_pocket: False` starts the run at the
energies: no MM step, no selection, STEP 0 to 2 are skipped and every residue of the file is
the pocket.

```yaml
extract_pocket: False      # the input PDB is the pocket
protein_charge: 2          # still required
```

- `perform_mm_min` is taken as `False` (the input is a pocket, not a complex); saying
    `perform_mm_min: True` as well gets a warning and is overruled. All the checks of that mode
    apply, and the same skip-MM warning is logged.
- `pocket_residues` is not needed and is ignored with a warning if given.
- `protein_charge` is required, the cofactor keys are needed only if the pocket holds a
    cofactor, and the residue check runs over the whole file — so a non-protein residue stops
    the run until it is declared, exactly as above. The residue-name cross-check of
    `protein_charge` runs too.
- **Caps.** PergamoNN checks whether the backbone is capped: a backbone `N` or `C` of a protein
    residue with only two bonds lost its peptide neighbour. An extra H there, or an `ACE` /
    `NME` residue next to it, counts as capped and nothing is touched. Anything still open is
    capped with a hydrogen (N–H 1.01 Å, C–H 1.09 Å, placed where the missing atom was), and the
    log says how many and where:

    > `@ WARNING: bare_protein_1.pdb has 14 open backbone atom(s) (no H and no ACE / NME next to
    > them): PergamoNN capped them with hydrogens at N of LYS A898, C of TYR A916, ... The capped
    > pocket is what the models see and what is written to the structures; cap the input yourself
    > if you want other caps (ACE / NME)`

    The number ends up in the results as `pocket.caps_added`, and `pocket.selection` reads
    `the input PDB is the pocket (extract_pocket: False)`.
- With `opt_in_pocket: True` the free side chains are chosen around the poses themselves
    (`free_cutoff` + half the pose-box diagonal), since there is no selection sphere.

**The file names in both modes.** `perform_mm_min: False` and `extract_pocket: False` read
the input folder the same way: the inputs are conformations of **one** protein (whole complexes in the
first case, pockets in the second), numbered, each with its own ligand file:

```
tyk2_protein_1.pdb   tyk2_ligand_1.sdf
tyk2_protein_2.pdb   tyk2_ligand_2.sdf
tyk2_protein_3.pdb   tyk2_ligand_3.sdf
```

All of them land under **one** results key, `tyk2`, like any other protein, and each ligand
block says which conformation it came from in `conformation` (`1`, `2`, `3`; `None` when the
input was not numbered). A ligand title that appears in more than one conformation is kept
apart by a suffix (`jmc_23`, `jmc_23_2`, `jmc_23_3`) and the log says so. These are errors, not
warnings, because each of them would otherwise compare numbers that are not comparable:

- a second protein in the folder (`bace_protein_1.pdb` next to `tyk2_protein_1.pdb`): the
    message names both sets of files. One `<base>` per folder;
- a PDB that is not `<base>_protein_<n>.pdb` (`tyk2_protein.pdb`, say);
- a protein without its `<base>_ligand_<n>.sdf`, or a ligand file without its protein.

`protein_pdb` + `in_mol` and `pairs` also work with `perform_mm_min: False` and are not held to
that naming — there the input is explicit.

## How it is computed

### 1. The pocket, once per pair

The box over **all** ligands of the SDF is built first, and the pocket sphere is its centre
with radius **R = `rcut` + d**, where d is half the bounding box diagonal. So `rcut` is the distance
kept around the ligand region, not the radius itself. The more the poses are spread out, the
larger d and the larger the pocket.

<p align="center">
  <img src="binding_sphere.png" alt="Identifying the bounding sphere" width="900">
</p>

The residues whose atoms fall inside the sphere are only the starting set; two repairs along
the chain follow:

| step | setting | what it does |
|---|---|---|
| direct hits | — | Every residue with at least one atom inside the sphere |
| extension | `pocket_extend` (1) | Adds that many residues on **each** side of every selected residue to capture peptide bonds and short range interactions. |
| gap filling | `pocket_fill_gap` (3) | Fills a gap of at most that many residues between two selected stretches. This ensures the continuity of the residues within the sphere. |

Without them the cut often falls right next to a selected side chain, leaving one-residue
islands, more cutted bonds and more cap hydrogens instead of peptide bonds. The results report both counts:
`n_residues_in_sphere` (direct hits) and `n_residues` (what is actually cut out). Setting
both to 0 makes them equal.

The selection is made **once**, on the input protein, and the same residues are then cut from
every ligand's own minimized protein — so every ligand of a pair gets exactly the same
protein atoms in the same order, which is what makes the energies comparable.

### 2. MM minimization (OpenMM)

Skipped entirely with `perform_mm_min: False` (above).

Each protein–ligand(–cofactor) complex is minimized before the pocket is cut to ensure there is no steric clashes:

- **Protein**: Amber `ff14sb`.
- **Ligand and cofactor**: GAFF 2.11 (`ligand_ff: openff-2.x`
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

After the minimization with classical force field, we still need to optimize the poses/ligands. It can be done in two different ways; (1) optimizing ligand along with the pocket, and (2) optimizing only the pose/ligand while preserving torsional profile. The first option is a time consuming process (pocket+ligand, large number of atoms), which can become a bottleneck in calculations. Instead, we can perform minimization on poses/ligands while torsional restraints are applied to all rotatable bonds. This will ensure we will have correct bounding pose while bonds and angles are relaxed. Both options are implemented and can be controlled as explained below.

| `opt_in_pocket` | what is optimized | model |
|---|---|---|
| `False` (default) | the ligand alone in CPCM, with **all rotatable heavy-atom torsions held** at their MM values (restraints on torsions). Bonds, angles and the hydrogen torsions relax to the NNP | `b973c_cpcm` |
| `True` | the **pocket + ligand together**: the ligand and the side chains (everything but CA, C, N, O) of the amino acids within a sphere of `free_cutoff` + d are free, all else is frozen. The optimized ligand is the bound conformation | `b973c_cpcm` |

The torsions held with `opt_in_pocket: False` are found by `rotor_source`, exactly as in
[`--calc opt`](opt.md#settings): `rdkit` (default; the SMARTS
`[!D1&!$(*#*)]-&!@[!D1&!$(*#*)]`, every dihedral over the heavy-atom neighbours of each
rotatable bond) or `openeye` (one dihedral per rotatable bond plus the non-aromatic ring
dihedrals; needs an installed, licensed toolkit and `OE_LICENSE`, checked before any model is
loaded). The log and the results report which was used, and a ligand with no rotatable torsion
is minimized freely, so its `E_conformation` is 0 by construction.

### 5–7. The energies

`E_interaction` is computed in the **gas phase** on three systems with the same coordinates:
the pocket with the bound ligand (PL), the pocket alone (P), and the bound ligand alone (L).
Because P and PL share one geometry, the large absolute energies cancel.

`E_desolvation` and `E_conformation` then come from the gas and CPCM models, on the bound ligand and on
its local minimum (an unrestrained CPCM minimization found us the bound conformer as explained at 4 above).

`only_inter: True` stops after `E_interaction`: no desolvation, no conformation, no proxy.

### Dispersion and Coulomb in the gas-phase step

The gas model is an AIMNet2 `.pt` model, so its dispersion and long-range Coulomb energies are
added by `aimnet` and not by the model file. aimnet's own default truncates DFT-D3 at 15 Å with
a taper from 12 Å, which **does not cancel** in `E(PL) − E(P) − E(L)`: a pocket of radius
`rcut` + d is wider than that, and the three systems discard different parts of the dispersion
tail. PergamoNN therefore asks for the whole D3 sum by default
(`gas_d3_range: full`, `gas_smoothing_fraction: 0.0`) and for `simple` long-range Coulomb
(`gas_lr_coulomb`, every pair, which is what a non-periodic pocket needs). `gas_d3_range:
default` restores aimnet's 15 Å cutoff; with `gas_smoothing_fraction: 0.2` it reproduces
aimnet's behaviour exactly. The settings block of the log shows the result as
`gas D3 / Coulomb`, and the results file records it per ligand under `long_range`. Absolute and
interaction energies from runs with different values are not comparable. See [Models](models.md#long-range-terms-dispersion-and-coulomb).

The CPCM model is TorchScript and carries its own long-range terms, so the keys do not affect
steps 4 and 6.

## Engines and devices

`engine: batched` (default) optimizes every pose/ligand in a file at once (batched), on the CPU or a GPU.

`engine: ase` runs ASE, one molecule at a time, on the CPU: `FixInternals` for the restrained
ligand and `FixAtoms` for the pocket optimization. `ase_optimizer` chooses the ASE optimizer
for both — `lbfgs` (default) or `bfgs`. The batched engines are unaffected (they use FIRE). 

For practical purposes, the use of `batched` engine is strongly suggested over `ase` engine.
If restrained minimization fails with ASE, PergamoNN retries with `epsilon`×10 up to seven times.
This result in the reduction of `epsilon` of ASE's `FixInternals`. 
PergamoNN reports the value that worked as `bound.ase_epsilon`; a note appears
if the deviation exceeds `restrain_tol_deg`. 

`device` (and `gpuid`) set the device of the NNP; `mm_device` is the OpenMM platform. They are independent: the
MM step can run on the CPU while the NNP runs on a GPU.

## Settings

| key | meaning | default |
|---|---|---|
| `protein_pdb` + `in_mol` + `cofactor_sdf` / `pairs`, `in_path`, `in_dir`, `out_path`, `out_dir`, `logfile` | input and paths ([Running PergamoNN](usage.md#paths)); with no file named, the pairs of the input folder are used | |
| `pickle_out` | file name | `pergamonn_binding_results.pkl` |
| `overwrite_pickle` | rewrite the results pickle instead of merging | `False` |
| `model` / `model_name` | `aimnet` / the **gas** model; CPCM is always `b973c_cpcm`. Both models should be at b97-3c level of theory. | `aimnet-b973c` / `aimnet2-2025 (default)` |
| `ensemble`, `model_no` | gas model: the ensemble, or one member | `True`, `0` |
| `gas_d3_range` | gas model: `full` (the whole D3 sum) or `default` (aimnet's 15 Å cutoff) | `full` |
| `gas_smoothing_fraction` | width of the D3 taper, as a fraction of the cutoff | `0.0` |
| `gas_lr_coulomb` | long-range Coulomb: `simple`, `dsf`, `ewald` or `pme` | `simple` |
| `device`, `gpuid`, `batchsize_atoms` | the NNP ([Running PergamoNN](usage.md#device-and-batch-size)) | `cpu` |
| `rcut` | pocket: R = `rcut` + half the ligand-box diagonal (Å) | `8.0` |
| `pocket_extend`, `pocket_fill_gap` | chain repairs of the selection (residues) | `1`, `3` |
| `opt_in_pocket` | optimize the pocket + ligand instead of the ligand alone | `False` |
| `free_cutoff` | `opt_in_pocket`: free side chains within this sphere (Å, + d) | `3.0` |
| `fmax_pocket`, `frms_pocket` | `opt_in_pocket`: convergence of the free atoms (eV/Å) | `0.01`, `0.005` |
| `perform_mm_min` | run the MM minimization; `False`: the inputs are already minimized | `True` |
| `extract_pocket` | cut the pocket out of the input; `False`: the input PDB is the pocket (implies `perform_mm_min: False`) | `True` |
| `pocket_residues` | `perform_mm_min: False`: the residues of the pocket, e.g. `[A:896, 900]` | — (required then) |
| `protein_charge` | `perform_mm_min: False`: charge of the protein residues of the pocket | — (required then) |
| `cofactor_residue_no`, `cofactor_residue_name` | `perform_mm_min: False`: the cofactor residue in the PDB (both, or lists of both) | `None` |
| `cofactor_charge` | its charge; `0` without a cofactor | `0` |
| `engine` | `batched` or `ase` | `batched` |
| `fmax_conformer`, `frms_conformer` | bound and local minimization (eV/Å; `frms` is batched only) | `0.03`, `0.015` |
| `max_iter`, `opt_steps` | largest steps per molecule = `max_iter` × `opt_steps` | `500`, `50` |
| `restrain_tol_deg` | tolerance of the held torsions (degrees) | `0.01` |
| `epsilon` | `engine: ase`: FixInternals projection threshold | `1.0e-7` |
| `ase_optimizer` | `engine: ase`: `lbfgs` or `bfgs`, for the ligand and the pocket alike | `lbfgs` |
| `rotor_source` | torsions to hold in the bound conformation: `rdkit` or `openeye` (needs a licence) | `rdkit` |
| `only_inter` | stop after `E_interaction` | `False` |
| `protein_ff`, `ligand_ff` | MM force fields (`gaff-2.11` or `openff-2.x`) | `ff14sb`, `gaff-2.11` |
| `charge_methods` | charge methods in MM parametrization of ligand/cofactor, in order | `[nagl, am1bcc]` |
| `implicit` | implicit solvent of the MM step (`obc2` or `none`) | `obc2` |
| `mm_restrain`, `mm_k_restraint` | MM positional restraints (`backbone`, `heavy`, `none`; kJ/mol/nm²) | `backbone`, `100` |
| `mm_nsteps`, `mm_tolerance` | MM minimization steps and tolerance (kJ/mol/nm) | `1000`, `10` |
| `mm_device`, `mm_precision` | OpenMM platform and precision | `auto`, `mixed` |
| `keep_water` | keep the crystal waters | `False` |
| `mm_verbose` | let the OpenFF / openmmforcefields INFO lines through | `False` |

## Outputs

All outputs are written at the end, into the output folder.

**The results pickle**: `{protein: {ligand: {...}}}`, where the protein name has a trailing `_protein`
removed.

```text
results
├── 'tyk2'                        protein name (tyk2_protein.pdb -> 'tyk2')
│   ├── 'jmc_23'                  ligand title from the SDF
│   │   ├── 'E_PL_gas_hartrees'   ... the energies and the three terms
│   │   ├── 'ligand_charge', 'pocket_charge', 'n_atoms', 'models', 'long_range'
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
| `long_range` | the long-range settings of the gas model: `gas_d3_range`, `gas_d3_cutoff_A`, `gas_smoothing_fraction`, `gas_lr_coulomb`; all four `None` when the model carries its own terms |
| `bound` | `method`, `engine`, `converged`, `fmax_eV_per_A`, `heavy_atom_rmsd_A`, `rmsd_reference` (`MM-minimized pose` or `input pose`), `n_torsions_held`, `torsion_max_dev_deg`, `ase_epsilon`, `n_free_pocket_atoms`, `max_move_free_pocket_atoms_A`, `max_move_frozen_pocket_atoms_A` |
| `conformation` | the `<n>` of a numbered input, `None` otherwise |
| `local_min` | `converged`, `fmax_eV_per_A`, `heavy_atom_rmsd_to_bound_A` |
| `mm` | `performed` (`False` with `perform_mm_min: False`, and then `charge_method` and `platform` are `None`), `charge_method`, `platform`, `cofactor` (the SDF, or `None`), `cofactor_charge`, `protein_charge`, `N_protein_atoms`, `N_cofactor_atoms` |
| `pocket` | `rcut_A`, `d_A`, `R_sphere_A`, `centre`, `n_residues`, `n_residues_in_sphere`, `n_atoms`, `selection` (`ligand sphere (rcut + d)` or `pocket_residues`; then the three sphere values are `None` and `residues` lists the pocket) |
| `files` | the structures written for this ligand, relative to the output folder |
| `notes`, `errors` | warnings about this ligand, and what went wrong |

**Every block has the same keys, whatever the settings.** A step that did not run leaves its
values `None` rather than dropping the key: with `only_inter: True` the desolvation,
conformation and proxy energies and the whole `local_min` block are `None`; with
`opt_in_pocket: False` the three pocket-movement keys of `bound` are `None` and the torsion
keys are filled, and the other way round; `ase_epsilon` is `None` unless `engine: ase`; the
three cofactor keys of `mm` are `None` without a cofactor; `rcut_A`, `d_A` and `R_sphere_A` are
`None` when the pocket was not chosen from a sphere. So one reader works for every mode, and
`mm.performed`, `pocket.selection` and `conformation` say which one produced the file.

A ligand that failed keeps its block with the reason in `errors` and without the blocks that
were never reached. `pocket` is the same sphere for every ligand of one input file, so those
values repeat; `mm.cofactor` and the two cofactor keys are `None` when the pair has no
cofactor.

### The file itself

The results file is a pickle of plain python objects only — dicts, lists, floats, ints,
strings, bools and `None` — so it is read back anywhere, without PergamoNN, numpy or RDKit:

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

## What to watch

- **No entropy, no sampling.** One pose in, one number out. Compare ligands of the same
    protein; do not read the value as a ΔG.
- **Mixed levels of theory.** `E_desolvation` is a difference of a gas model and the B97-3c
    CPCM model. With `model_name: aimnet2-2025` (B97-3c) they match; with another gas model
    PergamoNN warns.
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
