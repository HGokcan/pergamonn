# Input files

PergamoNN reads molecules from SDF, XYZ and SMILES files, and proteins from PDB files. This
page is about which format each calculation accepts, how the files are chosen, and where the
charge and the spin multiplicity of every molecule come from.

## The formats

| | SDF | XYZ | SMILES | PDB |
|---|---|---|---|---|
| extensions | `.sdf`, `.sd`, `.mol` | `.xyz` | `.smi` | `.pdb` |
| molecules per file | any number | exactly one | one per row | one protein |
| coordinates | from the file | from the file | **generated** | from the file |
| bonds | stated by the file | perceived from the coordinates | from the SMILES | — |
| charge | sum of the formal charges | not in the file | from the SMILES | `protein_charge` |
| multiplicity | SD property, `M  RAD`, or `mult` | not in the file | from the radicals, or a column | — |
| used by | every calculation | `instant`, `opt`, `pes` | `opt` | `binding` (the protein) |

## Which calculation reads which format

| `--calc` | reads |
|---|---|
| `instant` | SDF, XYZ |
| `opt` | SDF, XYZ, SMILES |
| `pes` | SDF, XYZ |
| `lcse` | SDF |
| `binding` | SDF (ligands) + PDB (protein) |

A format a calculation cannot read is refused with the reason, not with "unsupported format":

- `lcse` and `binding` refuse XYZ because they need the bonds the file states — OpenFF
    parametrization, conformer generation, rotatable-bond detection, the stereochemistry key —
    and bonds perceived from coordinates would change a result quietly rather than loudly.
- `instant`, `pes`, `lcse` and `binding` refuse SMILES because a SMILES has no pose. A single
    point needs the geometry you mean, a scan starts from it, `lcse` measures the strain of it,
    and `binding` needs the ligand placed in the pocket; the geometry of a SMILES is one
    PergamoNN generated.

## Choosing the files

| key | meaning |
|---|---|
| (nothing given) | every `*.sdf` of the input folder, in alphabetical order; if there is no SDF, every `*.xyz`; if neither, every `*.smi` |
| `in_mol` | one file, several separated by commas, or a YAML list |
| `in_charges` | XYZ only: a YAML file of charge and multiplicity per file (below) |

The input folder is `in_path` / `in_dir`, by default `input_files` next to the config YAML
(see [Paths](usage.md#paths)). A name in `in_mol` is looked for in that folder; an absolute
path is used as it is. `in_sdf` is the old name of `in_mol` and still works.

Two rules keep a run unambiguous:

- **One run reads one format.** An `in_mol` list that mixes SDF and XYZ is an error — silently
    dropping files somebody named is worse than stopping.
- **A folder with several formats is read as SDF**, with a warning naming the files that were
    left out.

## SDF

The file carries everything, so it is read from the file.

- **Charge**: the sum of the formal charges — the `M  CHG` lines, or the charge column of the
    atom block. A `charge` in the config, or an `in_charges` table, is warned about and ignored.
- **Multiplicity**: the first of
    1. an SD property `multiplicity` (also `mult`, `spin_multiplicity`, `Multiplicity`),
    2. an `M  RAD` line — RDKit's radical-electron count plus one,
    3. the config key `mult`, one value for every molecule of the run,
    4. 1.

    So the file decides whenever it says anything, and `mult` applies only to the molecules
    whose file states neither form. If the SD property and the `M  RAD` lines disagree, the SD
    property wins and the disagreement is reported.

- **Molecule name**: the title line of each SDF entry. An empty title becomes `mol_<index>`;
    a repeated title gets `_<index>` appended. Every renaming is reported in the log.

Two or more radical electrons with no multiplicity stated are read as the highest spin the
radicals allow, and that is reported as an assumption — a triplet and an open-shell singlet are
written identically, so the file cannot say which was meant. Give the SD property or `mult` to
ask for another spin state.

One thing RDKit does **not** do: a radical written as a missing hydrogen, with no `M  RAD` line,
gets an implicit hydrogen instead of a radical electron, and is read as a closed-shell molecule.
An `M  RAD` line, the SD property or `mult` is the only way to declare an open-shell molecule.
The electron-parity check below catches the cases where that was forgotten.

## XYZ

One molecule per file. RDKit does not read a multi-frame XYZ, and `in_charges` is keyed by file
name, so a file whose count line does not account for every atom line is an error that asks for
one structure per file.

The first column holds element symbols (`Cl`), not atomic numbers (`17`); a file with numbers is
refused with that sentence, because RDKit's own failure says nothing useful.

**The comment line** carries `key=value` tokens:

```
3
charge=0 mult=1 name="water monomer"
O   0.000   0.000   0.117
H   0.000   0.757  -0.467
H   0.000  -0.757  -0.467
```

- `charge` (or `q`) and `mult` (or `multiplicity`, `spin`) are read as values.
- `name` (or `title`) is read as the title; quotes survive, so `name="acetate anion"` works.
- Any other `key=value` token is ignored as somebody else's metadata, which is what makes the
    extended XYZ PergamoNN writes readable again (`Properties=...`, the energies, the forces).
- Bare words are the title, so a plain comment line still names its molecule.
- With no title anywhere, the file stem is the name.

**Charge and multiplicity** are not in the file, so they come from the run — per file, the
first of:

| | source |
|---|---|
| 1 | the `in_charges` table |
| 2 | the comment line of the file |
| 3 | the config keys `charge` / `mult` |
| 4 | charge 0, multiplicity 1 |

When `in_charges` is given, the config `charge` and `mult` are ignored entirely, with a
warning. A source that says nothing about a file is not an error — it falls through to the next
one.

`in_charges` is a YAML mapping of file name to both values:

```yaml
acetate.xyz:   {charge: -1, mult: 1}
methyl.xyz:    {charge:  0, mult: 2}
```

The config keys take either one value for the whole run, or a mapping of file name to value:

```yaml
charge: -1          # every molecule of the run
mult: 1
```

```yaml
charge: {acetate.xyz: -1, methyl.xyz: 0}
mult:   {acetate.xyz:  1, methyl.xyz: 2}
```

A mapping under `charge` and a mapping under `mult` must name the same files.

**Bonds.** An XYZ states none, so what happens depends on the calculation:

- `instant` perceives nothing. The models take elements, coordinates, charge and multiplicity,
    and that is all a single point needs.
- `opt` and `pes` need a graph, so the bonds are perceived:

| multiplicity | what is perceived | consequence |
|---|---|---|
| 1 | bond orders and formal charges (`DetermineBonds`) | full graph; the perception also validates the charge that was given |
| > 1 | connectivity only (`DetermineConnectivity` + `FastFindRings`) | rotations and index-based restraints work; MMFF pre-optimization is skipped (no parameters) and automatic rotatable-bond detection is not available |

For a closed-shell molecule whose coordinates and charge give no valid bond ordering, the run
stops and names the molecule — check the charge, or the geometry.

## SMILES

A `.smi` file holds one molecule per comma-separated row. The columns are read by where the
numbers are, so all four shapes are unambiguous:

```
name,smiles                 charge and multiplicity from the SMILES
smiles                      the name becomes smi<row>
name,smiles,charge,mult     both stated
smiles,charge,mult          both stated, the name becomes smi<row>
```

Blank lines and lines beginning with `#` are skipped, so a file can carry comments and a
commented-out header. No column may contain a space.

- **Charge** comes from the SMILES, which states it exactly. A charge column has to agree with
    it.
- **Multiplicity** is the radical electrons plus one — certain for one unpaired electron, the
    maximum spin for more than one, so that case is reported as an assumption unless a column
    says otherwise. The same rule as for SDF.
- A `charge` in the config is warned about and ignored; so is `mult`.
- **The geometry is generated**: hydrogens are added, then ETKDG with a fixed seed, with an
    MMFF cleanup where MMFF has parameters. The same file therefore gives the same starting
    structures every time. This is why only `opt` accepts SMILES.

Writing hydrogens into the SMILES yourself changes nothing — RDKit normalises them away when it
parses the string, so `[H]OC([H])([H])[H]` and `CO` are the same two-heavy-atom molecule, and
it is `AddHs` that puts the hydrogens there.

A row RDKit cannot read, or cannot give a geometry to, is recorded as a dropped molecule under
its own name, the way an unreadable SDF entry is.

## PDB: the protein in `--calc binding`

`binding` reads a protein from a PDB file and its ligands from an SDF. The input folder holds
pairs:

```
<name>_protein.pdb   +   <name>_ligands.sdf   [+ <name>_cofactor.sdf]
```

Those are found automatically. The files can also be named one by one:

| key | meaning |
|---|---|
| `protein_pdb` | the protein of a single pair |
| `in_mol` | its ligands (SDF) |
| `cofactor_sdf` | an optional cofactor |
| `pairs` | several pairs at once: `[[protein.pdb, ligands.sdf(, cofactor.sdf)], ...]` |

The ligands follow the SDF rules above. The protein's charge is not read from the PDB: with
`perform_mm_min: False` — the prepared-pocket route — `protein_charge` is required, and the
pocket charge is `protein_charge` plus the cofactor charges. See [Binding](binding.md).

## Charge and multiplicity: the two rules that hold everywhere

**Both or neither.** Every source gives a charge *and* a multiplicity, or neither. A comment
line with `charge=-1` and no `mult`, an `in_charges` entry with only one of the two, a config
with `charge` but no `mult`, a `.smi` row ending in a single number — each is an error naming
the file and the row. The exception is SDF, where the charge is always in the file and `mult`
alone is the long-standing meaning of that key.

**The electron-parity check.** With `N = sum(Z) − charge` electrons, `mult − 1` must have the
same parity as `N`: an even electron count allows multiplicity 1, 3, 5 … and an odd count 2,
4 … A molecule that fails is dropped with a warning naming it and the numbers, and gets no
entry in the results. The check costs nothing and catches the mistakes that otherwise produce a
wrong energy in silence — a forgotten `M  RAD` line, a charge off by one.

Only open-shell models use the multiplicity. The others refuse molecules with multiplicity > 1,
each named in the log. See [Models](models.md).

## Nothing is silently dropped

Every molecule of the input appears in the outputs. A molecule that cannot be computed — an
unsupported element, a charge the model will not take, an impossible multiplicity, an
unreadable entry, a failed optimization — keeps its place, its results are `null` / `false`,
and the reason is stored in an `error...` field. The log's INPUTS table lists every molecule
with its charge, its multiplicity and where each of the two came from, so a run can be checked
against what you meant:

```
  molecule                 file                      charge  source         mult  source
  acetate                  acetate.xyz                   -1  in_charges        1  in_charges
  methyl                   methyl.xyz                     0  comment line      2  comment line
  water                    water.xyz                      0  default           1  default
  biradical                biradical.sdf                  0  sdf               3  M  RAD      dropped
```

It is printed before any model is loaded, so every input problem is on the screen before the
first energy. Beyond 50 molecules the table stops and says how many more there are; all of them
are in the results metadata. See [Running PergamoNN](usage.md#the-log-file).
