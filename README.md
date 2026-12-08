<p align="center">
  <img src="docs/pergamonn_logo.png" alt="PergamoNN" width="900">
</p>

> [!WARNING]
> **THIS REPO IS CURRENTLY UNDER DEVELOPMENT.**
> APIs, file formats and results may change without notice, and parts of the code have not yet been fully tested or validated. Use it at your own discretion, and check results carefully before relying on them in production or published work.

> [!WARNING]
> Documentation may require corrections and will be updated in the future. Please check pergamonn/test/ for different options to run calculations.

PergamoNN runs energies, geometry optimizations, potential energy surface scans, ligand
strain energies on small and drug-like molecules, and computes binding energy proxies for scoring 
ligands with machine-learned interatomic potentials
(MLIPs): AIMNet2 (gas phase, implicit solvent, open-shell, Pd), MACE (MACE-OFF24,
MACE-OMOL-0) and ANI-2x. Every calculation is set up in one YAML file and started from the
command line:

```bash
pergamonn --calc instant --config settings.yaml
```

Many molecules are computed together: each run packs all molecules of all input files into
padded batches and evaluates them at once, on the CPU or a CUDA GPU.

## What PergamoNN can do

| `--calc` | what it computes | page |
|---|---|---|
| `instant` | single-point (instantaneous) properties: gas-phase energy, implicit-solvent (CPCM) energy, electronic solvation energy E(CPCM) − E(gas), query-by-committee (QBC) uncertainty, atomic charges, forces | [Single points](docs/instant.md) |
| `opt` | geometry optimization: local (full) minimization, or restrained optimization with dihedrals, angles or bonds held at their input values (selected, or all rotatable torsions) | [Optimization](docs/opt.md) |
| `pes` | relaxed potential energy surface scans of 1 or 2 dihedrals, angles or bonds, with three start strategies, MMFF pre-optimization and plots | [PES scans](docs/pes.md) |
| `lcse` | ligand conformational strain energy: bound pose against its local minimum, or against the global minimum of a conformer search (RDKit or OpenEye OMEGA) | [LCSE](docs/lcse.md) |
| `binding` | binding energy proxy of protein-ligand pairs: MM minimization, the pocket, the bound ligand, then E_interaction + E_desolvation + E_conformation | [Binding](docs/binding.md) |
| `--test` | the test suites of the package, with an HTML dashboard of all runs | [Tests](docs/tests.md) |

The table lists the five calculation types, but what it can compute is not limited to these. Each type
is steered by its YAML settings, and a handful of keys turn one type into a different kind of
calculation:

- **electronic solvation energy** — `compute_solvation: True` in `--calc instant` runs the
    gas model and its CPCM counterpart on the same geometries and reports
    E(CPCM) − E(gas) per molecule
- **query-by-committee uncertainty** — `do_qbc: True` evaluates every member of an ensemble
    model and reports the spread, so a molecule the model is unsure about can be spotted
    without a reference calculation
- **open-shell molecules** — `model_name: aimnet2-nse` with `mult` (from the input file, an
    SD property or the YAML) computes radicals and other spin states; `mace-omol-0` takes
    charge and spin too
- **scoring a prepared pocket** — `extract_pocket: False` in `--calc binding` starts from a
    pocket that is already extracted, capped and minimized, so a pose is scored without
    redoing the MM steps
- **organometallics and non-aqueous solvent** — `aimnet2-pd` for Pd complexes in THF
- **picking the model per run** — every type accepts any model the registry knows, so the
    same calculation can be repeated at a different level of theory, or on a different engine
    (AIMNet2, MACE, ANI-2x), for comparison

See [Running PergamoNN](docs/usage.md) and the [YAML reference](docs/yaml_reference.md) for
every key.

Models (all selected by name in the YAML; files are downloaded and checked on first use):

| model | method | phase | notes |
|---|---|---|---|
| `aimnet2-2025` (default) | AIMNet2 2025, B97-3c | gas | 4-member ensemble |
| `b973c` | AIMNet2 2024, B97-3c | gas | 4-member ensemble |
| `wb97m` | AIMNet2 2024, ωB97M-D3 | gas | 4-member ensemble |
| `aimnet2-nse` | AIMNet2-NSE, ωB97M-D3 | gas | open-shell (radicals, spin multiplicity) |
| `b973c_cpcm` | AIMNet2-CPCM, B97-3c/CPCM(water) | water | the CPCM model of the gas models, and the LCSE model |
| `aimnet2-pd` | AIMNet2-Pd, B97-3c/CPCM(THF) | THF | Pd organometallics |
| `mace-off24` | MACE-OFF24 medium, ωB97M-D3(BJ) | gas | neutral molecules only; ASL licence |
| `mace-omol-0` | MACE-OMOL-0 extra-large, ωB97M-V | gas | charge and spin; ASL licence |
| ANI-2x (`model: ani`) | ANI-2x, ωB97X/6-31G(d) | gas | H C N O F S Cl |

See [Models](docs/models.md) for the details, the checks every model applies (elements, charge,
spin multiplicity) and the licences.

## Contents

- [Installation](docs/installation.md): environment, the `pergamonn` command, model files, OpenEye
- [Running PergamoNN](docs/usage.md): command line, YAML files, paths, devices, logs, warnings and errors
- [Input files](docs/inputs.md): SDF, XYZ, SMILES and PDB, and where charge and multiplicity come from
- [Models](docs/models.md): the model registry, ensembles and members, QBC, CPCM, checks, licences, citations
- [Single points (`--calc instant`)](docs/instant.md)
- [Optimization (`--calc opt`)](docs/opt.md)
- [PES scans (`--calc pes`)](docs/pes.md)
- [Ligand strain (`--calc lcse`)](docs/lcse.md)
- [Binding energy proxy (`--calc binding`)](docs/binding.md)
- [Tests (`pergamonn --test`)](docs/tests.md)
- [YAML reference](docs/yaml_reference.md): every key of every calculation type
- [Changes from the original code](docs/changes.md)

## Citation

If you use PergamoNN in your work, please cite it:

> Gokcan, H. *PergamoNN: Molecular structure calculations with neural network potentials* (2026). https://github.com/HGokcan/pergamonn

BibTeX:

```bibtex
@software{gokcan_pergamonn_2026,
  author  = {Gokcan, H.},
  title   = {{PergamoNN}: Molecular structure calculations with neural network potentials},
  year    = {2026},
  url     = {https://github.com/HGokcan/pergamonn},
  note    = {Software under active development}
}
```

GitHub also shows a "Cite this repository" button generated from [`CITATION.cff`](CITATION.cff).

## License

PergamoNN is released under the [MIT License](LICENSE).
