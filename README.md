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
| `instant` | single-point (instantaneous) properties: gas-phase energy, implicit-solvent (CPCM) energy, electronic solvation energy E(CPCM) − E(gas), query-by-committee (QBC) uncertainty, atomic charges, forces | [Single points](instant.md) |
| `opt` | geometry optimization: local (full) minimization, or restrained optimization with dihedrals, angles or bonds held at their input values (selected, or all rotatable torsions) | [Optimization](opt.md) |
| `pes` | relaxed potential energy surface scans of 1 or 2 dihedrals, angles or bonds, with three start strategies, MMFF pre-optimization and plots | [PES scans](pes.md) |
| `lcse` | ligand conformational strain energy: bound pose against its local minimum, or against the global minimum of a conformer search (RDKit or OpenEye OMEGA) | [LCSE](lcse.md) |
| `binding` | binding energy proxy of protein-ligand pairs: MM minimization, the pocket, the bound ligand, then E_interaction + E_desolvation + E_conformation | [Binding](binding.md) |
| `--test` | the test suites of the package, with an HTML dashboard of all runs | [Tests](tests.md) |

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

See [Models](models.md) for the details, the checks every model applies (elements, charge,
spin multiplicity) and the licences.

## Quick start

```bash
#
#mamba env create -f environment.yml
#mamba activate pergamonn
bash install.sh #this should be installing depending on the machine (mac/linux)

# check the installation
pergamonn --test --quick
```

A first single-point calculation, `water.yaml`:

```yaml
in_sdf: water.sdf            # input molecules (SDF)
model_name: aimnet2-2025     # the default gas-phase model
do_qbc: True                 # also the 4 ensemble members and their spread
savedir: water_out           # all outputs go here
logfile: water.log
```

```bash
pergamonn --calc instant --config water.yaml
```

The results are in `water_out/pergamonn_instantaneous_results.pkl`, in
`water_out/water_result.sdf` (the input molecules with the results as SD properties) and in
the log `water_out/water.log`.

## Contents

- [Installation](docs/installation.md): environment, the `pergamonn` command, model files, OpenEye
- [Running PergamoNN](docs/usage.md): command line, YAML files, paths, devices, logs, warnings and errors
- [Models](docs/models.md): the model registry, ensembles and members, QBC, CPCM, checks, licences, citations
- [Single points (`--calc instant`)](docs/instant.md)
- [Optimization (`--calc opt`)](docs/opt.md)
- [PES scans (`--calc pes`)](docs/pes.md)
- [Ligand strain (`--calc lcse`)](docs/lcse.md)
- [Binding energy proxy (`--calc binding`)](docs/binding.md)
- [Tests (`pergamonn --test`)](docs/tests.md)
- [YAML reference](yaml_docs/reference.md): every key of every calculation type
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
