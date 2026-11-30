# Single points: `--calc instant`

`--calc instant` computes properties of the input structures as they are, without moving
any atom. For every molecule of every input file it can compute:

| property | switch | result keys |
|---|---|---|
| gas-phase energy, the ensemble | `Egas` (default on) | `E_<gas>_gas_hartrees` |
| gas-phase energy, one member | `Egas` + `ensemble: False`, `model_no` | `E_<gas>_gas_<n>_hartrees` (the member number is in the label) |
| implicit-solvent (CPCM) energy | `Esol` | `E_<cpcm>_hartrees` |
| QBC: the 4 member energies and their standard deviation | `do_qbc` | `E_<gas>_gas_<n>_hartrees`, `Egas_std_hartrees`, `Egas_std_kcal` |
| electronic solvation energy E(CPCM) − E(gas) | `compute_solvation` | `E_solvation_hartrees`, `E_solvation_kcal` |
| atomic charges of every model (AIMNet2) | always | `atomic_charges_<label>` |
| forces and the largest atomic force | `write_forces` | `forces_<label>_eV_per_A`, `fmax_<label>_eV_per_A` |

`<label>` is the model label from the registry:

- gas models: `aimnet2_2025_gas`, `b973c_gas`, `wb97m_gas`, `aimnet2_nse_gas`,
    `mace_off24_gas`, `mace_omol_0_gas`;
- CPCM models: `b973c_cpcm`, `aimnet2_pd`;
- ANI-2x: `ani2x_gas`.

All molecules are evaluated together in batches, so thousands of molecules take seconds to
minutes on a laptop CPU.

## Examples

Gas-phase energies with the default model and the QBC uncertainty:

```yaml
in_sdf: ethanol.sdf
model_name: aimnet2-2025
do_qbc: True
out_dir: qbc_run
logfile: qbc_run.log
```

One member of the ωB97M-D3 model, on every SDF file of a folder:

```yaml
inp_dir: input_files
model_name: wb97m
ensemble: False
model_no: 0
out_dir: wb97m_m0
```

Electronic solvation energy in water (B97-3c gas and B97-3c/CPCM, both ensembles):

```yaml
inp_dir: input_files
model_name: b973c
compute_solvation: True
out_dir: solvation
```

Open-shell molecules (radicals) with AIMNet2-NSE:

```yaml
in_sdf: radicals.sdf          # multiplicity from the SD property 'multiplicity' or the radicals
model_name: aimnet2-nse
```

Pd complexes in THF:

```yaml
in_sdf: pd_complexes.sdf
model_name: aimnet2-pd        # a CPCM model: Esol only
```

## Cross-checks against aimnetcentral and mace-torch

The test suite checks the numbers against the packages that own the models, so an error in
PergamoNN's own wrappers (units, batching, the long-range settings) shows up as a
disagreement: `test/instantaneous_props/cross_check_models.py` compares the energy of
`aimnet2-2025:0` with aimnetcentral's own `AIMNet2Calculator`, and of `mace-off24` with
mace-torch's own `MACECalculator`, on water and ethanol. Both sides load the same model file
and the same coordinates; the reference applies the same long-range settings PergamoNN asks
for ([Models](models.md#long-range-terms-dispersion-and-coulomb)). The tolerance is
2·10⁻⁶ hartree (0.0013 kcal/mol), which is the float32 noise of the `.pt` models and the
packing of several molecules into one call. The table is written to `cross_check.json` as well,
and the test dashboard shows it as its own section of the suite. See [Tests](tests.md).

## Settings

| key | meaning | default |
|---|---|---|
| `in_sdf` | input file(s) of the input folder ([Running PergamoNN](usage.md#input-molecules)) | every `*.sdf` of it |
| `inp_path`, `inp_dir`, `out_path`, `out_dir`, `logfile` | paths ([Running PergamoNN](usage.md#paths)) | folder of the YAML, `input_files`, folder of the YAML, stem of the YAML, none |
| `pickle_out` | file name (in the output folder) | `pergamonn_instantaneous_results.pkl` |
| `overwrite_pickle` | rewrite the results pickle instead of merging into it | `False` |
| `model` | `aimnet` (all registry models) or `ani` | `aimnet` |
| `model_name` | gas model, or a CPCM model ([Models](models.md)) | `aimnet2-2025` |
| `ensemble`, `model_no` | the gas ensemble, or member `model_no` | `True`, `0` |
| `Egas` | gas-phase energy | `True` |
| `Esol` | CPCM energy (`b973c_cpcm`, water; or the CPCM `model_name`) | `False` |
| `do_qbc` | the 4 gas members and their spread | `False` |
| `compute_solvation` | E(CPCM) − E(gas) | `False` |
| `write_forces` | forces and fmax in the results | `False` |
| `mult` | spin multiplicity of every molecule ([Models](models.md#spin-multiplicity)) | from each molecule |
| `gas_d3_range` | `full` (the whole D3 sum) or `default` (aimnet's 15 Å cutoff) | `full` |
| `gas_smoothing_fraction` | width of the D3 taper, as a fraction of the cutoff | `0.0` |
| `gas_lr_coulomb` | long-range Coulomb: `simple`, `dsf`, `ewald` or `pme` | `simple` |
| `device`, `gpuid`, `batchsize_atoms` | [Running PergamoNN](usage.md#device-and-batch-size) | `cpu`, `0`, automatic |

The three `gas_*` keys set the long-range terms of the `.pt` models; the defaults ask for the whole D3 sum and need not be given. See [Models](models.md#long-range-terms-dispersion-and-coulomb).

**Rules between the switches** (applied in this order and shown in the settings block):

1. `compute_solvation: True` → `Egas` and `Esol` are switched on.
2. `Egas: False` → `Esol` is on, `do_qbc` is off, and the CPCM ensemble is used.
3. `do_qbc: True` → `ensemble` is on (the gas energy is the ensemble; the members are listed
      separately).
4. A CPCM `model_name` (`aimnet2-pd`) → `Esol` only. `do_qbc` and `compute_solvation` are
      errors.
5. `model: ani` → gas-phase energies only. `Esol`, `do_qbc` and `compute_solvation` are
      errors.
6. `ensemble: False` applies to the gas model only. The CPCM model is always the ensemble
      (warning).

**The solvation energy** follows the standard sign convention:

- E_solvation = E(CPCM) − E(gas); negative means stabilized by the solvent.
- It is a difference of electronic energies at the input geometry, **not** a solvation free
    energy.
- The gas model should be at the CPCM model's level, B97-3c (`b973c` or `aimnet2-2025`);
    other gas models give a warning.

## Outputs

All outputs are written to the output folder.

**The results pickle**: `{input file stem: {molecule: {key: value}}}`, with the keys of the
table at the top.

```text
results
├── 'ethanol'                         input file stem (ethanol.sdf)
│   ├── 'ethanol'                     molecule title, or 'molecule <i>' when the SDF has none
│   │   ├── 'E_<label>_hartrees'      one per model that ran
│   │   ├── 'atomic_charges_<label>'  list, one value per atom
│   │   └── ...                       the keys of the table above
│   └── 'molecule 2'                  the next molecule of that file
├── 'water'                           the next input file
└── 'timings'                         the run itself (reserved key)
```

Example, `ethanol.sdf` with `do_qbc: True`:

```python
{
    'ethanol': {
        'ethanol': {
            'E_aimnet2_2025_gas_hartrees': -154.97003876,
            'atomic_charges_aimnet2_2025_gas': [ ... one value per atom ... ],
            'E_aimnet2_2025_gas_0_hartrees': -154.97009068,
            'E_aimnet2_2025_gas_1_hartrees': -154.96990782,
            'E_aimnet2_2025_gas_2_hartrees': -154.97029354,
            'E_aimnet2_2025_gas_3_hartrees': -154.96986301,
            'Egas_std_hartrees': 0.00017003,
            'Egas_std_kcal': 0.1067
        }
    }
}
```

Extra fields for some molecules:

- `multiplicity`: for molecules with multiplicity > 1;
- `error_<label>`: the molecule could not be computed with that model, and the reason
  (unsupported element, charge, multiplicity);
- `error_multiplicity`: no valid multiplicity could be found.

The energies of a molecule that failed are `None`.

Other outputs:

- **`<stem>_result.sdf`**: the input molecules with every result stored as SD properties.
- **The log**: the settings block, then the progress of the run.

Energies are in Hartree, also converted to kcal/mol for the derived quantities. Forces are
in eV/Å, charges in e. MACE models do not give atomic charges, so no `atomic_charges_` key
is written for them.

### The file itself

The results file is a pickle of plain python objects only — dicts, lists, floats, ints,
strings, bools and `None` — so it is read back anywhere, without PergamoNN, numpy or RDKit:

```python
import pickle

with open('water_out/pergamonn_instantaneous_results.pkl', 'rb') as fh:
    results = pickle.load(fh)
```

Beside the input blocks the file has one reserved key, `timings`, with the stages and parts of
the run and the machine it ran on ([Timings](usage.md#timings)). Everything else at the top
level is an input file stem, so a reader that walks the results skips that one key:

```python
inputs = {k: v for k, v in results.items() if k != 'timings'}
```

A rerun merges into the file: the blocks of the input files it computed are replaced, the
others are kept, and `timings` describes the last run. `overwrite_pickle: True` rewrites the
file instead.

