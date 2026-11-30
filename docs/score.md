# Score a prepared binding geometry

`--calc score` evaluates the same three energy terms as `--calc binding`, but starts **after** minimization. Use it to rescore a prepared pocket without changing the coordinates. Use `--calc binding` if you need OpenMM minimization, pocket extraction or ligand optimization.

From the repository root, with the PergamoNN environment active:

```bash
pergamonn --calc score --config examples/prepared_score/ptp1b.yaml
```

Paths in this YAML are relative to the YAML file. Results are written to `score_output/score.json` next to it, or to `savedir/score.json` if configured. The default for **score** is AIMNet2-2025 gas member 0, full-range gas D3, and ligand CPCM (`b973c_cpcm`). For stock gas dispersion specify `gas_d3_range: default`. For the stock gas ensemble also set `ensemble: true` and omit `model_no`. The provided example requests CUDA; use `device: cpu` for CPU execution.

## Which coordinates are used?

| Input | Role |
| --- | --- |
| **P**: prepared pocket PDB, with explicit net charge | Supply the exact scored environment: caps and any selected cofactors, no ligand, in the bound ligand's coordinate frame. The protein-only PDB exported by binding is not sufficient on its own when a cofactor was scored. |
| **L2**: restrained bound ligand SDF | The same coordinates are used for the ligand in the complex, its isolated gas energy and its isolated CPCM energy. |
| **L3**: local ligand minimum SDF | Same ligand, protonation, explicit hydrogens and atom order as L2. Supplies the local CPCM reference. |
| **L1**: post-OpenMM ligand SDF | Included in the examples to identify the starting geometry for optimization. It is **not an input** to fixed-coordinate scoring. |

```text
interaction = Egas(P + L2) - Egas(P) - Egas(L2)
desolvation = Egas(L2) - Ecpcm(L2)
local strain = Ecpcm(L2) - Ecpcm(L3)
score = interaction + desolvation + local strain
```

Set `only_inter: true` to evaluate only the interaction energy; L3 and CPCM are then unnecessary. Otherwise a missing L3 is an error, not an instruction to optimize L2. The score does not include an entropy term. The JSON reports raw single-point energies (Hartree), the components and total (Hartree and kcal/mol), the selected models and dispersion mode, and the pocket and ligand charges.

## Reference results

[results.csv](../examples/prepared_score/results.csv) compares three cases on identical archived coordinate files, not regenerated geometries. It reports the legacy dense evaluator, the current backend with its stock gas D3 range (switching between 12 and 15 angstroms on the tested version), and the current backend with all gas pairs included for these finite nonperiodic pockets. With gas member and dispersion range matched, the largest absolute total-score difference in that comparison was **0.00785 kcal/mol**; with stock D3 the differences were **+0.363 to +0.395 kcal/mol**. The individual components are included so readers can check for cancellation. These are not bitwise or cross-platform guarantees.

PTP1B 23466 (pocket +6, ligand -2) is the runnable positive example. TYK2 ejm_31 and ejm_42 are historical numerical controls: their archived pocket charge (+5) gives an odd electron count. The public CLI rejects those inputs; do not alter their charges to force agreement with the CSV. The historical comparison used an RTX 3060 Laptop GPU, PyTorch 2.11.0+cu128 and AIMNetCentral revision `048d4008d802c57123491f9f24440e6e9d90a27f`.

## Optional settings for binding

The following **opt-in settings** are provided for review when the goal is to regenerate geometries starting from the full binding workflow. They do not change the existing defaults. These are individual keys to add to a normal binding YAML, not a standalone input.

```yaml
ensemble: false                 # single gas member, not the binding default ensemble
model_no: 0
gas_d3_range: full              # change only the selected gas calculator
opt_in_pocket: false
rotor_source: openeye           # OEChem torsions; requires a license, not OMEGA sampling
engine: ase
ase_restrained_optimizer: bfgs  # L2: full BFGS instead of the ASE default LBFGS
local_start: post_mm            # L3: start from L1 instead of L2
```

These options match the dispersion treatment, torsion selection, restrained optimizer choice and local starting geometry used in the paper comparison. They do **not** replace the current local FIRE implementation with the historical single-ligand update and convergence-check schedule. If an exact trajectory replay is needed, that optimizer policy should be reviewed separately. None of the geometry-generation options is needed for `--calc score`.

In a ligand-only check using licensed OEChem and ASE BFGS on the three archived post-MM inputs, all three ordered torsion lists matched the historical lists (10, 12 and 10 quartets for ejm_31, ejm_42 and 23466). All three optimizations converged; the largest same-frame heavy-atom RMSD from the stored L2 coordinates was below 0.000054 angstrom. This checks the restrained ligand step, not the entire OpenMM-to-score workflow.

Run the focused tests from the repository root:

```bash
python -m unittest discover -s test/score -v
# Also test both gas D3 settings on PTP1B using real model files and a CUDA GPU:
PERGAMONN_TEST_SCORE_GPU=1 python -m unittest discover -s test/score -v
```
