"""Optional real-model test: PERGAMONN_TEST_SCORE_GPU=1 python -m unittest discover -s test/score."""
import csv
import os
from pathlib import Path
import tempfile
import unittest

import yaml

from pergamonn_binding.calc_score import run_score


@unittest.skipUnless(os.environ.get('PERGAMONN_TEST_SCORE_GPU') == '1',
                     'opt in to the CUDA test with the AIMNet2-2025 and CPCM model files')
class TestFixedGeometryReference(unittest.TestCase):
    def test_ptp1b_reference(self):
        example = Path(__file__).resolve().parents[2] / 'examples/prepared_score'
        cfg = yaml.safe_load((example / 'ptp1b.yaml').read_text())
        case = cfg['cases'][0]
        for key in ('pocket', 'bound_ligand', 'local_ligand'):
            case[key] = str(example / case[key])
        with (example / 'results.csv').open() as f:
            rows = {r['fixed_geometry_method']: r for r in csv.DictReader(f) if r['target'] == 'ptp1b'}
        fields = {'E_interaction_gas': 'interaction', 'E_desolvation': 'desolvation',
                  'E_conformation': 'local_strain', 'E_binding_proxy': 'score'}
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / 'score.yaml'
            for d3, method in [('full', 'current_full_d3'), ('default', 'current_default_d3')]:
                with self.subTest(d3=d3):
                    cfg['gas_d3_range'] = d3
                    config.write_text(yaml.safe_dump(cfg))
                    out = run_score(config)['cases'][case['id']]
                    for key, col in fields.items():
                        self.assertAlmostEqual(out[key + '_kcal'], float(rows[method][col + '_kcal_mol']),
                                               delta=0.01, msg=f'{method} {col} (kcal/mol)')
