"""Offline contract tests for prepared scoring. No checkpoints or GPU required."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml
from rdkit import Chem

import pergamonn
from pergamonn_binding import calc_score
from pergamonn_binding.prepared_input import read_case
from pergamonn_utilities.units import HARTREE2KCAL


EXAMPLES = Path(__file__).resolve().parents[2] / 'examples/prepared_score/inputs'


def fixture(target='ptp1b', ligand='23466'):
    folder = EXAMPLES / target / ligand
    return {
        'id': ligand,
        'pocket': str(folder / 'pocket.pdb'),
        'pocket_charge': 6 if target == 'ptp1b' else 5,
        'bound_ligand': str(folder / 'ligand_bound_L2.sdf'),
        'local_ligand': str(folder / 'ligand_local_L3.sdf'),
    }


class TestPreparedScore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)

    def config(self, cases, **kwargs):
        path = self.base / 'input.yaml'
        path.write_text(yaml.safe_dump({'cases': cases, 'device': 'cpu', **kwargs}))
        return path

    def test_cli_preserves_geometry_and_scores_all_components(self):
        case = fixture()
        pocket, bound, local = read_case(case, self.base, False)
        gas, cpcm = object(), object()

        def fake_single_points(model, systems, batch):
            self.assertGreater(batch, 0)
            if model is gas:
                complex_, p, l2 = systems
                expected = (np.concatenate([pocket[0], bound[0]]),
                            np.concatenate([pocket[1], bound[1]]), 4)
                pairs = [(complex_, expected), (p, pocket), (l2, bound)]
                energies = [-115.0, -101.0, -12.0]
            else:
                self.assertIs(model, cpcm)
                pairs = list(zip(systems, [bound, local], strict=True))
                energies = [-13.0, -13.25]
            for got, ref in pairs:
                np.testing.assert_array_equal(got[0], ref[0])
                np.testing.assert_array_equal(got[1], ref[1])
                self.assertEqual(got[2], ref[2])
            return energies

        path = self.config([case])
        with patch.object(sys, 'argv', ['pergamonn', '--calc', 'score', '--config', str(path)]), \
                patch.object(calc_score, 'make_gas', return_value=gas) as load_gas, \
                patch.object(calc_score, 'load_engrad_fn', return_value=cpcm), \
                patch('pergamonn_binding.calc_binding.single_points', side_effect=fake_single_points) as sp, \
                patch('pergamonn_binding.calc_binding.calc_binding.run', side_effect=AssertionError):
            pergamonn.main()
        self.assertEqual(sp.call_count, 2)
        self.assertEqual(load_gas.call_args.args[0::2], ('aimnet2-2025:0', 'full'))
        data = json.loads((self.base / 'score_output/score.json').read_text())['cases']['23466']
        for name, e in [('E_interaction_gas', -2.), ('E_desolvation', 1.),
                        ('E_conformation', .25), ('E_binding_proxy', -.75)]:
            self.assertAlmostEqual(data[name + '_hartrees'], e)
            self.assertAlmostEqual(data[name + '_kcal'], e * HARTREE2KCAL)
        self.assertEqual((data['pocket_charge'], data['ligand_charge']), (6, -2))

    def test_missing_local_is_an_error_only_for_full_score(self):
        case = fixture()
        del case['local_ligand']
        with patch.object(calc_score, 'make_gas') as load:
            with self.assertRaisesRegex(ValueError, 'local_ligand'):
                calc_score.run_score(self.config([case]))
            load.assert_not_called()
        with patch.object(calc_score, 'make_gas', return_value=object()), \
                patch.object(calc_score, 'load_engrad_fn', side_effect=AssertionError), \
                patch('pergamonn_binding.calc_binding.single_points', return_value=[-5., -2., -2.]) as sp:
            report = calc_score.run_score(self.config([case], only_inter=True))
        self.assertEqual(sp.call_count, 1)
        self.assertIsNone(report['cpcm_model'])
        self.assertNotIn('E_binding_proxy_kcal', report['cases']['23466'])

    def test_historical_tyk2_charges_rejected_before_model_loading(self):
        for lig in ('ejm_31', 'ejm_42'):
            with self.subTest(lig=lig), patch.object(calc_score, 'make_gas') as load:
                path = self.config([fixture(), fixture('tyk2', lig)])
                with self.assertRaisesRegex(ValueError, f'{lig}.*odd electron count'):
                    calc_score.run_score(path)
                load.assert_not_called()
                self.assertFalse((self.base / 'score_output').exists())

    def test_different_atom_order_and_explicit_charge_mismatch(self):
        case = fixture()
        mol = Chem.SDMolSupplier(case['local_ligand'], removeHs=False)[0]
        order = list(reversed(range(mol.GetNumAtoms())))
        wrong = self.base / 'wrong-order.sdf'
        with Chem.SDWriter(str(wrong)) as writer:
            writer.write(Chem.RenumberAtoms(mol, order))
        with self.assertRaisesRegex(ValueError, 'indexed chemical'):
            read_case({**case, 'local_ligand': str(wrong)}, self.base, False)
        with self.assertRaisesRegex(ValueError, 'ligand_charge'):
            read_case({**case, 'ligand_charge': 0}, self.base, False)

    def test_invalid_settings_do_not_load_models(self):
        for cfg in ({'gas_d3_range': 'invalid'}, {'ensemble': True, 'gas_d3_range': 'full'},
                    {'only_inter': 'false'}, {'mm_nsteps': 100}, {'batchsize_atoms': 0}):
            with self.subTest(cfg=cfg), patch.object(calc_score, 'make_gas') as load:
                with self.assertRaises(ValueError):
                    calc_score.run_score(self.config([fixture()], **cfg))
                load.assert_not_called()

if __name__ == '__main__':
    unittest.main()
