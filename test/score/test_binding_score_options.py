import unittest

from pergamonn_binding.calc_binding import BindingSettings, BindingSettingsError


class TestBindingScoreOptions(unittest.TestCase):
    def test_reference_settings_are_opt_in(self):
        s = BindingSettings()
        self.assertTrue(s.ensemble)
        self.assertEqual((s.gas_d3_range, s.rotor_source, s.ase_restrained_optimizer, s.local_start),
                         ('default', 'rdkit', 'lbfgs', 'bound'))
        for cfg, msg in [({'gas_d3_range': 'full'}, 'ensemble'),
                         ({'ase_restrained_optimizer': 'bfgs', 'engine': 'batched'}, 'engine'),
                         ({'local_start': 'post_mm', 'only_inter': True}, 'only_inter')]:
            with self.subTest(cfg=cfg), self.assertRaisesRegex(BindingSettingsError, msg):
                BindingSettings.from_dict(cfg)
