import copy
import json
from pathlib import Path
import tempfile
import unittest

import torch

import yaml

from src.training.recall_comparison import audit_data, plan_trials
from src.training.recall_regularized_extension import extension_plan, REGULARIZER, run
from src.training.sigreg import make_regularizer
from src.training.trainer import load_config


class RecallRegularizedExtensionTests(unittest.TestCase):
    def test_only_regularization_differs_from_original_staircase(self):
        config = load_config('configs/recall_comparison_cpu.yaml')
        originals = {entry['seed']: entry for entry in plan_trials(config)
                     if entry['variant'] == 'staircase'}
        extension = extension_plan(config)
        self.assertEqual(len(extension), 3)
        for entry in extension:
            expected = copy.deepcopy(originals[entry['seed']]['config'])
            expected['training']['regularizer'] = REGULARIZER
            self.assertEqual(entry['config'], expected)
            self.assertEqual(entry['variant'], 'staircase_sigreg')

    def test_regularizer_initialization_preserves_rng_and_has_no_parameters(self):
        torch.manual_seed(42)
        before = torch.get_rng_state().clone()
        weight, regularizer = make_regularizer(REGULARIZER)
        torch.testing.assert_close(before, torch.get_rng_state(), atol=0, rtol=0)
        self.assertEqual(weight, 0.03)
        self.assertEqual(list(regularizer.parameters()), [])

    def test_full_extension_accepts_serialized_reference_audit(self):
        config = load_config('configs/recall_comparison_cpu.yaml')
        config['model'].update(d_model=16, n_heads=2, d_ff=32, n_layers=3)
        config['data'].update(train_size=32, validation_size=32, test_size=32)
        config['training'].update(steps=1, eval_every=1, checkpoint_every=1, warmup_steps=1)
        config['study']['seeds'] = [0]
        with tempfile.TemporaryDirectory() as directory:
            reference = Path(directory) / 'reference'
            reference.mkdir()
            (reference / 'base_config.yaml').write_text(yaml.safe_dump(config))
            (reference / 'dataset_audit.json').write_text(json.dumps(audit_data(config['data'])))
            (reference / 'status.json').write_text(json.dumps(dict(state='complete', completed=[])))
            output = Path(directory) / 'extension'
            rows = run(reference, output)
            self.assertEqual(len(rows), 1)
            self.assertEqual(sum(rows[0]['final_prediction_counts'].values()), 32)
            self.assertEqual(json.loads((output / 'status.json').read_text())['state'], 'complete')


if __name__ == '__main__':
    unittest.main()
