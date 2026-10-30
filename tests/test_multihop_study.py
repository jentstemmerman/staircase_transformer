import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from src.training.multihop_study import evaluate_once, make_config, run_study, select_gain, study_plan
from src.training.trainer import load_config


class MultiHopStudyTests(unittest.TestCase):
    def test_full_plan_and_validation_only_gain_selection(self):
        base = load_config('configs/graph_random_multihop_long_32000.yaml')
        original = copy.deepcopy(base)
        plan = study_plan(base)
        self.assertEqual(base, original)
        self.assertEqual(len(plan['calibration']), 12)
        self.assertEqual(len(plan['runs']), 120)
        self.assertEqual((plan['runs'][0]['hop'], plan['runs'][0]['seed']), (2, 0))
        for trial in plan['calibration']:
            self.assertEqual(trial['config']['training']['steps'], 32000)
            self.assertNotIn('schedule_steps', trial['config']['training'])
        causal = make_config(base, 2, 0, 'causal_sigreg', .01)
        concat = make_config(base, 2, 0, 'shifted_concat_sigreg', .01)
        self.assertEqual(causal['training']['regularizer'], concat['training']['regularizer'])
        self.assertEqual(causal['data'], concat['data'])
        rows = [{'gain': gain, 'hop': hop, 'seed': seed, 'validation_accuracy': .8,
                 'validation_loss': .2 if gain != .03 else .3}
                for gain in (.003, .01, .03) for hop in (1, 2) for seed in (0, 1)]
        selection = select_gain(rows, [.003, .01, .03], 4)
        self.assertEqual(selection['selected_gain'], .003)
        rows[0]['validation_accuracy'] = .6
        self.assertEqual(select_gain(rows, [.003, .01, .03], 4)['selected_gain'], .01)
        with self.assertRaisesRegex(ValueError, 'every declared calibration case'):
            select_gain(rows[:-1], [.003, .01, .03], 4)
        rows[0]['validation_accuracy'] = float('nan')
        with self.assertRaisesRegex(ValueError, 'finite and valid'):
            select_gain(rows, [.003, .01, .03], 4)

    def test_evaluation_cache_is_bound_to_checkpoint_bytes_and_step(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint, output = root / 'best.pt', root / 'validation.json'
            checkpoint.write_bytes(b'checkpoint one')
            def fake_evaluate(path, split, output):
                result = {'split': split, 'checkpoint_step': 2, 'metrics': {'count': 2}}
                output.write_text(json.dumps(result))
                output.with_name(output.stem + '_predictions.json').write_text(json.dumps([{}, {}]))
                return result
            with patch('src.training.multihop_study.evaluate_checkpoint', side_effect=fake_evaluate) as mocked:
                evaluate_once(checkpoint, 'validation', output)
                evaluate_once(checkpoint, 'validation', output)
                self.assertEqual(mocked.call_count, 1)
                checkpoint.write_bytes(b'checkpoint two')
                evaluate_once(checkpoint, 'validation', output)
                self.assertEqual(mocked.call_count, 2)
                result = json.loads(output.read_text())
                result['checkpoint_step'] = 1
                output.write_text(json.dumps(result))
                evaluate_once(checkpoint, 'validation', output)
                self.assertEqual(mocked.call_count, 3)

    def test_tiny_end_to_end_calibration_main_reuse_audits_and_resume(self):
        base = load_config('configs/graph_random_multihop_long_32000.yaml')
        base['data'].update(train_size=16, validation_size=8, test_size=8)
        base['training'].update(device='cpu', batch_size=8, warmup_steps=1,
                                eval_every=1, checkpoint_every=1, cpu_threads=1)
        base['study'].update(steps=2, hops=[1, 2], seeds=[0])
        base['study']['regularizer'].update(num_projections=8, knots=5)
        base['study']['calibration'].update(gains=[.003, .01], hops=[1], seeds=[0], steps=1)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'study'
            status = run_study(base, output)
            self.assertEqual(status['state'], 'complete')
            selection = json.loads((output / 'gain_selection.json').read_text())
            self.assertEqual(len(selection['trials']), 2)
            self.assertFalse(list((output / 'calibration').rglob('test.json')))
            rows = json.loads((output / 'results.json').read_text())
            self.assertEqual(len(rows), 10)
            self.assertTrue((output / 'summary.md').exists())
            self.assertTrue((output / 'test_by_hops.png').exists())
            self.assertTrue((output / 'source_snapshot/src/training/trainer.py').exists())
            reused = [row for row in rows if row['reused_calibration_checkpoint']]
            self.assertEqual(len(reused), 1)
            self.assertEqual(reused[0]['additional_steps'], 1)
            run_dir = output / reused[0]['id']
            checkpoint = torch.load(run_dir / 'last.pt', map_location='cpu', weights_only=False)
            self.assertEqual([row['step'] for row in checkpoint['state']['history']], [1, 2])
            self.assertEqual(checkpoint['config']['training']['steps'], 2)
            original_hashes = {row['id']: row['last_sha256'] for row in rows}
            resumed = run_study(base, output, resume=True)
            self.assertEqual(resumed['state'], 'complete')
            again = json.loads((output / 'results.json').read_text())
            self.assertEqual({row['id']: row['last_sha256'] for row in again}, original_hashes)
            with self.assertRaises(FileExistsError):
                run_study(base, output)
            changed = copy.deepcopy(base)
            changed['study']['steps'] = 3
            with self.assertRaisesRegex(ValueError, 'identical declared study plan'):
                run_study(changed, output, resume=True)


if __name__ == '__main__':
    unittest.main()
