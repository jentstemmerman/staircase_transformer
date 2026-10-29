import copy
import json
from pathlib import Path
import tempfile
import unittest

from src.training.hop_ladder import ladder_plan, run_ladder
from src.analysis.hop_ladder import compare_ladders
from src.training.trainer import load_config


class HopLadderTests(unittest.TestCase):
    def test_plan_preserves_settings_and_smoke_run_records_both_hops(self):
        base = load_config('configs/graph_random_hop_ladder_8000.yaml')
        original = copy.deepcopy(base)
        plan = ladder_plan(base)
        self.assertEqual([hop for hop, _ in plan], list(range(1, 9)))
        for hop, config in plan:
            expected = copy.deepcopy(base)
            expected['data']['hops'] = [hop]
            self.assertEqual(config, expected)
        self.assertEqual(base, original)
        base['data'].update(train_size=16, validation_size=8, test_size=8)
        base['training'].update(device='cpu', batch_size=8, warmup_steps=1,
                                eval_every=1, checkpoint_every=1)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'ladder'
            status = run_ladder(base, output, max_hops=2, steps=2, seeds=[0])
            self.assertEqual(status['state'], 'complete')
            self.assertEqual(status['completed_hops'], [1, 2])
            report = json.loads((output / 'ladder_summary.json').read_text())
            self.assertEqual(len(report['runs']), 4)
            self.assertTrue(report['dataset_fingerprints_and_selection_verified'])
            self.assertTrue((output / 'test_by_hops.png').exists())
            baseline = Path(temporary) / 'causal'
            baseline_status = run_ladder(base, baseline, max_hops=2, steps=2, seeds=[0],
                                         architectures=['causal', 'bidirectional'], readouts=['last'],
                                         reference=output)
            self.assertEqual(baseline_status['state'], 'complete')
            baseline_report = json.loads((baseline / 'ladder_summary.json').read_text())
            self.assertEqual(len(baseline_report['runs']), 4)
            for hop in (1, 2):
                first = json.loads((output / f'hops_{hop}/dataset_audit.json').read_text())
                second = json.loads((baseline / f'hops_{hop}/dataset_audit.json').read_text())
                self.assertEqual(first, second)
                row = next(r for r in baseline_report['runs'] if r['hops'] == hop and
                           r['architecture'] == 'causal')
                control = next(r for r in report['runs'] if r['hops'] == hop and r['readout'] == 'last')
                self.assertEqual(row['architecture'], 'causal')
                self.assertEqual(row['parameters'], control['parameters'])
                encoder = next(r for r in baseline_report['runs'] if r['hops'] == hop and
                               r['architecture'] == 'bidirectional')
                self.assertEqual(encoder['parameters'] - control['parameters'], base['model']['d_model'])
            combined = json.loads((baseline / 'architecture_comparison.json').read_text())
            self.assertEqual(len(combined['summary']), 8)
            self.assertTrue(combined['matched_configs_and_datasets_verified'])
            self.assertTrue((baseline / 'architecture_comparison.png').exists())
            audit_path = baseline / 'hops_1/dataset_audit.json'
            changed = json.loads(audit_path.read_text())
            changed['splits']['test']['fingerprint'] = 'wrong'
            audit_path.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, 'Dataset audits differ'):
                compare_ladders(output, baseline)
            with self.assertRaises(FileExistsError):
                run_ladder(base, output, max_hops=2, steps=2, seeds=[0])
            invalid = Path(temporary) / 'invalid'
            with self.assertRaises(ValueError):
                run_ladder(base, invalid, max_hops=2, steps=2, seeds=[0],
                           architectures=['causal'], readouts=['concat'])
            self.assertFalse(invalid.exists())


if __name__ == '__main__':
    unittest.main()
