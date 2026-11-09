import copy
import json
from pathlib import Path
import tempfile
import unittest

import torch

from src.training.hop_transfer import run_transfer, transfer_plan
from src.training.trainer import load_config, train


class HopTransferTests(unittest.TestCase):
    def test_weights_transfer_with_fresh_optimizer_and_provenance(self):
        base = load_config('configs/smoke.yaml')
        base['training'].update(device='cpu', steps=2, eval_every=1,
                                checkpoint_every=1, cpu_threads=1)
        base['data']['hops'] = [1]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            train(base, root / 'source')
            source = root / 'source/last.pt'
            original = source.read_bytes()
            config = copy.deepcopy(base)
            config['data']['hops'] = [2]
            config['training'].update(lr=0.0, steps=1)
            train(config, root / 'target', initialize_from=source)
            a = torch.load(source, weights_only=False)
            b = torch.load(root / 'target/last.pt', weights_only=False)
            for name, value in a['model'].items():
                torch.testing.assert_close(value, b['model'][name], atol=0, rtol=0)
            self.assertEqual(b['state']['step'], 1)
            self.assertEqual(b['scheduler']['last_epoch'], 1)
            self.assertTrue(all(int(s['step']) == 1 for s in b['optimizer']['state'].values()))
            self.assertEqual(b['state']['initialization']['source_step'], 2)
            self.assertEqual(original, source.read_bytes())
            with self.assertRaisesRegex(ValueError, 'combined'):
                train(config, root / 'bad', resume=source, initialize_from=source)
            config['model']['retain_input_slots'] = True
            with self.assertRaisesRegex(ValueError, 'identical model'):
                train(config, root / 'bad_policy', initialize_from=source)
            config['model'].pop('retain_input_slots')
            config['data']['order'] = 'path_first'
            # Encoding validation is independent of matching weight shapes.
            with self.assertRaisesRegex(ValueError, 'matching data encoding'):
                train(config, root / 'bad_data', initialize_from=source)

    def test_two_stage_pipeline_both_variants_and_matched_data(self):
        base = load_config('configs/graph_one_to_two_hop.yaml')
        original = copy.deepcopy(base)
        plan = transfer_plan(base, [0, 1, 2])
        self.assertEqual(len(plan), 6)
        self.assertEqual(base, original)
        base['model'].update(d_model=16, d_ff=32, n_layers=3, shift_start_layer=0)
        base['data'].update(train_size=16, validation_size=8, test_size=8)
        base['training'].pop('compile_mode')
        base['training'].update(device='cpu', steps=2, eval_every=1,
                                checkpoint_every=1, batch_size=4)
        base['study']['staircase_regularizer'].update(num_projections=4, knots=3)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'transfer'
            rows = run_transfer(base, output, [0])
            self.assertEqual(len(rows), 2)
            self.assertEqual(json.loads((output / 'status.json').read_text())['state'], 'complete')
            for hop in ('one_hop', 'two_hop'):
                runs = [json.loads((output / f'{variant}_seed0/{hop}/run.json').read_text())
                        for variant in ('normal', 'staircase_sigreg')]
                self.assertEqual(runs[0]['fingerprints'], runs[1]['fingerprints'])
            for variant in ('normal', 'staircase_sigreg'):
                run = json.loads((output / f'{variant}_seed0/two_hop/run.json').read_text())
                self.assertTrue(run['initialization']['optimizer_reset'])
                self.assertIn('one_hop/best.pt', run['initialization']['checkpoint'])
            with self.assertRaises(FileExistsError):
                run_transfer(base, output, [0])


if __name__ == '__main__':
    unittest.main()
