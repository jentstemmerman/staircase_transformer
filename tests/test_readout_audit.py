import unittest

from src.analysis.readout_audit import audit_readouts
from src.training.trainer import load_config


class ReadoutAuditTests(unittest.TestCase):
    def test_global_clipping_changes_matched_gradients_and_restricted_path_matches(self):
        config = load_config('configs/smoke.yaml')
        config['data']['train_size'] = 32
        config['training'].update(device='cpu', cpu_threads=1, batch_size=8,
                                  grad_clip=0.01, warmup_steps=3, steps=3)
        result = audit_readouts(config, seeds=[0], steps=3)
        free, restricted = result['cases']
        first = free['steps'][0]
        self.assertEqual(first['logits_max_abs'], 0)
        self.assertEqual(first['raw_backbone_grad_max_abs'], 0)
        self.assertGreater(first['extra_head_grad_norm'], 0)
        self.assertGreater(first['concat_global_grad_norm'], first['last_global_grad_norm'])
        self.assertLess(first['concat_clip_factor'], first['last_clip_factor'])
        self.assertGreater(first['clipped_backbone_grad_max_abs'], 0)
        for step in restricted['steps']:
            for key in ('logits_max_abs', 'raw_backbone_grad_max_abs', 'clipped_backbone_grad_max_abs',
                        'backbone_parameters_after_max_abs', 'extra_head_grad_norm', 'extra_head_weight_norm'):
                self.assertEqual(step[key], 0, key)
            self.assertEqual(step['last_global_grad_norm'], step['concat_global_grad_norm'])


if __name__ == '__main__':
    unittest.main()
