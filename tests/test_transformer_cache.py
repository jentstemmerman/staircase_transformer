import copy
import unittest
from unittest.mock import patch

import torch

from src.models.common.transformer_block import TransformerBlock, rotary, rotary_tables


class TransformerCacheTests(unittest.TestCase):
    def test_cached_and_rebuilt_constants_give_identical_outputs_and_gradients(self):
        torch.set_num_threads(1)
        for position in ('none', 'rope'):
            for causal in (False, True):
                cached = TransformerBlock(16, 4, 32, position=position)
                uncached = copy.deepcopy(cached)
                for length in (10, 26, 10):
                    x = torch.randn(2, length, 16, requires_grad=True)
                    y = x.detach().clone().requires_grad_()
                    valid = torch.ones(2, length, dtype=torch.bool)
                    valid[:, :2] = False
                    cached.zero_grad(set_to_none=True)
                    uncached.zero_grad(set_to_none=True)
                    a = cached(x, valid, causal=causal)
                    uncached._rope_cache = uncached._causal_cache = None
                    b = uncached(y, valid, causal=causal)
                    torch.testing.assert_close(a, b, atol=0, rtol=0)
                    a.square().sum().backward()
                    b.square().sum().backward()
                    torch.testing.assert_close(x.grad, y.grad, atol=0, rtol=0)
                    for pa, pb in zip(cached.parameters(), uncached.parameters()):
                        torch.testing.assert_close(pa.grad, pb.grad, atol=0, rtol=0)

    def test_tables_are_reused_bounded_and_absent_from_checkpoints(self):
        block = TransformerBlock(16, 4, 32, position='rope')
        original_keys = set(block.state_dict())
        x = torch.randn(2, 10, 16)
        valid = torch.ones(2, 10, dtype=torch.bool)
        with patch('src.models.common.transformer_block.rotary_tables', wraps=rotary_tables) as build:
            block(x, valid)
            tables, mask = block._rope_cache, block._causal_cache
            block(x, valid)
            self.assertIs(tables, block._rope_cache)
            self.assertIs(mask, block._causal_cache)
            self.assertEqual(build.call_count, 1)
            block(torch.randn(2, 26, 16), torch.ones(2, 26, dtype=torch.bool))
            self.assertEqual(build.call_count, 2)
        self.assertEqual(set(block.state_dict()), original_keys)
        block.double()
        self.assertIsNone(block._rope_cache)
        self.assertIsNone(block._causal_cache)
        block(torch.randn(2, 26, 16, dtype=torch.float64))
        self.assertEqual(block._rope_cache[1][0].dtype, torch.float64)


if __name__ == '__main__':
    unittest.main()
