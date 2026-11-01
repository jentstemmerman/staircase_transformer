import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.training.queued_width_sweep import wait_for_sweep


class QueuedSweepTests(unittest.TestCase):
    def test_waits_then_starts_only_on_complete_grid(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'previous'
            root.mkdir()
            root.with_suffix('.pid').write_text(str(os.getpid()))
            status = root / 'status.json'
            status.write_text(json.dumps({'state': 'running'}))
            queue = Path(directory) / 'queue.json'
            def finish(_):
                self.assertEqual(json.loads(queue.read_text())['state'], 'waiting')
                status.write_text(json.dumps({'state': 'complete', 'completed': ['a'], 'total_runs': 1}))
            with patch('src.training.queued_width_sweep.time.sleep', side_effect=finish) as sleep:
                wait_for_sweep(root, queue)
            sleep.assert_called_once_with(60)

    def test_failed_interrupted_or_incomplete_predecessor_cannot_start(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'previous'
            root.mkdir()
            root.with_suffix('.pid').write_text(str(os.getpid()))
            for state in ('failed', 'interrupted', 'complete'):
                (root / 'status.json').write_text(json.dumps(
                    {'state': state, 'completed': [], 'total_runs': 1}))
                with self.subTest(state=state), self.assertRaises(RuntimeError):
                    wait_for_sweep(root, Path(directory) / 'queue.json')

    def test_dead_predecessor_cannot_start(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'previous'
            root.mkdir()
            root.with_suffix('.pid').write_text('12345')
            (root / 'status.json').write_text(json.dumps({'state': 'running'}))
            with patch('src.training.queued_width_sweep.os.kill', side_effect=ProcessLookupError):
                with self.assertRaisesRegex(RuntimeError, 'exited'):
                    wait_for_sweep(root, Path(directory) / 'queue.json')
