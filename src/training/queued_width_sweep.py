"""Launch a width sweep only after a preceding sweep completes successfully."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
import yaml

from .trainer import load_config, write_json
from .width_sweep import run_width_sweep, width_plan


def wait_for_sweep(predecessor, queue_state, poll_seconds=60):
    predecessor = Path(predecessor)
    pid = int(predecessor.with_suffix('.pid').read_text().strip())
    while True:
        try:
            status = json.loads((predecessor / 'status.json').read_text())
        except json.JSONDecodeError:
            # The predecessor may be in the middle of writing its status.
            status = {'state': 'updating'}
        state = status['state']
        if state == 'complete':
            if len(status['completed']) != status['total_runs']:
                raise RuntimeError('Predecessor reports completion with missing runs')
            return
        if state in ('failed', 'interrupted'):
            raise RuntimeError(f'Predecessor is {state}; queued sweep will not start')
        if state not in ('running', 'updating'):
            raise RuntimeError(f'Unexpected predecessor state: {state}')
        try:
            os.kill(pid, 0)
        except ProcessLookupError as error:
            raise RuntimeError('Predecessor exited without successful completion') from error
        write_json(queue_state, {'state': 'waiting', 'after_output': str(predecessor),
                                 'predecessor_pid': pid})
        time.sleep(poll_seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--after-output', required=True)
    parser.add_argument('--detach', action='store_true')
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    if args.detach:
        base = load_config(args.config)
        width_plan(base)
        output.parent.mkdir(parents=True, exist_ok=True)
        frozen_config = output.with_suffix('.queued_config.yaml')
        with frozen_config.open('x') as stream:
            yaml.safe_dump(base, stream, sort_keys=False)
        log = output.with_suffix('.launch.log')
        command = [sys.executable, '-u', '-m', 'src.training.queued_width_sweep',
                   '--config', str(frozen_config), '--output', str(output),
                   '--after-output', args.after_output]
        with log.open('x', buffering=1) as stream:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        output.with_suffix('.pid').write_text(str(process.pid) + '\n')
        print(json.dumps({'pid': process.pid, 'log': str(log), 'output': str(output),
                          'after_output': args.after_output}), flush=True)
        return
    queue_state = output.with_suffix('.queue.json')
    try:
        base = load_config(args.config)
        print(f'Waiting for successful completion of {args.after_output}', flush=True)
        wait_for_sweep(args.after_output, queue_state)
        if base['training']['device'] == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable')
        write_json(queue_state, {'state': 'started', 'after_output': args.after_output})
        run_width_sweep(base, output)
        write_json(queue_state, {'state': 'complete', 'after_output': args.after_output})
    except BaseException as error:
        write_json(queue_state, {'state': 'interrupted' if isinstance(error, KeyboardInterrupt)
                                else 'failed', 'error': repr(error)})
        raise


if __name__ == '__main__':
    main()
