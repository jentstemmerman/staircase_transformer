"""Opt-in scaling grid; no large experiments are run by the smoke commands."""
import argparse
import copy
import itertools
from pathlib import Path

import yaml

from src.training.trainer import load_config, train, evaluate_checkpoint


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/scaling.yaml')
    parser.add_argument('--output', default='results/scaling')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--evaluate-test', action='store_true')
    args = parser.parse_args()
    sweep = yaml.safe_load(Path(args.config).read_text())
    base = load_config(sweep['base_config'])
    grid = sweep['grid']
    for depth, length, width, architecture, seed in itertools.product(
            grid['n_layers'], grid['sequence_length'], grid['d_model'],
            sweep['architectures'], sweep['seeds']):
        config = copy.deepcopy(base)
        config['model'].update(n_layers=depth, d_model=width, d_ff=4 * width, architecture=architecture)
        config['data']['sequence_length'] = length
        config['training']['seed'] = seed
        output = Path(args.output) / f'{architecture}_L{depth}_N{length}_D{width}_seed{seed}'
        print(output, flush=True)
        if not args.dry_run:
            train(config, output)
            evaluate_checkpoint(output / 'best.pt', 'validation')
            if args.evaluate_test:
                evaluate_checkpoint(output / 'best.pt', 'test')
