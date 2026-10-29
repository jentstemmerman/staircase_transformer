"""Run fresh, separate single-hop readout comparisons in increasing difficulty."""

import argparse
import copy
from pathlib import Path

import torch
import yaml

from src.analysis.graph_data_audit import audit_graph_data
from src.analysis.hop_ladder import compare_ladders, report_ladder
from .comparison import comparison_plan, run_comparison
from .trainer import load_config, write_json


def ladder_plan(base, max_hops=8, steps=8000):
    if max_hops < 1 or steps < 1:
        raise ValueError('Hop count and training budget must be positive')
    if base['data'].get('task', 'graph') != 'graph':
        raise ValueError('Hop ladder requires the graph task')
    configs = []
    for hop in range(1, max_hops + 1):
        config = copy.deepcopy(base)
        config['data']['hops'] = [hop]
        config['training']['steps'] = steps
        configs.append((hop, config))
    return configs


def run_ladder(base, output, max_hops=8, steps=8000, seeds=(0, 1, 2),
               architectures=('shifted',), readouts=('last', 'concat'), reference=None):
    plan = ladder_plan(base, max_hops, steps)
    for _, config in plan:
        comparison_plan(config, architectures, seeds, readouts)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    status = {'kind': 'separate_single_hop_training', 'steps_per_run': steps,
              'seeds': list(seeds), 'max_hops': max_hops, 'completed_hops': [],
              'architectures': list(architectures), 'readouts': list(readouts),
              'reference': str(reference) if reference is not None else None,
              'state': 'running'}
    write_json(output / 'status.json', status)
    for hop, config in plan:
        status['active_hop'] = hop
        write_json(output / 'status.json', status)
        directory = output / f'hops_{hop}'
        directory.mkdir()
        (directory / 'base_config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
        print(f'=== Single-hop task {hop}/{max_hops}, {steps} steps per fresh run ===', flush=True)
        try:
            audit = audit_graph_data(config)
            write_json(directory / 'dataset_audit.json', audit)
            run_comparison(config, directory, architectures, seeds, readouts, True)
            status['completed_hops'].append(hop)
            write_json(output / 'status.json', status)
            report_ladder(output)
            if reference is not None:
                compare_ladders(reference, output)
        except Exception as error:
            status.update(state='failed', error=f'{type(error).__name__}: {error}')
            write_json(output / 'status.json', status)
            raise
    status.update(state='complete', active_hop=None)
    write_json(output / 'status.json', status)
    report_ladder(output)
    if reference is not None:
        compare_ladders(reference, output)
    return status


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/graph_random_hop_ladder_8000.yaml')
    parser.add_argument('--output', required=True)
    parser.add_argument('--max-hops', type=int, default=8)
    parser.add_argument('--steps', type=int, default=8000)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--architectures', nargs='+', default=['shifted'],
                        choices=['causal', 'shifted', 'scratchpad', 'bidirectional'])
    parser.add_argument('--readouts', nargs='+', default=['last', 'concat'], choices=['last', 'concat'])
    parser.add_argument('--reference', help='Completed matching ladder to compare after each stage')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('This experiment requires CUDA; refusing a silent CPU fallback')
    run_ladder(load_config(args.config), args.output, args.max_hops, args.steps, args.seeds,
               args.architectures, args.readouts, args.reference)
