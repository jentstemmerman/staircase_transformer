"""Four matched query-resampling/edge-order interventions at fixed data size."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import yaml

from src.benchmarks import make_dataset
from .trainer import evaluate_checkpoint, load_config, write_json
from .validation_width_sweep import run_sweep


ARMS = {'neither': (False, False), 'shuffle_only': (False, True),
        'query_only': (True, False), 'both': (True, True)}


def arm_config(base, arm):
    config = copy.deepcopy(base)
    q, s = ARMS[arm]
    config['data'].update(query_resampling=q, edge_order_shuffling=s)
    return config


def audit_interventions(base, samples=256):
    """Check cross-arm input streams with matched indices/nonces, independent of models."""
    datasets = {arm: make_dataset(arm_config(base, arm)['data'], 'train') for arm in ARMS}
    digests = {arm: hashlib.sha256() for arm in ARMS}
    changes = dict(queries=0, orders=0)
    for offset in range(samples):
        index, nonce = offset % len(datasets['neither']), 1000000007 + offset
        examples = {arm: dataset.sample_training(index, nonce) for arm, dataset in datasets.items()}
        original = datasets['neither'][index]
        assert examples['neither']['tokens'].equal(original['tokens'])
        for arm, example in examples.items():
            digests[arm].update(example['tokens'].numpy().tobytes())
            digests[arm].update(str(example['label']).encode())
            assert example['label'] == original['label']
            assert example['metadata']['graph_id'] == original['metadata']['graph_id']
        for field in ('source', 'target'):
            assert examples['shuffle_only']['metadata'][field] == original['metadata'][field]
            assert examples['query_only']['metadata'][field] == examples['both']['metadata'][field]
        edges = {arm: datasets[arm].decode_edges(example['tokens'], sort=False)
                 for arm, example in examples.items()}
        assert edges['neither'] == edges['query_only']
        assert edges['shuffle_only'] == edges['both']
        changes['queries'] += any(examples['query_only']['metadata'][field] != original['metadata'][field]
                                  for field in ('source', 'target'))
        changes['orders'] += edges['shuffle_only'] != edges['neither']
    assert changes['queries'] and changes['orders']
    return dict(samples=samples, changes=changes,
                stream_hashes={arm: digest.hexdigest() for arm, digest in digests.items()},
                component_streams_matched=True)


def report(output, stages):
    write_json(output / 'results.json', dict(arms=stages))
    lines = ['# Query resampling and edge-order factorial study', '',
             'All four arms use identical base examples, validation inputs, model settings '
             'and full update budgets. Independent component RNG streams match across arms. '
             'No early stopping or test inference. Training metrics distinguish online '
             'augmented samples from replay of fixed base examples. One seed; exploratory.', '',
             '| Arm | Model | Best validation | Final validation | Final online training | Fixed training replay |',
             '| --- | --- | ---: | ---: | ---: | ---: |']
    for stage in stages:
        for row in stage['runs']:
            lines.append(f"| {stage['arm']} | {row['variant']} | {row['validation_accuracy']:.2%} | "
                         f"{row['final_validation_accuracy']:.2%} | {row['final_training_accuracy']:.2%} | "
                         f"{row['fixed_training_accuracy']:.2%} |")
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')


def run(base, output, resume=False, prepare_only=False):
    output = Path(output)
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
        (output / 'base_config.yaml').write_text(yaml.safe_dump(base, sort_keys=False))
        write_json(output / 'intervention_audit.json', audit_interventions(base))
        for arm in ARMS:
            run_sweep(arm_config(base, arm), output / arm, prepare_only=True)
        audits = [json.loads((output / arm / 'dataset_audit.json').read_text()) for arm in ARMS]
        assert all(audit['splits'] == audits[0]['splits'] for audit in audits)
    elif load_config(output / 'base_config.yaml') != base:
        raise ValueError('Resume configuration changed')
    status = dict(state='prepared' if prepare_only else 'running', active=None,
                  completed=[], total_arms=4, total_runs=4 * len(base['study']['variants']) *
                  len(base['study']['widths']) * len(base['study']['seeds']))
    write_json(output / 'status.json', status)
    if prepare_only:
        return
    stages = []
    try:
        for arm in ARMS:
            status['active'] = arm
            write_json(output / 'status.json', status)
            print(f'ARM {arm}', flush=True)
            result = run_sweep(arm_config(base, arm), output / arm, resume=True)
            for row in result['runs']:
                training = evaluate_checkpoint(output / arm / row['id'] / 'last.pt', 'train')
                if training['dataset_fingerprint'] != row['fingerprints']['train']:
                    raise ValueError('Fixed training replay fingerprint mismatch')
                row['fixed_training_accuracy'] = training['metrics']['accuracy']
                row['fixed_training_loss'] = training['metrics']['loss']
            stages.append(dict(arm=arm, runs=result['runs']))
            report(output, stages)
            status['completed'].append(arm)
            write_json(output / 'status.json', status)
        status.update(state='complete', active=None)
        write_json(output / 'status.json', status)
        return stages
    except BaseException as error:
        status.update(state='failed', error=repr(error))
        write_json(output / 'status.json', status)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--detach', action='store_true')
    args = parser.parse_args()
    if args.detach:
        log = Path(str(args.output) + '.launch.log')
        command = [sys.executable, '-u', '-m', 'src.training.augmentation_factorial',
                   '--config', args.config, '--output', args.output]
        if args.resume:
            command.append('--resume')
        with log.open('x', buffering=1) as stream:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        Path(str(args.output) + '.pid').write_text(str(process.pid) + '\n')
        print(json.dumps(dict(pid=process.pid, log=str(log))), flush=True)
        return
    run(load_config(args.config), args.output, args.resume, args.prepare_only)


if __name__ == '__main__':
    main()
