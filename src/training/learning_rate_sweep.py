"""Validation-only staircase+SIGReg learning-rate tuning with immutable references."""

import argparse
import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
from statistics import mean, stdev
import subprocess
import sys

import torch
import yaml

from .trainer import load_config, train, write_json
from .width_sweep import width_plan


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def learning_rate_plan(base):
    settings = base['study']
    rates = settings['learning_rates']
    if (not rates or len(set(rates)) != len(rates)
            or any(not math.isfinite(rate) or rate <= 0 for rate in rates)):
        raise ValueError('learning_rates must be distinct positive finite numbers')
    if settings['variants'] != ['staircase']:
        raise ValueError('Learning-rate tuning is restricted to staircase + SIGReg')
    entries = width_plan(base)
    plan = []
    for width in settings['widths']:
        for rate in rates:
            for entry in entries:
                if entry['width'] != width:
                    continue
                config = copy.deepcopy(entry['config'])
                config['training']['lr'] = rate
                plan.append({**entry, 'lr': rate, 'config': config,
                             'id': f'width_{width}/lr_{rate:g}/staircase_seed{entry["seed"]}'})
    return plan


def effective_config(config):
    return {key: config[key] for key in ('model', 'data', 'training')}


def read_trial(directory, config):
    """Read validation history, verifying budget/config/checkpoint selection.

    Deliberately never read test metrics or run test inference.
    """
    directory = Path(directory)
    with (directory/'history.csv').open() as stream:
        history = list(csv.DictReader(stream))
    if not history or int(history[-1]['step']) != config['training']['steps']:
        raise ValueError(f'Incomplete trial budget: {directory}')
    selected = max(history, key=lambda row: float(row['validation_accuracy']))
    best = torch.load(directory/'best.pt', map_location='cpu', weights_only=False)
    last = torch.load(directory/'last.pt', map_location='cpu', weights_only=False)
    for checkpoint in (best, last):
        if effective_config(checkpoint['config']) != effective_config(config):
            raise ValueError(f'Trial effective config mismatch: {directory}')
    if (best['state']['step'] != int(selected['step'])
            or last['state']['step'] != config['training']['steps']
            or best['fingerprints'] != last['fingerprints']):
        raise ValueError(f'Trial checkpoint selection/budget mismatch: {directory}')
    final = history[-1]
    return {'validation_accuracy': float(selected['validation_accuracy']),
            'validation_loss': float(selected['validation_loss']),
            'selected_step': int(selected['step']), 'steps': int(final['step']),
            'final_validation_accuracy': float(final['validation_accuracy']),
            'final_training_accuracy': float(final['train_accuracy']),
            'final_training_loss': float(final['train_loss']),
            'final_regularizer_loss': (float(final['regularizer_loss'])
                                       if config['training'].get('regularizer', {}).get('weight', 0) else 0.),
            'fingerprints': last['fingerprints'],
            'best_checkpoint_sha256': sha256(directory/'best.pt'),
            'last_checkpoint_sha256': sha256(directory/'last.pt')}


def summarize(rows, base):
    groups, selected = [], {}
    for width in base['study']['widths']:
        complete_width = True
        candidates = []
        for rate in base['study']['learning_rates']:
            group = [r for r in rows if r['width'] == width and r['lr'] == rate]
            complete = ({r['seed'] for r in group} == set(base['study']['seeds'])
                        and len(group) == len(base['study']['seeds']))
            complete_width &= complete
            if not group:
                continue
            val = [r['validation_accuracy'] for r in group]
            result = {'width': width, 'lr': rate, 'seeds': [r['seed'] for r in group],
                      'complete': complete, 'validation_accuracy_mean': mean(val),
                      'validation_accuracy_std': stdev(val) if len(val) > 1 else None,
                      'validation_loss_mean': mean(r['validation_loss'] for r in group),
                      'all_seeds_above_95_percent': complete and min(val) >= .95}
            groups.append(result)
            if complete:
                candidates.append(result)
        if complete_width and candidates:
            winner = min(candidates, key=lambda g: (-g['validation_accuracy_mean'],
                                                    g['validation_loss_mean'], g['lr']))
            selected[str(width)] = winner['lr']
    return groups, selected


def report(output, rows, base):
    groups, selected = summarize(rows, base)
    result = {'policy': 'Validation only; mean best validation accuracy across all seeds, '
                       'then lower validation CE at selected checkpoints, then lower LR. '
                       'Select a rate only after every rate/seed at a width completes.',
              'selected_learning_rates': selected, 'runs': rows, 'summary': groups}
    write_json(output/'results.json', result)
    lines = ['# Staircase + SIGReg learning-rate tuning', '', result['policy'], '',
             'No test metrics are read and no test inference is performed. Six original '
             '0.001 runs are immutable references; all other rates train fresh with the '
             'same full budget and schedule. Tuning is exploratory after the original comparison.', '',
             '| Width | LR | Seeds | Validation mean ± SD | Validation CE | All seeds ≥95% |',
             '|---:|---:|---:|---:|---:|:---:|']
    for g in groups:
        sd = f"{g['validation_accuracy_std']:.2%}" if g['validation_accuracy_std'] is not None else '—'
        lines.append(f"| {g['width']} | {g['lr']:g} | {len(g['seeds'])} | "
                     f"{g['validation_accuracy_mean']:.2%} ± {sd} | {g['validation_loss_mean']:.4f} | "
                     f"{'yes' if g['all_seeds_above_95_percent'] else 'no'} |")
    lines.extend(['', 'Selected rates after complete grids: ' + json.dumps(selected), ''])
    (output/'REPORT.md').write_text('\n'.join(lines))
    return result


def run_learning_rate_sweep(base, output):
    plan = learning_rate_plan(base)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output/'base_config.yaml').write_text(yaml.safe_dump(base, sort_keys=False))
    write_json(output/'plan.json', plan)
    # Retain the exact implementation used, including trainer/compiler/data code.
    repo = Path(__file__).resolve().parents[2]
    manifest = {}
    for path in (repo/'src').rglob('*.py'):
        relative = path.relative_to(repo)
        target = output/'source_snapshot'/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        manifest[str(relative)] = sha256(path)
    write_json(output/'source_manifest.json', manifest)
    def verify_sources():
        for relative, digest in manifest.items():
            if sha256(repo/relative) != digest:
                raise ValueError(f'Source changed during learning-rate sweep: {relative}')
    status = {'state': 'running', 'active': None, 'completed': [], 'total_runs': len(plan)}
    rows, bindings = [], []
    write_json(output/'status.json', status)
    reference_root = Path(base['study']['reference_root'])
    reference_rate = base['study']['reference_lr']
    try:
        # Bind every original reference before new training. No copying or mutation.
        for entry in plan:
            if entry['lr'] != reference_rate:
                continue
            directory = reference_root/f'width_{entry["width"]}'/f'staircase_seed{entry["seed"]}'
            metrics = read_trial(directory, entry['config'])
            row = {k: entry[k] for k in ('id', 'width', 'lr', 'seed')}
            row.update(metrics, source='immutable_reference', directory=str(directory))
            rows.append(row)
            status['completed'].append(entry['id'])
            for name in ('best.pt', 'last.pt'):
                bindings.append({'path': str(directory/name), 'sha256': sha256(directory/name)})
        if len(rows) != len(base['study']['widths'])*len(base['study']['seeds']):
            raise ValueError('Every width/seed requires its unchanged reference learning rate')
        if any(row['fingerprints'] != rows[0]['fingerprints'] for row in rows):
            raise ValueError('Reference runs do not share the same datasets')
        write_json(output/'immutable_references.json', bindings)
        report(output, rows, base)
        write_json(output/'status.json', status)
        for entry in plan:
            if entry['lr'] == reference_rate:
                continue
            verify_sources()
            status['active'] = entry['id']
            write_json(output/'status.json', status)
            print(f'LR TRIAL {len(rows)+1}/{len(plan)} {entry["id"]}', flush=True)
            directory = output/entry['id']
            train(entry['config'], directory)
            metrics = read_trial(directory, entry['config'])
            if metrics['fingerprints'] != rows[0]['fingerprints']:
                raise ValueError('Learning-rate trial dataset mismatch')
            row = {k: entry[k] for k in ('id', 'width', 'lr', 'seed')}
            row.update(metrics, source='fresh', directory=str(directory))
            rows.append(row)
            status['completed'].append(entry['id'])
            report(output, rows, base)
            write_json(output/'status.json', status)
        verify_sources()
        for binding in bindings:
            if sha256(binding['path']) != binding['sha256']:
                raise ValueError('Immutable reference checkpoint changed')
        status.update(state='complete', active=None)
        write_json(output/'status.json', status)
        return report(output, rows, base)
    except BaseException as error:
        status.update(state='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                      error=repr(error))
        write_json(output/'status.json', status)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--detach', action='store_true')
    args = parser.parse_args()
    base = load_config(args.config)
    learning_rate_plan(base)
    if args.detach:
        output = Path(args.output)
        if output.exists():
            raise FileExistsError(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        frozen = output.with_suffix('.launch_config.yaml')
        with frozen.open('x') as stream:
            yaml.safe_dump(base, stream, sort_keys=False)
        log = output.with_suffix('.launch.log')
        command = [sys.executable, '-u', '-m', 'src.training.learning_rate_sweep',
                   '--config', str(frozen), '--output', args.output]
        with log.open('x', buffering=1) as stream:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        output.with_suffix('.pid').write_text(str(process.pid)+'\n')
        print(json.dumps({'pid': process.pid, 'log': str(log), 'output': args.output}), flush=True)
        return
    if base['training']['device'] == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    run_learning_rate_sweep(base, args.output)


if __name__ == '__main__':
    main()
