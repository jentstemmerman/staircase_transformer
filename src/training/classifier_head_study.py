"""Paired fresh linear/MLP concat-readout comparison, validation only."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
from statistics import mean, stdev
import subprocess
import sys

import torch
import yaml

from src.analysis.graph_data_audit import audit_graph_data
from src.benchmarks import make_dataset
from src.models import ModelConfig, TransformerClassifier
from .learning_rate_sweep import read_trial, sha256
from .metrics import parameter_count
from .trainer import load_config, seed_everything, train, write_json


def plan_trials(base):
    if base['model']['readout'] != 'concat' or base['model']['readout_init'] != 'random':
        raise ValueError('Comparison requires concat readout and random initialization for both heads')
    seeds = base['study']['seeds']
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Study requires distinct training seeds')
    plan = []
    for seed in seeds:
        for head in ('linear', 'mlp'):
            config = copy.deepcopy(base)
            config['model']['classifier_head'] = head
            config['training']['seed'] = seed
            plan.append(dict(id=f'{head}_seed{seed}', head=head, seed=seed, config=config))
    return plan


def audit_initialization(base, plan):
    dataset = make_dataset(base['data'], 'validation')
    pairs = {}
    for entry in plan:
        seed_everything(entry['seed'])
        model = TransformerClassifier.from_config(ModelConfig(**entry['config']['model']),
            dataset.vocab_size, dataset.num_classes, getattr(dataset, 'token_factors', None))
        digest = hashlib.sha256()
        for name, value in model.transformer.state_dict().items():
            digest.update(name.encode())
            digest.update(value.contiguous().numpy().tobytes())
        pairs.setdefault(str(entry['seed']), {})[entry['head']] = dict(
            backbone_sha256=digest.hexdigest(), parameters=parameter_count(model),
            head_parameters=parameter_count(model.classifier))
    for pair in pairs.values():
        if pair['linear']['backbone_sha256'] != pair['mlp']['backbone_sha256']:
            raise ValueError('Initial backbone differs across heads')
    return pairs


def report(output, rows):
    summary = []
    for head in ('linear', 'mlp'):
        group = [r for r in rows if r['head'] == head]
        if group:
            scores = [r['final_validation_accuracy'] for r in group]
            summary.append(dict(head=head, runs=len(group), final_validation_mean=mean(scores),
                                final_validation_std=stdev(scores) if len(scores) > 1 else None))
    paired = []
    for seed in sorted({r['seed'] for r in rows}):
        group = {r['head']: r for r in rows if r['seed'] == seed}
        if len(group) == 2:
            paired.append(dict(seed=seed, mlp_minus_linear=
                group['mlp']['final_validation_accuracy'] - group['linear']['final_validation_accuracy']))
    result = dict(primary_metric='final_validation_accuracy', summary=summary,
                  paired_differences=paired, runs=rows)
    write_json(output / 'results.json', result)
    lines = ['# Linear versus MLP added-slot readout', '',
             'Primary metric: final validation accuracy at the full fixed update budget. '
             'Best validation is secondary. Identical initial transformer weights per seed, '
             'train/validation inputs, training sampling and augmentation streams, optimizer, '
             'and regularization. Both heads use fresh random initialization. '
             'MLP: flattened normalized slots -> Linear(d_model) -> GELU -> Linear(classes). '
             'MLP adds parameters and compute; this is an architecture comparison, '
             'not a parameter-matched comparison. No test inference. '
             'Three seeds and one learning rate are exploratory.', '',
             '| Head | Seed | Final validation | Best validation | Final training |',
             '| --- | ---: | ---: | ---: | ---: |']
    for row in rows:
        lines.append(f"| {row['head']} | {row['seed']} | {row['final_validation_accuracy']:.2%} | "
                     f"{row['validation_accuracy']:.2%} | {row['final_training_accuracy']:.2%} |")
    lines.extend(['', '| Head | Mean final validation | SD |', '| --- | ---: | ---: |'])
    for group in summary:
        sd = f"{group['final_validation_std']:.2%}" if group['final_validation_std'] is not None else '—'
        lines.append(f"| {group['head']} | {group['final_validation_mean']:.2%} | {sd} |")
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    return result


def run(base, output, resume=False):
    output = Path(output)
    repo = Path(__file__).resolve().parents[2]
    plan = plan_trials(base)
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
        (output / 'base_config.yaml').write_text(yaml.safe_dump(base, sort_keys=False))
        write_json(output / 'plan.json', plan)
        write_json(output / 'status.json', dict(state='preparing', total_runs=len(plan)))
        manifest = {}
        for path in sorted((repo / 'src').rglob('*.py')):
            relative = path.relative_to(repo)
            target = output / 'source_snapshot' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            manifest[str(relative)] = sha256(path)
        write_json(output / 'source_manifest.json', manifest)
        write_json(output / 'initialization_audit.json', audit_initialization(base, plan))
        write_json(output / 'dataset_audit.json', audit_graph_data(base))
    elif load_config(output / 'base_config.yaml') != base:
        raise ValueError('Resume configuration changed')
    manifest = json.loads((output / 'source_manifest.json').read_text())
    audit = json.loads((output / 'dataset_audit.json').read_text())['splits']
    fingerprints = {key: audit[key]['fingerprint'] for key in ('train', 'validation')}
    status = dict(state='running', active=None, completed=[], total_runs=len(plan))
    rows = []
    try:
        for entry in plan:
            for relative, digest in manifest.items():
                if sha256(repo / relative) != digest:
                    raise ValueError(f'Source changed during study: {relative}')
            status['active'] = entry['id']
            write_json(output / 'status.json', status)
            print(f"RUN {entry['id']}", flush=True)
            directory = output / entry['id']
            last = directory / 'last.pt'
            if last.exists():
                checkpoint = torch.load(last, map_location='cpu', weights_only=False)
                step = checkpoint['state']['step']
                del checkpoint
                if step < entry['config']['training']['steps']:
                    train(entry['config'], directory, resume=last)
            else:
                train(entry['config'], directory)
            metrics = read_trial(directory, entry['config'])
            if metrics['fingerprints'] != fingerprints:
                raise ValueError('Run data differs from audited data')
            rows.append({**{key: entry[key] for key in ('id', 'head', 'seed')}, **metrics})
            report(output, rows)
            status['completed'].append(entry['id'])
            print(f"FINISHED {entry['id']}: final validation {metrics['final_validation_accuracy']:.2%}", flush=True)
        status.update(state='complete', active=None)
    except BaseException as error:
        status.update(state='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                      error=repr(error))
        raise
    finally:
        write_json(output / 'status.json', status)
    return report(output, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--detach', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.detach:
        command = [sys.executable, '-u', '-m', 'src.training.classifier_head_study',
                   '--config', args.config, '--output', args.output]
        for flag in ('resume', 'smoke'):
            if getattr(args, flag):
                command.append('--' + flag)
        log = Path(str(args.output) + '.launch.log')
        with log.open('a' if args.resume else 'x') as stream:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        Path(str(args.output) + '.pid').write_text(str(process.pid) + '\n')
        print(json.dumps(dict(pid=process.pid, log=str(log))), flush=True)
        return
    base = load_config(args.config)
    if args.smoke:
        base['study']['seeds'] = [0]
        base['data'].update(train_size=32, validation_size=32, test_size=32)
        base['training'].update(steps=3, eval_every=3, checkpoint_every=3, warmup_steps=1)
    run(base, args.output, args.resume)


if __name__ == '__main__':
    main()
