"""Matched regular-transformer/staircase associative recall, without SIGReg."""

import argparse
from collections import Counter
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

from src.benchmarks import make_dataset
from src.models import ModelConfig, TransformerClassifier
from .learning_rate_sweep import read_trial, sha256
from .trainer import dataset_digest, evaluate_checkpoint, load_config, seed_everything, train, write_json


def plan_trials(base):
    if base['data']['task'] != 'recall' or base['training'].get('regularizer'):
        raise ValueError('Recall comparison requires recall data without regularization')
    if base['model']['readout_init'] != 'last_slot':
        raise ValueError('Use last_slot initialization to match initial head parameters')
    seeds = base['study']['seeds']
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Distinct seeds are required')
    plan = []
    for seed in seeds:
        for variant in ('standard', 'staircase'):
            config = copy.deepcopy(base)
            config['model'].update(architecture='causal' if variant == 'standard' else 'shifted',
                                   readout='last' if variant == 'standard' else 'concat')
            config['training']['seed'] = seed
            plan.append(dict(id=f'{variant}_seed{seed}', variant=variant, seed=seed, config=config))
    return plan


def audit_data(config):
    """Decode raw tokens and check the lookup label independently of serialization."""
    splits, identities = {}, {}
    n_keys, n_values = config['n_keys'], config['n_values']
    for split in ('train', 'validation'):
        dataset = make_dataset(config, split)
        labels, positions, ids = Counter(), Counter(), set()
        for example in dataset:
            tokens = [int(x) for x in example['tokens'] if x != 0]
            if len(tokens) != 2 * config['n_pairs'] + 2 or tokens[-2] != 1:
                raise ValueError('Unexpected recall serialization')
            pairs = [(tokens[i] - 2, tokens[i + 1] - 2 - n_keys)
                     for i in range(0, len(tokens) - 2, 2)]
            query = tokens[-1] - 2
            if (len({key for key, _ in pairs}) != len(pairs) or
                    any(not 0 <= key < n_keys or not 0 <= value < n_values for key, value in pairs)):
                raise ValueError('Invalid key/value pair')
            mapping = dict(pairs)
            if query not in mapping or mapping[query] != example['label']:
                raise ValueError('Raw-token lookup label mismatch')
            position = next(i for i, (key, _) in enumerate(pairs) if key == query)
            if example['metadata']['queried_position'] != position:
                raise ValueError('Query-position metadata mismatch')
            labels[example['label']] += 1
            positions[position] += 1
            ids.add(json.dumps(sorted(pairs)))
        if len(labels) != n_values or len(set(labels.values())) != 1:
            raise ValueError('Answer classes are not balanced')
        identities[split] = ids
        splits[split] = dict(count=len(dataset), fingerprint=dataset_digest(dataset),
                             label_counts=dict(labels), query_position_counts=dict(positions),
                             raw_token_labels_verified=True)
    if not identities['train'].isdisjoint(identities['validation']):
        raise ValueError('Underlying mappings overlap across train and validation')
    return dict(splits=splits, mappings_disjoint=True, chance_accuracy=1 / n_values)


def audit_initialization(base, plan):
    dataset = make_dataset({**base['data'], 'validation_size': base['data']['n_values']}, 'validation')
    pairs = {}
    for entry in plan:
        seed_everything(entry['seed'])
        model = TransformerClassifier.from_config(ModelConfig(**entry['config']['model']),
                                                  dataset.vocab_size, dataset.num_classes)
        digest = hashlib.sha256()
        for name, value in model.transformer.state_dict().items():
            digest.update(name.encode())
            digest.update(value.contiguous().numpy().tobytes())
        width = model.config.d_model
        head = hashlib.sha256(model.classifier.weight[:, -width:].detach().contiguous().numpy().tobytes()
                              + model.classifier.bias.detach().numpy().tobytes()).hexdigest()
        pairs.setdefault(str(entry['seed']), {})[entry['variant']] = dict(
            backbone_sha256=digest.hexdigest(), last_slot_head_sha256=head)
    for pair in pairs.values():
        if pair['standard'] != pair['staircase']:
            raise ValueError('Initial backbone or last-slot classifier weights differ')
    return pairs


def report(output, rows):
    summary = []
    for variant in ('standard', 'staircase'):
        group = [row for row in rows if row['variant'] == variant]
        if group:
            scores = [row['final_validation_accuracy'] for row in group]
            summary.append(dict(variant=variant, completed_seeds=len(group),
                final_validation_mean=mean(scores),
                final_validation_std=stdev(scores) if len(scores) > 1 else None))
    write_json(output / 'results.json', dict(primary_metric='final_validation_accuracy',
                                            summary=summary, runs=rows))
    lines = ['# Associative recall comparison', '',
             'Regular causal last-slot transformer versus shifted concat-readout staircase. '
             'No SIGReg. Same data and update budget, shared initial backbone and last-slot '
             'head weights per seed. Extra concat classifier weights start at zero and train. '
             'Final full-budget validation accuracy is primary; best validation is secondary. '
             'Chance = 6.25% for 16 balanced answer classes. No test inference. '
             'Not a parameter-matched comparison; architecture and readout differ.', '',
             '| Model | Seed | Final validation | Best validation | Final training | Predicted classes | Largest answer share |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in rows:
        counts = row['final_prediction_counts']
        lines.append(f"| {row['variant']} | {row['seed']} | {row['final_validation_accuracy']:.2%} | "
                     f"{row['validation_accuracy']:.2%} | {row['final_training_accuracy']:.2%} | "
                     f"{len(counts)} | {max(counts.values()) / sum(counts.values()):.2%} |")
    lines.extend(['', '| Model | Mean final validation | SD |', '| --- | ---: | ---: |'])
    for group in summary:
        sd = f"{group['final_validation_std']:.2%}" if group['final_validation_std'] is not None else '—'
        lines.append(f"| {group['variant']} | {group['final_validation_mean']:.2%} | {sd} |")
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')


def run(base, output, resume=False):
    output, repo = Path(output), Path(__file__).resolve().parents[2]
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
        write_json(output / 'dataset_audit.json', audit_data(base['data']))
        write_json(output / 'initialization_audit.json', audit_initialization(base, plan))
    elif load_config(output / 'base_config.yaml') != base:
        raise ValueError('Resume configuration differs')
    manifest = json.loads((output / 'source_manifest.json').read_text())
    audited = json.loads((output / 'dataset_audit.json').read_text())['splits']
    fingerprints = {key: value['fingerprint'] for key, value in audited.items()}
    status = dict(state='running', active=None, completed=[], total_runs=len(plan))
    rows = []
    try:
        for entry in plan:
            if any(sha256(repo / relative) != digest for relative, digest in manifest.items()):
                raise ValueError('Source changed during comparison')
            status['active'] = entry['id']
            write_json(output / 'status.json', status)
            print(f"RUN {entry['id']}", flush=True)
            directory = output / entry['id']
            last = directory / 'last.pt'
            if last.exists():
                saved = torch.load(last, map_location='cpu', weights_only=False)
                step = saved['state']['step']
                del saved
                if step < entry['config']['training']['steps']:
                    train(entry['config'], directory, resume=last)
            else:
                train(entry['config'], directory)
            metrics = read_trial(directory, entry['config'])
            if metrics['fingerprints'] != fingerprints:
                raise ValueError('Run data does not match audit')
            evaluations = {}
            for name in ('last', 'best'):
                result = evaluate_checkpoint(directory / f'{name}.pt', split='validation',
                    output=directory / f'validation_{name}.json')
                evaluations[name] = result['metrics']
            if evaluations['last']['accuracy'] != metrics['final_validation_accuracy']:
                raise ValueError('Final validation replay differs from training evaluation')
            rows.append({**{key: entry[key] for key in ('id', 'variant', 'seed')}, **metrics,
                         'final_prediction_counts': evaluations['last']['prediction_counts'],
                         'best_prediction_counts': evaluations['best']['prediction_counts']})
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
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--detach', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.detach:
        command = [sys.executable, '-u', '-m', 'src.training.recall_comparison',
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
