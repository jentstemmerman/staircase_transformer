"""Append regularized staircase runs to an existing paired recall comparison."""

import argparse
import copy
import json
from pathlib import Path
import shutil
from statistics import mean, stdev
import time

from .learning_rate_sweep import read_trial, sha256
from .recall_comparison import audit_data, audit_initialization, plan_trials
from .trainer import evaluate_checkpoint, load_config, train, write_json


REGULARIZER = dict(type='per_example_sigreg', weight=0.03, num_projections=1024, knots=17)


def extension_plan(base, regularizer=None):
    plan = []
    for entry in plan_trials(base):
        if entry['variant'] != 'staircase':
            continue
        entry = copy.deepcopy(entry)
        entry['variant'] = 'staircase_sigreg'
        entry['id'] = f"staircase_sigreg_seed{entry['seed']}"
        entry['config']['training']['regularizer'] = copy.deepcopy(regularizer or REGULARIZER)
        plan.append(entry)
    return plan


def report(output, reference, additional):
    original_path = reference / 'results.json'
    original = json.loads(original_path.read_text())['runs'] if original_path.exists() else []
    rows = original + additional
    summary = []
    for variant in ('standard', 'staircase', 'staircase_sigreg'):
        group = [r for r in rows if r['variant'] == variant]
        if group:
            scores = [r['final_validation_accuracy'] for r in group]
            summary.append(dict(variant=variant, completed_seeds=len(group),
                                final_validation_mean=mean(scores),
                                final_validation_std=stdev(scores) if len(scores) > 1 else None))
    write_json(output / 'results.json', dict(primary_metric='final_validation_accuracy',
        original_artifacts=str(reference), summary=summary, runs=rows))
    lines = ['# Three-variant associative recall comparison', '',
             'Regular causal transformer; staircase without regularization; staircase with '
             'per-example SIGReg (weight 0.03, 1,024 projections, 17 knots). Three matched seeds. '
             'All variants share data, backbone width/depth, update budget, and initial backbone '
             'and common last-slot classifier parameters. SIGReg acts on raw added-slot vectors '
             'before LayerNorm. Final full-budget validation accuracy is primary. '
             'Chance accuracy 6.25%. No test inference. Original unregularized artifacts '
             'are preserved in the reference experiment directory.', '',
             '| Variant | Seed | Final validation | Best validation | Final training | Predicted classes | Largest answer share |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in rows:
        counts = row['final_prediction_counts']
        lines.append(f"| {row['variant']} | {row['seed']} | {row['final_validation_accuracy']:.2%} | "
                     f"{row['validation_accuracy']:.2%} | {row['final_training_accuracy']:.2%} | "
                     f"{len(counts)} | {max(counts.values()) / sum(counts.values()):.2%} |")
    lines.extend(['', '| Variant | Mean final validation | SD |', '| --- | ---: | ---: |'])
    for group in summary:
        sd = f"{group['final_validation_std']:.2%}" if group['final_validation_std'] is not None else '—'
        lines.append(f"| {group['variant']} | {group['final_validation_mean']:.2%} | {sd} |")
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')


def run(reference, output, smoke=False):
    reference, output = Path(reference).resolve(), Path(output).resolve()
    base = load_config(reference / 'base_config.yaml')
    if smoke:
        base['study']['seeds'] = [0]
        base['data'].update(train_size=32, validation_size=32, test_size=32)
        base['training'].update(steps=3, eval_every=3, checkpoint_every=3, warmup_steps=1)
    plan = extension_plan(base)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'plan.json', plan)
    write_json(output / 'protocol.json', dict(reference=str(reference), regularizer=REGULARIZER,
        smoke=smoke, additional_runs=len(plan), shared_model_configs=True,
        device=base['training']['device'], primary_metric='final_validation_accuracy'))
    repo = Path(__file__).resolve().parents[2]
    manifest = {}
    for path in sorted((repo / 'src').rglob('*.py')):
        relative = path.relative_to(repo)
        target = output / 'source_snapshot' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        manifest[str(relative)] = sha256(path)
    write_json(output / 'source_manifest.json', manifest)
    audit = audit_data(base['data'])
    write_json(output / 'dataset_audit.json', audit)
    write_json(output / 'initialization_audit.json', audit_initialization(base, plan_trials(base)))
    # The regularizer has no trainable parameters and its constructor draws no
    # random numbers. Identical model configs/seeds therefore retain the audited
    # initial backbone/common-head weights and training sampler stream.
    originals = {entry['seed']: entry for entry in plan_trials(base) if entry['variant'] == 'staircase'}
    for entry in plan:
        source = originals[entry['seed']]['config']
        assert entry['config']['model'] == source['model']
        assert entry['config']['data'] == source['data']
        expected = copy.deepcopy(source['training'])
        expected['regularizer'] = REGULARIZER
        assert entry['config']['training'] == expected
    fingerprints = {key: value['fingerprint'] for key, value in audit['splits'].items()}
    if not smoke:
        original_audit = json.loads((reference / 'dataset_audit.json').read_text())
        if json.loads(json.dumps(audit)) != original_audit:
            raise ValueError('Extension data does not match the original audit')
    status = dict(state='waiting_for_reference' if not smoke else 'running', active=None,
                  completed=[], additional_runs=len(plan), total_comparison_runs=3 * len(base['study']['seeds']))
    rows = []
    try:
        while not smoke:
            original_status = json.loads((reference / 'status.json').read_text())
            status['reference_status'] = original_status
            write_json(output / 'status.json', status)
            report(output, reference, rows)
            if original_status['state'] == 'complete':
                break
            if original_status['state'] in ('failed', 'interrupted'):
                raise RuntimeError('Reference comparison stopped; extension not started')
            print(f"WAIT reference: {len(original_status.get('completed', []))}/6 complete", flush=True)
            time.sleep(30)
        status['state'] = 'running'
        for entry in plan:
            if any(sha256(repo / path) != digest for path, digest in manifest.items()):
                raise ValueError('Source changed after extension preparation')
            status['active'] = entry['id']
            write_json(output / 'status.json', status)
            print(f"RUN {entry['id']}", flush=True)
            directory = output / entry['id']
            train(entry['config'], directory)
            metrics = read_trial(directory, entry['config'])
            if metrics['fingerprints'] != fingerprints:
                raise ValueError('Run data does not match audit')
            predictions = {}
            for name in ('last', 'best'):
                result = evaluate_checkpoint(directory / f'{name}.pt', split='validation',
                    output=directory / f'validation_{name}.json')
                if name == 'last' and result['metrics']['accuracy'] != metrics['final_validation_accuracy']:
                    raise ValueError('Final replay accuracy differs from training history')
                predictions[name] = result['metrics']['prediction_counts']
            rows.append({**{key: entry[key] for key in ('id', 'variant', 'seed')}, **metrics,
                         'final_prediction_counts': predictions['last'],
                         'best_prediction_counts': predictions['best']})
            status['completed'].append(entry['id'])
            report(output, reference, rows)
            print(f"FINISHED {entry['id']}: {metrics['final_validation_accuracy']:.2%}", flush=True)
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
    parser.add_argument('--reference', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    run(args.reference, args.output, args.smoke)


if __name__ == '__main__':
    main()
