"""Compare standard and staircase Transformers across hidden-vector widths."""

import argparse
import copy
import json
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys

import torch
import yaml

from src.analysis.graph_data_audit import audit_graph_data
from src.models import ModelConfig
from src.models.common.factory import build_transformer
from .trainer import evaluate_checkpoint, load_config, train, write_json
from .sigreg import make_regularizer


VARIANTS = {
    'standard': ('causal', 'last'),
    'standard_sigreg': ('causal', 'last'),
    'staircase': ('shifted', 'concat'),
}
REGULARIZED_VARIANTS = {'standard_sigreg', 'staircase'}


def width_plan(base):
    """Build fresh matched runs while scaling feed-forward width with model width."""
    study = base.get('study', {})
    widths = study.get('widths', [])
    seeds = study.get('seeds', [])
    variants = study.get('variants', list(VARIANTS))
    ratio = study.get('d_ff_ratio', 2)
    staircase_regularizer = study.get('staircase_regularizer')
    standard_regularizer = study.get('standard_regularizer', staircase_regularizer)
    for variant in REGULARIZED_VARIANTS.intersection(variants):
        setting = standard_regularizer if variant == 'standard_sigreg' else staircase_regularizer
        _, regularizer = make_regularizer(setting)
        if regularizer is None:
            raise ValueError('Staircase width sweep requires a positive SIGReg weight')
        if variant == 'standard_sigreg' and regularizer.min_slots > 1:
            raise ValueError('Standard transformer SIGReg must support a single readout slot')
    if (not widths or not seeds or not variants or ratio < 1
            or len(set(widths)) != len(widths) or len(set(seeds)) != len(seeds)
            or any(not isinstance(width, int) or width < 1 for width in widths)
            or any(variant not in VARIANTS for variant in variants)):
        raise ValueError('Invalid width-sweep study settings')
    default_heads = base['model']['n_heads']
    heads_by_width = study.get('heads_by_width', {})
    position = base['model'].get('position', 'none')
    plan = []
    for width in widths:
        heads = heads_by_width.get(width, default_heads)
        if (type(heads) is not int or heads < 1 or width % heads
                or (position == 'rope' and (width // heads) % 2)):
            raise ValueError(f'Width {width} is incompatible with {heads} heads and {position}')
        for seed in seeds:
            for variant in variants:
                architecture, readout = VARIANTS[variant]
                config = copy.deepcopy(base)
                config['model'].update(d_model=width, d_ff=width * ratio,
                                       n_heads=heads, architecture=architecture, readout=readout)
                config['training']['seed'] = seed
                config['training'].pop('regularizer', None)
                if variant in REGULARIZED_VARIANTS:
                    config['training']['regularizer'] = copy.deepcopy(
                        standard_regularizer if variant == 'standard_sigreg' else staircase_regularizer)
                model_config = ModelConfig(**config['model'])
                build_transformer(model_config, vocab_size=8)
                plan.append({'id': f'width_{width}/{variant}_seed{seed}', 'width': width,
                             'seed': seed, 'variant': variant, 'config': config})
    return plan


def summarize(rows, threshold):
    groups = []
    for width in sorted({row['width'] for row in rows}):
        for variant in VARIANTS:
            selected = [row for row in rows if row['width'] == width and row['variant'] == variant]
            if not selected:
                continue
            validation = [row['validation_accuracy'] for row in selected]
            test = [row['test_accuracy'] for row in selected]
            groups.append({'width': width, 'variant': variant, 'seeds': [row['seed'] for row in selected],
                           'validation_accuracy_mean': mean(validation),
                           'validation_accuracy_std': stdev(validation) if len(validation) > 1 else None,
                           'test_accuracy_mean': mean(test),
                           'test_accuracy_std': stdev(test) if len(test) > 1 else None,
                           'all_seeds_reach_validation_threshold': all(x >= threshold for x in validation),
                           'parameters': selected[0]['parameters'],
                           'classifier_input_features': selected[0]['classifier_input_features'],
                           'train_flops_estimate': selected[0]['train_flops_estimate']})
    minimum = {}
    for variant in VARIANTS:
        passing = [group['width'] for group in groups if group['variant'] == variant
                   and group['all_seeds_reach_validation_threshold']]
        minimum[variant] = min(passing) if passing else None
    return groups, minimum


def write_report(output, rows, threshold):
    groups, minimum = summarize(rows, threshold)
    result = {'success_rule': f'all seeds validation accuracy >= {threshold:.3f}',
              'minimum_successful_width': minimum, 'runs': rows, 'summary': groups}
    write_json(output / 'results.json', result)
    lines = ['# Graph hidden-width sweep', '',
             f'Predeclared success rule: all seeds reach at least {threshold:.1%} validation accuracy.', '',
             '| Width | Model | Classifier features | Parameters | Validation | Test | Pass |',
             '|---:|---|---:|---:|---:|---:|:---:|']
    for group in groups:
        val_sd = group['validation_accuracy_std'] or 0
        test_sd = group['test_accuracy_std'] or 0
        lines.append(f"| {group['width']} | {group['variant']} | {group['classifier_input_features']} | "
                     f"{group['parameters']:,} | {group['validation_accuracy_mean']:.2%} ± {val_sd:.2%} | "
                     f"{group['test_accuracy_mean']:.2%} ± {test_sd:.2%} | "
                     f"{'yes' if group['all_seeds_reach_validation_threshold'] else 'no'} |")
    lines.extend(['', 'Minimum successful width: ' + ', '.join(
        f"{variant}={width if width is not None else 'not reached'}" for variant, width in minimum.items()), '',
        'Widths refer to each hidden vector. The staircase concat head receives one vector per inserted slot; '
        'its classifier input size is reported in the table. Test scores are evaluated once from the '
        'validation-selected checkpoint and do not determine the success threshold.', ''])
    lines.extend(['Staircase runs use joint SIGReg over every added vector before LayerNorm; '
                  'the weight and projection settings are saved in base_config.yaml.', ''])
    lines.extend(['Head counts, including any per-width overrides for RoPE compatibility, '
                  'are saved in base_config.yaml and each run configuration.', ''])
    (output / 'REPORT.md').write_text('\n'.join(lines))
    return result


def run_width_sweep(base, output):
    plan = width_plan(base)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    threshold = float(base['study'].get('validation_threshold', .95))
    if not 0 < threshold <= 1:
        raise ValueError('validation_threshold must be in (0, 1]')
    write_json(output / 'plan.json', {'base': base, 'runs': [
        {key: value for key, value in entry.items() if key != 'config'} for entry in plan]})
    (output / 'base_config.yaml').write_text(yaml.safe_dump(base, sort_keys=False))
    audit = audit_graph_data(base)
    write_json(output / 'dataset_audit.json', audit)
    status = {'state': 'running', 'completed': [], 'active': None, 'total_runs': len(plan)}
    write_json(output / 'status.json', status)
    rows = []
    try:
        for entry in plan:
            status['active'] = entry['id']
            write_json(output / 'status.json', status)
            directory = output / entry['id']
            print(f"RUN {len(rows)+1}/{len(plan)} {entry['id']}", flush=True)
            train(entry['config'], directory)
            selected = directory / 'best.pt'
            validation = evaluate_checkpoint(selected, 'validation')
            test = evaluate_checkpoint(selected, 'test')
            slots = ((entry['config']['model']['n_layers'] - 1
                      - entry['config']['model'].get('shift_start_layer', 0))
                     * entry['config']['model'].get('shift_size', 1)
                     if entry['variant'] == 'staircase' else 1)
            row = {key: entry[key] for key in ('id', 'width', 'seed', 'variant')}
            row.update(selected_step=validation['checkpoint_step'],
                       validation_accuracy=validation['metrics']['accuracy'],
                       test_accuracy=test['metrics']['accuracy'], parameters=validation['parameters'],
                       train_flops_estimate=validation['train_flops_estimate'],
                       classifier_input_features=slots * entry['width'])
            rows.append(row)
            status['completed'].append(entry['id'])
            write_report(output, rows, threshold)
            write_json(output / 'status.json', status)
        status.update(state='complete', active=None)
        write_json(output / 'status.json', status)
        return write_report(output, rows, threshold)
    except BaseException as error:
        status.update(state='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                      error=repr(error))
        write_json(output / 'status.json', status)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/one_hop_width_sweep.yaml')
    parser.add_argument('--output', required=True)
    parser.add_argument('--detach', action='store_true', help='Launch an independent persistent worker')
    args = parser.parse_args()
    if args.detach:
        log = Path(args.output).with_suffix('.launch.log')
        log.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, '-u', '-m', 'src.training.width_sweep',
                   '--config', args.config, '--output', args.output]
        with log.open('x', buffering=1) as stream:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        Path(args.output).with_suffix('.pid').write_text(str(process.pid) + '\n')
        print(json.dumps({'pid': process.pid, 'log': str(log), 'output': args.output}), flush=True)
        return
    base = load_config(args.config)
    if base['training']['device'] == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    run_width_sweep(base, args.output)


if __name__ == '__main__':
    main()
