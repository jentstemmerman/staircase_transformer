"""Joint hidden-width and dataset-size sweeps focused on final validation."""

import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys

import yaml

from .fixed_size_sweep import check_nested
from .trainer import load_config, write_json
from .validation_width_sweep import run_sweep


def size_config(base, size):
    config = copy.deepcopy(base)
    config['data']['train_size'] = size
    return config


def report(output, stages):
    write_json(output / 'results.json', dict(primary_metric='final_validation_accuracy', stages=stages))
    lines = ['# Larger embedding width and dataset-size sweep', '',
             'Primary metric: validation accuracy at the final full-budget checkpoint. '
             'Best validation is secondary and selected across evaluation checkpoints. '
             'All cells use identical unseen validation inputs. No test inference. '
             'Fixed update budget means larger datasets receive fewer repeat exposures. '
             'One training seed; exploratory comparisons.', '',
             '| Training examples | Width | Model | Seed | Final validation | Best validation |',
             '| ---: | ---: | --- | ---: | ---: | ---: |']
    for stage in stages:
        for row in stage['runs']:
            lines.append(f"| {stage['train_size']} | {row['width']} | {row['variant']} | {row['seed']} | "
                         f"{row['final_validation_accuracy']:.2%} | {row['validation_accuracy']:.2%} |")
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')


def run(base, output, resume=False, prepare_only=False):
    sizes = base['study']['data_sizes']
    if (not sizes or sizes != sorted(set(sizes)) or
            any(type(size) is not int or size < 2 or size % 2 for size in sizes)):
        raise ValueError('data_sizes must be increasing distinct positive even integers')
    output = Path(output)
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
        (output / 'base_config.yaml').write_text(yaml.safe_dump(base, sort_keys=False))
        nesting = copy.deepcopy(base)
        nesting['study']['train_sizes'] = sizes
        write_json(output / 'nesting_audit.json', check_nested(nesting))
        for size in sizes:
            run_sweep(size_config(base, size), output / f'train_{size}', prepare_only=True)
        validation = [json.loads((output / f'train_{size}' / 'dataset_audit.json').read_text())
                      ['splits']['validation']['fingerprint'] for size in sizes]
        if len(set(validation)) != 1:
            raise ValueError('Validation inputs must match across sizes')
    elif load_config(output / 'base_config.yaml') != base:
        raise ValueError('Resume configuration changed')
    total = len(sizes) * len(base['study']['widths']) * len(base['study']['variants']) * len(base['study']['seeds'])
    status = dict(state='prepared' if prepare_only else 'running', active=None,
                  completed=[], total_runs=total, primary_metric='final_validation_accuracy')
    write_json(output / 'status.json', status)
    if prepare_only:
        return
    stages = []
    try:
        for size in sizes:
            status['active'] = f'train_{size}'
            write_json(output / 'status.json', status)
            print(f'DATA SIZE {size}', flush=True)
            result = run_sweep(size_config(base, size), output / f'train_{size}', resume=True)
            stages.append(dict(train_size=size, runs=result['runs']))
            report(output, stages)
            status['completed'].append(size)
            write_json(output / 'status.json', status)
        status.update(state='complete', active=None)
        write_json(output / 'status.json', status)
        return stages
    except BaseException as error:
        status.update(state='failed', error=repr(error))
        write_json(output / 'status.json', status)
        raise


def gpu_smoke(base, output):
    config = copy.deepcopy(base)
    config['study'].update(widths=[max(base['study']['widths'])], seeds=[0])
    config['data'].update(train_size=32, validation_size=32, test_size=32)
    config['training'].update(steps=3, eval_every=3, checkpoint_every=3, warmup_steps=1)
    result = run_sweep(config, Path(output) / 'gpu_smoke')
    checks = []
    for row in result['runs']:
        hardware = json.loads((Path(output) / 'gpu_smoke' / row['id'] / 'run.json').read_text())
        checks.append(dict(variant=row['variant'], parameters=hardware['parameters'],
                           peak_vram_bytes=hardware['peak_vram_bytes'], steps=row['steps']))
    write_json(Path(output) / 'gpu_smoke_results.json', checks)
    print(json.dumps(checks), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--gpu-smoke', action='store_true')
    parser.add_argument('--detach', action='store_true')
    args = parser.parse_args()
    if args.detach:
        log = Path(str(args.output) + '.launch.log')
        command = [sys.executable, '-u', '-m', 'src.training.width_data_sweep',
                   '--config', args.config, '--output', args.output]
        if args.resume:
            command.append('--resume')
        with log.open('x', buffering=1) as stream:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        Path(str(args.output) + '.pid').write_text(str(process.pid) + '\n')
        print(json.dumps(dict(pid=process.pid, log=str(log))), flush=True)
        return
    base = load_config(args.config)
    if args.gpu_smoke:
        gpu_smoke(base, args.output)
    else:
        run(base, args.output, args.resume, args.prepare_only)


if __name__ == '__main__':
    main()
