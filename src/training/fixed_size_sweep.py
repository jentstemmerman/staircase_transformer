"""Scale fixed two-hop training data while retaining the tiny-overfit protocol."""

import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys

import yaml

from src.benchmarks import make_dataset
from .tiny_overfit import run
from .trainer import dataset_digest, load_config, write_json


def check_nested(base):
    previous = None
    validation_hash = None
    for size in base['study']['train_sizes']:
        data = {**base['data'], 'train_size': size}
        dataset = make_dataset(data, 'train')
        if previous is not None:
            for index, item in enumerate(previous):
                other = dataset[index]
                if (not item['tokens'].equal(other['tokens']) or
                        item['label'] != other['label'] or item['metadata'] != other['metadata']):
                    raise ValueError('Training datasets must be nested prefixes')
        digest = dataset_digest(make_dataset(data, 'validation'))
        if validation_hash is not None and digest != validation_hash:
            raise ValueError('Validation dataset changed with training size')
        previous, validation_hash = dataset, digest
    return dict(nested_training_prefixes=True, fixed_validation_fingerprint=validation_hash)


def report(output, rows):
    write_json(output / 'results.json', dict(runs=rows))
    lines = ['# Fixed-data two-hop size sweep', '',
             'Width128, seed0, augmentation disabled. Up to10,000 steps per run, '
             'early stopping after three100-step intervals at100% online training accuracy. '
             'Final checkpoint evaluated on every training example. Same unseen validation '
             'set at every size, descriptive only; no test inference. One seed; '
             'this measures fitting and generalization under a fixed step budget.', '',
             '| Training examples | Model | Steps | Exact training accuracy | Training CE | Validation accuracy |',
             '| ---: | --- | ---: | ---: | ---: | ---: |']
    for row in rows:
        lines.append(f"| {row['train_size']} | {row['id']} | {row['steps']} | "
                     f"{row['training']['accuracy']:.2%} | {row['training']['loss']:.4f} | "
                     f"{row['validation']['accuracy']:.2%} |")
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')


def run_sweep(base, output):
    sizes = base['study']['train_sizes']
    if (not sizes or sizes != sorted(set(sizes)) or
            any(type(size) is not int or size < 2 or size % 2 for size in sizes)):
        raise ValueError('Training sizes must be increasing distinct positive even integers')
    if base['data']['training_augmentation']:
        raise ValueError('Fixed-data sweep requires augmentation disabled')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'base_config.yaml').write_text(yaml.safe_dump(base, sort_keys=False))
    status = dict(state='running', active=None, completed=[], total_sizes=len(sizes),
                  total_runs=len(sizes) * len(base['study']['variants']) *
                  len(base['study']['widths']) * len(base['study']['seeds']))
    write_json(output / 'status.json', status)
    rows = []
    try:
        write_json(output / 'nesting_audit.json', check_nested(base))
        for size in sizes:
            status['active'] = f'train_{size}'
            write_json(output / 'status.json', status)
            config = copy.deepcopy(base)
            config['data']['train_size'] = size
            print(f'SIZE {size}', flush=True)
            result = run(config, output / f'train_{size}')
            rows.extend(dict(train_size=size, **row) for row in result)
            report(output, rows)
            status['completed'].append(size)
            write_json(output / 'status.json', status)
        status.update(state='complete', active=None)
        write_json(output / 'status.json', status)
        return rows
    except BaseException as error:
        status.update(state='failed', error=repr(error))
        write_json(output / 'status.json', status)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--detach', action='store_true')
    args = parser.parse_args()
    if args.detach:
        log = Path(str(args.output) + '.launch.log')
        with log.open('x', buffering=1) as stream:
            process = subprocess.Popen([sys.executable, '-u', '-m', 'src.training.fixed_size_sweep',
                                        '--config', args.config, '--output', args.output],
                                       stdin=subprocess.DEVNULL, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        Path(str(args.output) + '.pid').write_text(str(process.pid) + '\n')
        print(json.dumps(dict(pid=process.pid, log=str(log))), flush=True)
        return
    run_sweep(load_config(args.config), args.output)


if __name__ == '__main__':
    main()
