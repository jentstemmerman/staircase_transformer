"""Matched augmentation check with an automatic tenfold-data fallback."""

import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys

import yaml

from .fixed_size_sweep import check_nested
from .trainer import evaluate_checkpoint, load_config, write_json
from .validation_width_sweep import run_sweep


def stage_config(base, size):
    config = copy.deepcopy(base)
    config['data']['train_size'] = size
    return config


def successful(result):
    """A variant succeeds only after all its declared seeds pass the threshold."""
    return any(group['complete'] and group['all_seeds_pass'] for group in result['summary'])


def report(output, results):
    write_json(output / 'results.json', dict(stages=results))
    lines = ['# Two-hop augmentation and tenfold-data follow-up', '',
             'Augmentation enabled; width128, seed0, 10,000 steps per run. '
             'Same64-example validation set as the fixed-data control. '
             'A stage succeeds if any variant reaches95% best validation accuracy '
             'across all declared seeds. Run tenfold data only if the first stage fails. '
             'No test inference. Single seed and small validation set; exploratory. '
             'At fixed steps, tenfold data reduces exposures per base example.', '',
             '| Base training examples | Model | Best validation | Final validation | Final online augmented training | Fixed training-set accuracy |',
             '| ---: | --- | ---: | ---: | ---: | ---: |']
    for stage in results:
        for row in stage['runs']:
            lines.append(f"| {stage['train_size']} | {row['variant']} | "
                         f"{row['validation_accuracy']:.2%} | {row['final_validation_accuracy']:.2%} | "
                         f"{row['final_training_accuracy']:.2%} | {row['fixed_training_accuracy']:.2%} |")
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')


def run(base, output, resume=False, prepare_only=False):
    sizes = base['study']['augmentation_train_sizes']
    if (len(sizes) != 2 or sizes[1] != 10 * sizes[0] or sizes[0] < 2 or
            sizes[0] % 2 or not base['data']['training_augmentation']):
        raise ValueError('Require augmented data and an initial size followed by tenfold size')
    output = Path(output)
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
        (output / 'base_config.yaml').write_text(yaml.safe_dump(base, sort_keys=False))
        nesting = copy.deepcopy(base)
        nesting['study']['train_sizes'] = sizes
        write_json(output / 'nesting_audit.json', check_nested(nesting))
        for size in sizes:
            run_sweep(stage_config(base, size), output / f'train_{size}', prepare_only=True)
    elif load_config(output / 'base_config.yaml') != base:
        raise ValueError('Resume configuration changed')
    status = dict(state='prepared' if prepare_only else 'running', active=None,
                  completed=[], conditional_stage='pending')
    write_json(output / 'status.json', status)
    if prepare_only:
        return
    results = []
    try:
        for index, size in enumerate(sizes):
            status['active'] = f'train_{size}'
            if index:
                status['conditional_stage'] = 'running'
            write_json(output / 'status.json', status)
            print(f'STAGE train_{size}', flush=True)
            child = output / f'train_{size}'
            result = run_sweep(stage_config(base, size), child, resume=True)
            # Training-set replay is descriptive. Augmented online training metrics
            # in read_trial describe the changing examples actually used for learning.
            for row in result['runs']:
                training = evaluate_checkpoint(child / row['id'] / 'last.pt', 'train')
                if training['dataset_fingerprint'] != row['fingerprints']['train']:
                    raise ValueError('Fixed training-set replay fingerprint mismatch')
                row['fixed_training_accuracy'] = training['metrics']['accuracy']
                row['fixed_training_loss'] = training['metrics']['loss']
            passed = successful(result)
            results.append(dict(train_size=size, successful=passed, runs=result['runs']))
            report(output, results)
            status['completed'].append(size)
            write_json(output / 'status.json', status)
            if index == 0:
                status['first_stage_successful'] = passed
                status['conditional_stage'] = 'skipped_success' if passed else 'queued'
                write_json(output / 'status.json', status)
                print(f'FIRST STAGE SUCCESS={passed}; tenfold stage '
                      f"{'skipped' if passed else 'authorized and queued'}", flush=True)
                if passed:
                    break
            else:
                status['conditional_stage'] = 'complete'
        status.update(state='complete', active=None)
        write_json(output / 'status.json', status)
        return results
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
        command = [sys.executable, '-u', '-m', 'src.training.augmentation_followup',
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
