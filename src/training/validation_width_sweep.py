"""Validation-only hidden-width sweeps with source snapshots and checkpoint resume."""

import argparse
import json
from pathlib import Path
import shutil
from statistics import mean, stdev
import subprocess
import sys

import torch
import yaml

from src.analysis.graph_data_audit import audit_graph_data
from .learning_rate_sweep import read_trial, sha256
from .trainer import load_config, train, write_json
from .width_sweep import width_plan


def report(output, rows, base):
    groups = []
    threshold = base['study'].get('validation_threshold', .95)
    for width in base['study']['widths']:
        for variant in base['study']['variants']:
            selected = [r for r in rows if r['width'] == width and r['variant'] == variant]
            if not selected:
                continue
            scores = [r['validation_accuracy'] for r in selected]
            complete = (len(selected) == len(base['study']['seeds']) and
                        {r['seed'] for r in selected} == set(base['study']['seeds']))
            groups.append(dict(width=width, variant=variant, complete=complete,
                               seeds=[r['seed'] for r in selected],
                               validation_mean=mean(scores),
                               validation_std=stdev(scores) if len(scores) > 1 else None,
                               all_seeds_pass=complete and min(scores) >= threshold))
    result = dict(policy='Validation only; earliest maximum validation accuracy per run. '
                        'No test inference. Width passes only after all declared seeds '
                        'reach the validation threshold.',
                  validation_threshold=threshold, summary=groups, runs=rows)
    write_json(output / 'results.json', result)
    lines = ['# Exact-distance hidden-width sweep', '', result['policy'], '',
             f"Positive shortest distance: {base['data']['hops']}. "
             f"Staircase regularizer: {base['study']['staircase_regularizer']}. "
             f"Normal-transformer SIGReg: {base['study'].get('standard_regularizer', base['study']['staircase_regularizer'])}. "
             'The plain normal transformer has no regularizer. '
             'Normal transformers use causal attention and a last-slot readout; '
             'staircase uses shifted attention and a six-slot concat readout. '
             'Widths are d_model; d_ff scales with width. Layer count, '
             'head count, learning rate and regularizer weight stay fixed. '
             'This is an exploratory capacity sweep, not a compute-matched comparison.', '',
             '| Width | Variant | Seeds completed | Best validation mean ± SD | All seeds pass |',
             '| ---: | --- | ---: | ---: | :---: |']
    for group in groups:
        sd = f"{group['validation_std']:.2%}" if group['validation_std'] is not None else '—'
        lines.append(f"| {group['width']} | {group['variant']} | {len(group['seeds'])} | "
                     f"{group['validation_mean']:.2%} ± {sd} | "
                     f"{'yes' if group['all_seeds_pass'] else 'no'} |")
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    return result


def run_sweep(base, output, resume=False, prepare_only=False):
    plan = width_plan(base)
    output = Path(output)
    repo = Path(__file__).resolve().parents[2]
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
        (output / 'base_config.yaml').write_text(yaml.safe_dump(base, sort_keys=False))
        write_json(output / 'plan.json', plan)
        manifest = {}
        for path in sorted((repo / 'src').rglob('*.py')):
            relative = path.relative_to(repo)
            target = output / 'source_snapshot' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            manifest[str(relative)] = sha256(path)
        write_json(output / 'source_manifest.json', manifest)
        write_json(output / 'dataset_audit.json', audit_graph_data(base))
    else:
        if load_config(output / 'base_config.yaml') != base:
            raise ValueError('Resume configuration changed')
        manifest = json.loads((output / 'source_manifest.json').read_text())
    status = dict(state='prepared' if prepare_only else 'running', active=None,
                  completed=[], total_runs=len(plan))
    rows = []
    write_json(output / 'status.json', status)
    try:
        for entry in plan:
            for relative, digest in manifest.items():
                if sha256(repo / relative) != digest:
                    raise ValueError(f'Source changed during sweep: {relative}')
            if prepare_only:
                continue
            status['active'] = entry['id']
            write_json(output / 'status.json', status)
            directory = output / entry['id']
            last = directory / 'last.pt'
            print(f"RUN {len(rows) + 1}/{len(plan)} {entry['id']}", flush=True)
            if last.exists():
                checkpoint = torch.load(last, map_location='cpu', weights_only=False)
                step = checkpoint['state']['step']
                del checkpoint
                if step < entry['config']['training']['steps']:
                    train(entry['config'], directory, resume=last)
            else:
                train(entry['config'], directory)
            metrics = read_trial(directory, entry['config'])
            audited = json.loads((output / 'dataset_audit.json').read_text())['splits']
            fingerprints = {key: audited[key]['fingerprint'] for key in ('train', 'validation')}
            if metrics['fingerprints'] != fingerprints:
                raise ValueError('Run fingerprints differ from the dataset audit')
            rows.append({**{k: entry[k] for k in ('id', 'width', 'seed', 'variant')}, **metrics})
            report(output, rows, base)
            status['completed'].append(entry['id'])
            write_json(output / 'status.json', status)
            print(f"FINISHED {entry['id']}: validation {metrics['validation_accuracy']:.2%}", flush=True)
        if not prepare_only:
            status.update(state='complete', active=None)
            write_json(output / 'status.json', status)
            return report(output, rows, base)
    except BaseException as error:
        status.update(state='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                      error=repr(error))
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
        command = [sys.executable, '-u', '-m', 'src.training.validation_width_sweep',
                   '--config', args.config, '--output', args.output]
        if args.resume:
            command.append('--resume')
        if args.prepare_only:
            command.append('--prepare-only')
        with log.open('x', buffering=1) as stream:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        Path(str(args.output) + '.pid').write_text(str(process.pid) + '\n')
        print(json.dumps(dict(pid=process.pid, log=str(log), output=args.output)), flush=True)
        return
    base = load_config(args.config)
    if not args.prepare_only and base['training']['device'] == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    run_sweep(base, args.output, args.resume, args.prepare_only)


if __name__ == '__main__':
    main()
