"""Check memorization of a tiny fixed graph dataset; never evaluate the test set."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from src.analysis.graph_data_audit import audit_graph_data
from .learning_rate_sweep import sha256
from .trainer import evaluate_checkpoint, load_config, train, write_json
from .width_sweep import width_plan


def fitted(history):
    if len(history) >= 3 and all(row['train_accuracy'] == 1. for row in history[-3:]):
        return 'Three consecutive intervals at 100% online training accuracy'
    return None


def run(base, output):
    if base['data']['training_augmentation']:
        raise ValueError('Tiny overfit diagnostic requires fixed training examples')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    import yaml
    (output / 'base_config.yaml').write_text(yaml.safe_dump(base, sort_keys=False))
    plan = width_plan(base)
    write_json(output / 'plan.json', plan)
    repo = Path(__file__).resolve().parents[2]
    manifest = {}
    for path in sorted((repo / 'src').rglob('*.py')):
        relative = path.relative_to(repo)
        target = output / 'source_snapshot' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        manifest[str(relative)] = sha256(path)
    write_json(output / 'source_manifest.json', manifest)
    status = dict(state='running', active=None, completed=[], total_runs=len(plan))
    write_json(output / 'status.json', status)
    rows = []
    try:
        write_json(output / 'dataset_audit.json', audit_graph_data(base))
        for entry in plan:
            for relative, digest in manifest.items():
                if sha256(repo / relative) != digest:
                    raise ValueError(f'Source changed: {relative}')
            status['active'] = entry['id']
            write_json(output / 'status.json', status)
            directory = output / entry['id']
            print(f"RUN {entry['id']}", flush=True)
            state = train(entry['config'], directory, stopping_rule=fitted)
            training = evaluate_checkpoint(directory / 'last.pt', 'train')
            validation = evaluate_checkpoint(directory / 'last.pt', 'validation')
            if training['dataset_fingerprint'] != json.loads(
                    (output / 'dataset_audit.json').read_text())['splits']['train']['fingerprint']:
                raise ValueError('Training evaluation fingerprint mismatch')
            rows.append(dict(id=entry['id'], steps=state['step'],
                             stopping_reason=state.get('stopping_reason'),
                             training=training['metrics'], validation=validation['metrics']))
            write_json(output / 'results.json', dict(runs=rows))
            lines = ['# Tiny fixed-data two-hop diagnostic', '',
                     'Final checkpoint evaluated on every fixed training example. '
                     'Validation is descriptive; no checkpoint selection for this diagnostic. '
                     'No test inference. One seed; memorization does not establish reasoning.', '',
                     '| Variant | Steps | Exact training accuracy | Training CE | Validation accuracy |',
                     '| --- | ---: | ---: | ---: | ---: |']
            for row in rows:
                lines.append(f"| {row['id']} | {row['steps']} | {row['training']['accuracy']:.2%} | "
                             f"{row['training']['loss']:.4f} | {row['validation']['accuracy']:.2%} |")
            (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')
            status['completed'].append(entry['id'])
            write_json(output / 'status.json', status)
            print(f"FINISHED {entry['id']}: exact train {training['metrics']['accuracy']:.2%}", flush=True)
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
            process = subprocess.Popen([sys.executable, '-u', '-m', 'src.training.tiny_overfit',
                                        '--config', args.config, '--output', args.output],
                                       stdin=subprocess.DEVNULL, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        Path(str(args.output) + '.pid').write_text(str(process.pid) + '\n')
        print(json.dumps(dict(pid=process.pid, log=str(log))), flush=True)
        return
    run(load_config(args.config), args.output)


if __name__ == '__main__':
    main()
