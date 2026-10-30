"""Calibrate SIGReg on validation, then run a fixed matched multi-hop study."""

import argparse
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

import torch
import yaml

from src.analysis.graph_data_audit import audit_graph_data
from src.analysis.multihop_study import report_study
from src.models import ModelConfig, TransformerClassifier
from .metrics import parameter_count
from .sigreg import make_regularizer
from .trainer import evaluate_checkpoint, load_config, train


VARIANTS = {
    'causal': ('causal', 'last', False),
    'causal_sigreg': ('causal', 'last', True),
    'shifted_last': ('shifted', 'last', False),
    'shifted_concat': ('shifted', 'concat', False),
    'shifted_concat_sigreg': ('shifted', 'concat', True),
}
REPO = Path(__file__).resolve().parents[2]


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def make_config(base, hop, seed, variant, gain=None):
    architecture, readout, regularized = VARIANTS[variant]
    config = {key: copy.deepcopy(base[key]) for key in ('model', 'data', 'training')}
    config['model'].update(architecture=architecture, readout=readout)
    config['data']['hops'] = [hop]
    config['training'].update(seed=seed, steps=base['study']['steps'])
    config['training'].pop('regularizer', None)
    if regularized:
        if gain is None or not math.isfinite(gain) or gain <= 0:
            raise ValueError('A positive, finite regularizer gain is required')
        config['training']['regularizer'] = {
            **base['study']['regularizer'], 'weight': gain,
        }
    ModelConfig(**config['model'])
    make_regularizer(config['training'].get('regularizer'))
    return config


def study_plan(base):
    settings = base['study']
    hops, seeds = settings['hops'], settings['seeds']
    variants = settings['variants']
    calibration = settings['calibration']
    if (settings['steps'] < 1 or not hops or not seeds or not variants
            or len(set(hops)) != len(hops) or min(hops) < 1
            or len(set(seeds)) != len(seeds) or len(set(variants)) != len(variants)
            or any(variant not in VARIANTS for variant in variants)):
        raise ValueError('Invalid or duplicate study tasks')
    if ('schedule_steps' in base['training']
            or base['training'].get('max_train_flops') is not None):
        raise ValueError('Study requires a fresh full-budget cosine schedule')
    gains = calibration['gains']
    if (not gains or len(set(gains)) != len(gains)
            or any(not math.isfinite(gain) or gain <= 0 for gain in gains)
            or not 0 < calibration['steps'] < settings['steps']
            or not set(calibration['hops']) <= set(hops)
            or not set(calibration['seeds']) <= set(seeds)):
        raise ValueError('Invalid gain calibration plan')
    trials = []
    for hop in calibration['hops']:
        for seed in calibration['seeds']:
            for gain in gains:
                name = f'hops_{hop}/gain_{gain:g}_seed{seed}'
                trials.append({'id': name, 'hop': hop, 'seed': seed, 'gain': gain,
                               'config': make_config(base, hop, seed, 'shifted_concat_sigreg', gain)})
    pairs = [(hop, seed) for hop in hops for seed in seeds]
    first = tuple(settings.get('first_task', pairs[0]))
    if first not in pairs:
        raise ValueError('first_task must belong to the main plan')
    pairs = [first] + [pair for pair in pairs if pair != first]
    runs = [{'id': f'hops_{hop}/{variant}_seed{seed}', 'hop': hop,
             'seed': seed, 'variant': variant}
            for hop, seed in pairs for variant in variants]
    return {'base': copy.deepcopy(base), 'calibration': trials, 'runs': runs,
            'selection_rule': 'mean fixed-calibration-step validation accuracy descending, '
                              'then mean validation cross entropy ascending, then gain ascending',
            'test_policy': 'No test inference during calibration. Evaluate the earliest maximum '
                           'validation-accuracy main checkpoint once on test after full training.',
            'schedule': 'Every run has the same fresh full-budget cosine schedule; '
                        'calibration stops early without changing that schedule.',
            'regularized_causal_control': 'Same gain/statistic normalization and projection count; '
                                         '64-dimensional causal features versus 192-dimensional concat.'}


def select_gain(rows, gains, expected_cases):
    if any(not math.isfinite(row['validation_accuracy']) or not 0 <= row['validation_accuracy'] <= 1
           or not math.isfinite(row['validation_loss']) or row['validation_loss'] < 0 for row in rows):
        raise ValueError('Calibration validation metrics must be finite and valid')
    ranking = []
    for gain in gains:
        group = [row for row in rows if row['gain'] == gain]
        if len(group) != expected_cases or len({(r['hop'], r['seed']) for r in group}) != expected_cases:
            raise ValueError('Gain selection requires every declared calibration case exactly once')
        ranking.append({'gain': gain,
                        'mean_validation_accuracy': sum(r['validation_accuracy'] for r in group) / len(group),
                        'mean_validation_loss': sum(r['validation_loss'] for r in group) / len(group)})
    ranking.sort(key=lambda row: (-row['mean_validation_accuracy'], row['mean_validation_loss'], row['gain']))
    return {'selected_gain': ranking[0]['gain'], 'ranking': ranking, 'trials': rows}


def archive_sources(output):
    paths = sorted((REPO / 'src').rglob('*.py')) + [REPO / 'configs/graph_random_multihop_long_32000.yaml']
    hashes = {}
    for path in paths:
        if not path.exists():
            continue
        relative = path.relative_to(REPO)
        destination = output / 'source_snapshot' / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        hashes[str(relative)] = digest(path)
    atomic_json(output / 'source_hashes.json', hashes)


def verify_sources(output):
    for relative, expected in json.loads((output / 'source_hashes.json').read_text()).items():
        if digest(REPO / relative) != expected:
            raise ValueError(f'Source changed during study: {relative}')
        if digest(output / 'source_snapshot' / relative) != expected:
            raise ValueError(f'Archived source differs: {relative}')


def evaluate_once(checkpoint, split, output):
    predictions = output.with_name(output.stem + '_predictions.json')
    binding_path = output.with_name(output.stem + '_checkpoint.json')
    identity = {'checkpoint_sha256': digest(checkpoint), 'split': split}
    if output.exists() and predictions.exists() and binding_path.exists():
        try:
            result = json.loads(output.read_text())
            records = json.loads(predictions.read_text())
            binding = json.loads(binding_path.read_text())
            if (all(binding.get(key) == value for key, value in identity.items())
                    and binding.get('checkpoint_step') == result['checkpoint_step']
                    and result['split'] == split and len(records) == result['metrics']['count']):
                return result
        except (json.JSONDecodeError, KeyError):
            pass
    result = evaluate_checkpoint(checkpoint, split, output=output)
    atomic_json(binding_path, dict(identity, checkpoint_step=result['checkpoint_step']))
    return result


def audit_run(directory, config, audit, expected_steps):
    last_path, best_path = directory / 'last.pt', directory / 'best.pt'
    last = torch.load(last_path, map_location='cpu', weights_only=False)
    best = torch.load(best_path, map_location='cpu', weights_only=False)
    if last['config'] != config or last['state']['step'] != expected_steps:
        raise ValueError(f'Run budget/config mismatch: {directory}')
    expected_fingerprints = {split: audit['splits'][split]['fingerprint'] for split in ('train', 'validation')}
    if last['fingerprints'] != expected_fingerprints or best['fingerprints'] != expected_fingerprints:
        raise ValueError(f'Dataset fingerprint mismatch: {directory}')
    if best['config'] != config or best['precision'] != last['precision']:
        raise ValueError(f'Selected checkpoint mismatch: {directory}')
    history = last['state']['history']
    selected = max(history, key=lambda row: row['validation_accuracy'])
    if best['state']['step'] != selected['step']:
        raise ValueError(f'Wrong earliest validation checkpoint: {directory}')
    for checkpoint in (best, last):
        for tensor in checkpoint['model'].values():
            if not torch.isfinite(tensor).all():
                raise ValueError(f'Nonfinite checkpoint weights: {directory}')
        for slot in checkpoint['optimizer']['state'].values():
            for value in slot.values():
                if torch.is_tensor(value) and not torch.isfinite(value).all():
                    raise ValueError(f'Nonfinite optimizer state: {directory}')
    regularized = bool(config['training'].get('regularizer'))
    if ('regularizer_rng' in last) != regularized:
        raise ValueError(f'Regularizer RNG state mismatch: {directory}')
    factors = last['model'].get('transformer.token_factors')
    vocab_size = factors.shape[0] if factors is not None else last['model']['transformer.embedding.weight'].shape[0]
    classes = last['model']['classifier.bias'].numel()
    model = TransformerClassifier.from_config(ModelConfig.from_checkpoint(config['model']), vocab_size, classes, factors)
    model.load_state_dict(last['model'], strict=True)
    runtime = json.loads((directory / 'run.json').read_text())
    if runtime['parameters'] != parameter_count(model):
        raise ValueError(f'Parameter count mismatch: {directory}')
    if config['training']['device'] == 'cuda' and last['precision'] not in ('bfloat16', 'float16'):
        raise ValueError('GPU experiment did not use the expected mixed precision')
    milestones = {str(row['step']): row for row in history
                  if row['step'] in (8000, 16000, 24000, 32000)}
    result = {'steps': expected_steps, 'selected_step': best['state']['step'],
              'parameters': runtime['parameters'], 'precision': last['precision'],
              'hardware_name': runtime['name'], 'torch_version': str(runtime['torch']),
              'sampler_rng_sha256': hashlib.sha256(last['sampler_rng'].numpy().tobytes()).hexdigest(),
              'last_sha256': digest(last_path), 'best_sha256': digest(best_path),
              'final_train_accuracy': history[-1]['train_accuracy'],
              'final_train_loss': history[-1]['train_loss'],
              'final_validation_accuracy': history[-1]['validation_accuracy'],
              'final_validation_loss': history[-1]['validation_loss'],
              'training_seconds': last['state']['training_seconds'],
              'train_flops_estimate': last['state']['flops_estimate'], 'milestones': milestones}
    del model, last, best
    return result


def run_study(base, output, resume=False):
    plan = study_plan(base)
    output = Path(output)
    if resume:
        if json.loads((output / 'plan.json').read_text()) != plan:
            raise ValueError('Resume requires the identical declared study plan')
        verify_sources(output)
    else:
        output.mkdir(parents=True, exist_ok=False)
        atomic_json(output / 'plan.json', plan)
        (output / 'base_config.yaml').write_text(yaml.safe_dump(base, sort_keys=False))
        archive_sources(output)
    status = {'state': 'running', 'pid': os.getpid(), 'started_or_resumed_utc': timestamp(),
              'phase': 'calibration', 'active_run': None, 'next_run': None,
              'planned_calibration_runs': len(plan['calibration']), 'planned_main_runs': len(plan['runs']),
              'calibration_steps': base['study']['calibration']['steps'],
              'main_steps': base['study']['steps'], 'completed_calibration': [], 'completed_main': [],
              'resume_command': f'python3 -u -m src.training.multihop_study --config {output}/base_config.yaml '
                                f'--output {output} --resume --detach'}
    atomic_json(output / 'status.json', status)
    audits, sampler_references, environments = {}, {}, set()

    def save_status(phase, active, next_run=None):
        status.update(phase=phase, active_run=active, next_run=next_run, updated_utc=timestamp())
        atomic_json(output / 'status.json', status)

    def get_audit(hop):
        if hop not in audits:
            path = output / f'hops_{hop}' / 'dataset_audit.json'
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                audits[hop] = json.loads(path.read_text())
            else:
                save_status('data_audit', {'hop': hop})
                config = make_config(base, hop, 0, 'shifted_concat')
                print(f'Auditing datasets at hop {hop}', flush=True)
                audits[hop] = audit_graph_data(config)
                atomic_json(path, audits[hop])
        return audits[hop]

    def check_sampler(row, phase, steps):
        environments.add((row['precision'], row['hardware_name'], row['torch_version']))
        if len(environments) > 1:
            raise ValueError('Precision/GPU/PyTorch environment changed within the study')
        key = (phase, row['hop'], row['seed'], steps)
        previous = sampler_references.setdefault(key, row['sampler_rng_sha256'])
        if previous != row['sampler_rng_sha256']:
            raise ValueError(f'Sampler stream mismatch: {row}')

    try:
        calibration_rows = []
        for index, trial in enumerate(plan['calibration']):
            directory = output / 'calibration' / trial['id']
            completed = directory / 'completed.json'
            get_audit(trial['hop'])
            save_status('calibration', trial, plan['calibration'][index + 1]['id']
                        if index + 1 < len(plan['calibration']) else 'gain_selection')
            if completed.exists():
                row = json.loads(completed.read_text())
                if digest(directory / 'last.pt') != row['last_sha256']:
                    raise ValueError('Completed calibration checkpoint changed')
            else:
                verify_sources(output)
                checkpoint = directory / 'last.pt'
                print(f"CALIBRATION {index+1}/{len(plan['calibration'])}: {trial['id']}", flush=True)
                train(trial['config'], directory, resume=checkpoint if checkpoint.exists() else None,
                      stop_after=base['study']['calibration']['steps'])
                audit = audit_run(directory, trial['config'], audits[trial['hop']], base['study']['calibration']['steps'])
                validation = evaluate_once(directory / 'last.pt', 'validation', directory / 'milestone_validation.json')
                if (validation['checkpoint_step'] != base['study']['calibration']['steps']
                        or validation['dataset_fingerprint'] != audits[trial['hop']]['splits']['validation']['fingerprint']
                        or validation['metrics']['accuracy'] != audit['final_validation_accuracy']
                        or abs(validation['metrics']['loss'] - audit['final_validation_loss']) > 1e-6):
                    raise ValueError('Calibration evaluation does not match the fixed audited milestone')
                row = {key: trial[key] for key in ('id', 'hop', 'seed', 'gain')}
                row.update(audit, validation_accuracy=validation['metrics']['accuracy'],
                           validation_loss=validation['metrics']['loss'])
                atomic_json(completed, row)
            check_sampler(row, 'calibration', row['steps'])
            calibration_rows.append(row)
            status['completed_calibration'].append(trial['id'])
            atomic_json(output / 'calibration_results.json', calibration_rows)
        calibration = base['study']['calibration']
        selection = select_gain(calibration_rows, calibration['gains'],
                                len(calibration['hops']) * len(calibration['seeds']))
        selection.update(selection_rule=plan['selection_rule'], selected_using='validation_only',
                         selection_step=calibration['steps'], planned_cosine_steps=base['study']['steps'],
                         selection_bias='Gain selection uses hop1/2 validation sets and seeds0/1; '
                                        'test inference is deferred to final main runs.')
        if (output / 'gain_selection.json').exists():
            if json.loads((output / 'gain_selection.json').read_text()) != selection:
                raise ValueError('Previously frozen gain selection changed')
        else:
            atomic_json(output / 'gain_selection.json', selection)
        gain = selection['selected_gain']
        status['selected_gain'] = gain
        print(f'FROZEN SIGReg GAIN: {gain:g}; ranking: {selection["ranking"]}', flush=True)
        winning = {(row['hop'], row['seed']): output / 'calibration' / row['id'] / 'last.pt'
                   for row in calibration_rows if row['gain'] == gain}
        rows = []
        for index, entry in enumerate(plan['runs']):
            config = make_config(base, entry['hop'], entry['seed'], entry['variant'], gain)
            get_audit(entry['hop'])
            directory = output / entry['id']
            completed = directory / 'completed.json'
            save_status('main', entry, plan['runs'][index + 1]['id'] if index + 1 < len(plan['runs']) else None)
            if completed.exists():
                row = json.loads(completed.read_text())
                if digest(directory / 'last.pt') != row['last_sha256'] or digest(directory / 'best.pt') != row['best_sha256']:
                    raise ValueError('Completed main checkpoint changed')
            else:
                verify_sources(output)
                checkpoint = directory / 'last.pt'
                reuse = winning.get((entry['hop'], entry['seed'])) if entry['variant'] == 'shifted_concat_sigreg' else None
                source = checkpoint if checkpoint.exists() else reuse
                print(f"MAIN {index+1}/{len(plan['runs'])}: {entry['id']} gain={gain:g} reuse={reuse}", flush=True)
                train(config, directory, resume=source)
                row = dict(entry, **audit_run(directory, config, audits[entry['hop']], base['study']['steps']))
                selected = directory / 'best.pt'
                validation = evaluate_once(selected, 'validation', directory / 'validation.json')
                test = evaluate_once(selected, 'test', directory / 'test.json')
                if test['dataset_fingerprint'] != audits[entry['hop']]['splits']['test']['fingerprint']:
                    raise ValueError('Held-out test fingerprint mismatch')
                if validation['checkpoint_step'] != row['selected_step'] or test['checkpoint_step'] != row['selected_step']:
                    raise ValueError('Evaluation used the wrong selected checkpoint')
                row.update(validation_accuracy=validation['metrics']['accuracy'],
                           validation_loss=validation['metrics']['loss'], test_accuracy=test['metrics']['accuracy'],
                           test_loss=test['metrics']['loss'], regularizer_gain=gain if VARIANTS[entry['variant']][2] else 0,
                           reused_calibration_checkpoint=str(reuse) if reuse else None,
                           additional_steps=base['study']['steps'] - (calibration['steps'] if reuse else 0))
                if (entry['variant'] in ('shifted_concat', 'shifted_concat_sigreg')
                        and entry['hop'] in base['study'].get('slot_analysis_hops', [])
                        and config['training']['device'] == 'cuda'):
                    from src.analysis.slot_information import inspect_checkpoint
                    slot_result = inspect_checkpoint(selected, directory / 'slot_analysis', 'validation', 'cuda')
                    if not slot_result['checkpoint_unchanged'] or slot_result['initial_capture_replay_logits_max_abs'] != 0:
                        raise ValueError('Slot probe changed checkpoint or failed exact logit replay')
                    row['slot_analysis'] = {'examples': slot_result['examples'],
                                            'baseline_accuracy': slot_result['baseline']['accuracy'],
                                            'mean_feature_cosine': slot_result['mean_feature_cosine']}
                atomic_json(completed, row)
            check_sampler(row, 'main', row['steps'])
            rows.append(row)
            status['completed_main'].append(entry['id'])
            atomic_json(output / 'results.json', rows)
            report_study(output)
            print(f"COMPLETED {entry['id']}: val={row['validation_accuracy']:.4f} test={row['test_accuracy']:.4f}", flush=True)
        verify_sources(output)
        save_status('complete', None)
        status['state'] = 'complete'
        status['completed_utc'] = timestamp()
        atomic_json(output / 'status.json', status)
        report_study(output)
        print(f'COMPLETE: {output}', flush=True)
        return status
    except BaseException as error:
        status.update(state='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                      error=repr(error), updated_utc=timestamp())
        atomic_json(output / 'status.json', status)
        (output / 'failure.log').write_text(traceback.format_exc())
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/graph_random_multihop_long_32000.yaml')
    parser.add_argument('--output', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--detach', action='store_true', help='Launch an independent persistent worker')
    args = parser.parse_args()
    if args.detach:
        log = Path(args.output).with_suffix('.launch.log')
        log.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, '-u', '-m', 'src.training.multihop_study',
                   '--config', args.config, '--output', args.output]
        if args.resume:
            command.append('--resume')
        with log.open('a' if args.resume else 'x', buffering=1) as stream:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True, cwd=REPO)
        Path(args.output).with_suffix('.pid').write_text(str(process.pid) + '\n')
        print(json.dumps({'pid': process.pid, 'log': str(log), 'output': args.output}), flush=True)
        return
    base = load_config(args.config)
    if base['training']['device'] != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('The long experiment requires CUDA; refusing CPU fallback')
    lock_path = Path(args.output).with_suffix('.lock')
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('A worker already holds this study lock') from error
        lock.seek(0)
        lock.truncate()
        lock.write(str(os.getpid()) + '\n')
        lock.flush()
        run_study(base, args.output, args.resume)


if __name__ == '__main__':
    main()
