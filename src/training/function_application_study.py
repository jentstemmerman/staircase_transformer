"""Normal versus staircase repeated-function-application pilot; validation only."""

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
from .trainer import dataset_digest, evaluate_checkpoint, load_config, seed_everything, train, write_json


def audit_data(config):
    audit, identities = {}, {}
    examples = {}
    for split in ('train', 'validation'):
        dataset = make_dataset(config, split)
        strata, ids = Counter(), set()
        for example in dataset:
            table, start, count = dataset.decode(example['tokens'])
            answer = start
            for _ in range(count):
                answer = table[answer]
            if answer != example['label']:
                raise ValueError('Raw-token function iteration disagrees with label')
            identity = hashlib.sha256(json.dumps(table).encode()).hexdigest()
            if identity != example['metadata']['problem_id']:
                raise ValueError('Table identity mismatch')
            ids.add(identity)
            strata[(count, answer)] += 1
            if split == 'train' and str(count) not in examples:
                chain = [start]
                for _ in range(count):
                    chain.append(table[chain[-1]])
                examples[str(count)] = dict(table=table, start=start, applications=count,
                                             chain=chain, answer=answer)
        if len(strata) != dataset.num_classes * len(dataset.config.applications) or len(set(strata.values())) != 1:
            raise ValueError('Application/answer strata are not balanced')
        identities[split] = ids
        audit[split] = dict(examples=len(dataset), unique_tables=len(ids),
                            fingerprint=dataset_digest(dataset),
                            strata={f'{k}:{answer}': n for (k, answer), n in sorted(strata.items())})
    if not identities['train'].isdisjoint(identities['validation']):
        raise ValueError('Training and validation share a lookup table')
    return dict(splits=audit, tables_disjoint=True, raw_labels_verified=True,
                chance_accuracy=1 / config['n_symbols'], examples=examples)


def plan_trials(base):
    if base['data']['task'] != 'function_application' or base['training'].get('regularizer'):
        raise ValueError('This initial comparison uses function_application without regularization')
    if base['model'].get('readout_init') != 'last_slot':
        raise ValueError('Matched last-slot initialization is required')
    seeds = base['study']['seeds']
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Distinct seeds required')
    plan = []
    variants = base['study'].get('variants', ['normal', 'staircase'])
    if (not variants or len(set(variants)) != len(variants) or
            any(v not in ('normal', 'staircase', 'staircase_sigreg') for v in variants)):
        raise ValueError('Use distinct normal/staircase/staircase_sigreg variants')
    regularizer = base['study'].get('staircase_regularizer',
                                  dict(type='per_example_sigreg', weight=.03,
                                       num_projections=1024, knots=17))
    if 'staircase_sigreg' in variants:
        from .sigreg import make_regularizer
        weight, module = make_regularizer(regularizer)
        if weight <= 0 or module is None or regularizer['type'] != 'per_example_sigreg':
            raise ValueError('staircase_sigreg requires positive per_example_sigreg')
    widths = base['study'].get('widths', [base['model']['d_model']])
    if not widths or len(set(widths)) != len(widths) or any(type(w) is not int or w < 1 for w in widths):
        raise ValueError('Distinct positive widths required')
    ratio = base['study'].get('d_ff_ratio', base['model']['d_ff'] / base['model']['d_model'])
    if ratio <= 0 or any(w * ratio != int(w * ratio) for w in widths):
        raise ValueError('FFN ratio must produce positive integer dimensions')
    for width in widths:
        for seed in seeds:
            for variant in variants:
                config = copy.deepcopy(base)
                config['model'].update(architecture='causal' if variant == 'normal' else 'shifted',
                                       readout='last' if variant == 'normal' else 'concat',
                                       d_model=width, d_ff=int(width * ratio))
                c = ModelConfig(**config['model'])
                if width % c.n_heads or (c.position == 'rope' and (width // c.n_heads) % 2):
                    raise ValueError('Width must support the configured attention heads and RoPE')
                config['training']['seed'] = seed
                if variant == 'staircase_sigreg':
                    config['training']['regularizer'] = copy.deepcopy(regularizer)
                name = f'{variant}_seed{seed}'
                if 'widths' in base['study']:
                    name = f'w{width}_{name}'
                plan.append(dict(id=name, variant=variant, seed=seed, width=width, config=config))
    return plan


def audit_initialization(base, plan):
    dataset = make_dataset(base['data'], 'validation')
    audit = {}
    for entry in plan:
        seed_everything(entry['seed'])
        model = TransformerClassifier.from_config(ModelConfig(**entry['config']['model']),
                                                   dataset.vocab_size, dataset.num_classes)
        digest = hashlib.sha256()
        for name, value in model.transformer.state_dict().items():
            digest.update(name.encode())
            digest.update(value.numpy().tobytes())
        width = model.config.d_model
        head = hashlib.sha256(model.classifier.weight[:, -width:].detach().numpy().tobytes()
                              + model.classifier.bias.detach().numpy().tobytes()).hexdigest()
        key = f'w{entry["width"]}_seed{entry["seed"]}' if 'widths' in base['study'] else str(entry['seed'])
        audit.setdefault(key, {})[entry['variant']] = dict(backbone=digest.hexdigest(), head=head)
    if any(any(value != next(iter(pair.values())) for value in pair.values()) for pair in audit.values()):
        raise ValueError('Initial backbone or last head slice differs')
    return audit


def report(output, rows, base):
    summaries = []
    for width, variant in sorted({(row['width'], row['variant']) for row in rows}):
        group = [r for r in rows if (r['width'], r['variant']) == (width, variant)]
        metrics = dict(overall=[r['final_validation']['accuracy'] for r in group])
        metrics.update({f'applications_{k}': [r['final_validation']['groups'][f'hops={k}']['accuracy']
                                             for r in group] for k in base['data']['applications']})
        summaries.append(dict(width=width, variant=variant, seeds=[r['seed'] for r in group],
                              completed_seeds=len(group),
                              metrics={k: dict(mean=mean(v), sd=stdev(v) if len(v) > 1 else None)
                                       for k, v in metrics.items()}))
    lines = ['# Repeated function application', '',
             'One classification target per table/query. Final validation is primary; no test inference.',
             'Normal causal last-slot versus staircase concat. Matched initialization, data and updates.',
             f'Regularized variants use per-example SIGReg: {base["study"].get("staircase_regularizer", {})}.',
             f'Updates per run: {base["training"]["steps"]}; seeds: {base["study"]["seeds"]}.',
             f'Family: {base["data"].get("family", "single_cycle")}; symbols: {base["data"]["n_symbols"]}; '
             f'application counts: {base["data"]["applications"]}. Rows shuffled during training.',
             f'Balanced answer classes; chance = {1 / base["data"]["n_symbols"]:.2%}.',
             'Means and sample SD use completed seeds. Parameters and estimated compute differ.', '',
             '| Width | Model | Completed seeds | Final validation mean ± SD | Mean accuracy by applications |',
             '|---:|---|---:|---:|---|']
    for group in summaries:
        metric = group['metrics']['overall']
        sd = f'{metric["sd"]:.2%}' if metric['sd'] is not None else 'n/a'
        hops = ', '.join(f'{k}: {group["metrics"][f"applications_{k}"]["mean"]:.2%}'
                         for k in base['data']['applications'])
        lines.append(f'| {group["width"]} | {group["variant"]} | {group["completed_seeds"]} | '
                     f'{metric["mean"]:.2%} ± {sd} | {hops} |')
    lines.extend(['', '| Width | Model | Seed | Final validation | Best validation | Accuracy by applications |',
                  '|---:|---|---:|---:|---:|---|'])
    for row in rows:
        groups = row['final_validation']['groups']
        hops = ', '.join(f'{k}: {groups[f"hops={k}"]["accuracy"]:.2%}' for k in base['data']['applications'])
        lines.append(f'| {row["width"]} | {row["variant"]} | {row["seed"]} | {row["final_validation"]["accuracy"]:.2%} | '
                     f'{row["best_validation"]["accuracy"]:.2%} | {hops} |')
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    write_json(output / 'comparison.json', dict(runs=rows, summary=summaries,
                                              primary_metric='final_validation_accuracy'))
    if 'widths' in base['study']:
        from src.analysis.function_application_sweep import plot
        plot(output)


def run(base, output, resume=False):
    plan = plan_trials(base)
    output.mkdir(parents=True, exist_ok=resume)
    if not resume:
        write_json(output / 'status.json', dict(state='preparing', active=None, completed=[]))
        (output / 'config.yaml').write_text(yaml.safe_dump(base, sort_keys=False))
        manifest = {}
        for path in Path('src').rglob('*.py'):
            target = output / 'source' / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            manifest[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        write_json(output / 'source_manifest.json', manifest)
        write_json(output / 'plan.json', plan)
        write_json(output / 'dataset_audit.json', audit_data(base['data']))
        write_json(output / 'initialization_audit.json', audit_initialization(base, plan))
    elif load_config(output / 'config.yaml') != base:
        raise ValueError('Resume config differs')
    manifest = json.loads((output / 'source_manifest.json').read_text())
    fingerprints = {split: data['fingerprint'] for split, data in
                    json.loads((output / 'dataset_audit.json').read_text())['splits'].items()}
    rows, status = [], dict(state='running', active=None, completed=[], total_runs=len(plan))
    try:
        for entry in plan:
            if any(hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest for path, digest in manifest.items()):
                raise ValueError('Source changed during comparison')
            status['active'] = entry['id']
            write_json(output / 'status.json', status)
            directory = output / entry['id']
            checkpoint = directory / 'last.pt'
            print(f'RUN {entry["id"]}', flush=True)
            if checkpoint.exists():
                saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
                if saved['state']['step'] < entry['config']['training']['steps']:
                    train(entry['config'], directory, resume=checkpoint)
            else:
                train(entry['config'], directory)
            saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
            if saved['fingerprints'] != fingerprints:
                raise ValueError('Run dataset does not match audited data')
            if saved['state']['step'] != entry['config']['training']['steps']:
                raise ValueError('Run did not complete its declared update budget')
            final = evaluate_checkpoint(checkpoint, 'validation', output=directory / 'validation_final.json')
            best = evaluate_checkpoint(directory / 'best.pt', 'validation', output=directory / 'validation_best.json')
            rows.append(dict(id=entry['id'], variant=entry['variant'], seed=entry['seed'], width=entry['width'],
                             d_ff=entry['config']['model']['d_ff'],
                             final_train_accuracy=saved['state']['history'][-1]['train_accuracy'],
                             training_seconds=saved['state']['history'][-1]['training_seconds'],
                             final_validation=final['metrics'], best_validation=best['metrics'],
                             parameters=final['parameters'], completed_steps=saved['state']['step']))
            report(output, rows, base)
            status['completed'].append(entry['id'])
            print(f'FINISHED {entry["id"]}: {final["metrics"]["accuracy"]:.2%}', flush=True)
        status.update(state='complete', active=None)
        pairs = {}
        for entry in plan:
            saved = torch.load(output / entry['id'] / 'last.pt', map_location='cpu', weights_only=False)
            key = (entry['width'], entry['seed'])
            if key in pairs and not torch.equal(pairs[key], saved['sampler_rng']):
                raise ValueError('Paired final sampler states differ')
            pairs[key] = saved['sampler_rng']
        if any(hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest for path, digest in manifest.items()):
            raise ValueError('Source changed during comparison')
        write_json(output / 'integrity_audit.json', dict(completed_runs=len(rows),
                   full_budgets_verified=True, paired_sampler_states_equal=True,
                   dataset_fingerprints_verified=True, recorded_sources_unchanged=True,
                   test_evaluated=False))
    except BaseException as error:
        status.update(state='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', error=repr(error))
        raise
    finally:
        write_json(output / 'status.json', status)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/function_application.yaml'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'))
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--detach', action='store_true')
    args = parser.parse_args()
    if args.detach:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        log = Path(str(args.output) + '.log')
        command = [sys.executable, '-u', '-m', 'src.training.function_application_study',
                   *[arg for arg in sys.argv[1:] if arg != '--detach']]
        with log.open('a' if args.resume else 'x') as stream:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        print(json.dumps(dict(pid=process.pid, training_log=str(log))), flush=True)
        return
    base = load_config(args.config)
    if args.device:
        base['training']['device'] = args.device
    if args.smoke:
        base['study']['seeds'] = [base['study']['seeds'][0]]
        if 'widths' not in base['study']:
            base['model'].update(d_model=16, n_heads=2, d_ff=32)
        base['data'].update(train_size=72, validation_size=36, test_size=36)
        base['training'].update(steps=6, batch_size=12, eval_every=3, checkpoint_every=3)
        if base['training']['device'] == 'cpu':
            base['training']['compile_mode'] = None
    run(base, args.output, args.resume)


if __name__ == '__main__':
    main()
