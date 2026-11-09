"""Next-character prediction with final-only or dense/two-head supervision.

The default preserves one target per window. training.objective=dense enables
all-position causal training and causally aligned two-head staircase training. Split
the raw text before making windows, so contexts cannot cross split boundaries.
No test inference. Launch logs, source snapshots and resumable checkpoints are
stored with the experiment. Data download is a separate explicit operation.
"""

import argparse
from contextlib import nullcontext
import hashlib
import json
import logging
import math
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import asdict

import torch
from torch.nn import functional as F
import yaml

from src.models import ModelConfig, TransformerClassifier, DenseLanguageModel
from src.training.compilation import compile_transformer_blocks, begin_compiled_step
from src.training.sigreg import PerExampleSIGReg


VARIANTS = ('regular', 'staircase', 'staircase_sigreg')
SOURCE = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def load_text(path, context):
    raw = Path(path).read_bytes()
    text = raw.decode('utf-8')
    if context < 1:
        raise ValueError('context must be positive')
    cuts = (0, int(len(text) * .9), int(len(text) * .95), len(text))
    alphabet = sorted(set(text[:cuts[1]]))
    encode = {char: index + 1 for index, char in enumerate(alphabet)}
    if set(text) - set(alphabet):
        raise ValueError('Held-out text contains characters absent from training vocabulary')
    splits, metadata = {}, {}
    for name, start, end in zip(('train', 'validation', 'test'), cuts, cuts[1:]):
        segment = text[start:end]
        if len(segment) <= context:
            raise ValueError(f'{name} split is shorter than a context plus target')
        splits[name] = torch.tensor([encode[char] for char in segment], dtype=torch.long)
        metadata[name] = dict(start=start, end=end, characters=len(segment),
                              windows=len(segment) - context,
                              sha256=hashlib.sha256(segment.encode()).hexdigest())
    return splits, alphabet, dict(source=SOURCE, sha256=hashlib.sha256(raw).hexdigest(),
                                 vocabulary=alphabet, reserved_padding_id=0, splits=metadata)


def windows(tokens, starts, context):
    indices = starts[:, None] + torch.arange(context, device=tokens.device)
    # Character IDs start at one; output classes start at zero (no PAD class).
    return tokens[indices], tokens[starts + context] - 1


def make_model(options, variant, alphabet_size, seed, objective='last'):
    if objective not in ('last', 'dense'):
        raise ValueError('training.objective must be last or dense')
    if variant not in VARIANTS:
        raise ValueError(f'Unknown variant: {variant}')
    torch.manual_seed(seed)
    config = ModelConfig(**options, architecture='causal' if variant == 'regular' else 'shifted',
                         readout='last' if variant == 'regular' else 'concat')
    model_class = DenseLanguageModel if objective == 'dense' else TransformerClassifier
    return model_class.from_config(config, alphabet_size + 1, alphabet_size)


def precision(device):
    return (torch.autocast('cuda', dtype=torch.bfloat16)
            if device.type == 'cuda' else nullcontext())


@torch.no_grad()
def evaluate(model, tokens, starts, context, batch_size, device):
    model.eval()
    loss, correct = 0., 0
    dense_loss, dense_correct, dense_targets, earlier_loss = 0., 0, 0, 0.
    for chunk in starts.split(batch_size):
        x, y = windows(tokens, chunk, context)
        with precision(device):
            if isinstance(model, DenseLanguageModel):
                predictions = model.dense_forward(x)
                logits = predictions.logits[:, -1]
                targets = predictions.targets(x, y)
                dense_loss += F.cross_entropy(predictions.logits.float().flatten(0, 1),
                                               targets.flatten(), reduction='sum').item()
                earlier_loss += F.cross_entropy(predictions.logits[:, :-1].float().flatten(0, 1),
                                                 targets[:, :-1].flatten(), reduction='sum').item()
                dense_correct += (predictions.logits.argmax(-1) == targets).sum().item()
                dense_targets += targets.numel()
            else:
                logits = model(x)
        loss += F.cross_entropy(logits.float(), y, reduction='sum').item()
        correct += (logits.argmax(-1) == y).sum().item()
    model.train()
    nll = loss / len(starts)
    metrics = dict(nll=nll, bits_per_character=nll / math.log(2), perplexity=math.exp(nll),
                   accuracy=correct / len(starts), windows=len(starts))
    if dense_targets:
        metrics.update(dense_nll=dense_loss / dense_targets,
                       dense_bits_per_character=dense_loss / dense_targets / math.log(2),
                       dense_accuracy=dense_correct / dense_targets,
                       earlier_nll=earlier_loss / (dense_targets - len(starts))
                       if dense_targets > len(starts) else None,
                       targets_per_window=dense_targets // len(starts))
    return metrics


@torch.no_grad()
def generate(model, train, alphabet, context, count, device):
    model.eval()
    # Full-length training prefix avoids introducing a new short-context policy.
    prefix = train[:context].clone()
    ids = prefix.clone()
    generator = torch.Generator(device=device).manual_seed(9876)
    for _ in range(count):
        with precision(device):
            logits = model(ids[-context:][None])
        next_id = torch.multinomial((logits.float() / .8).softmax(-1), 1,
                                    generator=generator).flatten() + 1
        ids = torch.cat((ids, next_id))
    return dict(temperature=.8, seed=9876, checkpoint='best validation NLL',
                prompt=''.join(alphabet[i - 1] for i in prefix.tolist()),
                continuation=''.join(alphabet[i - 1] for i in ids[context:].tolist()))


def train_run(config, variant, seed, splits, alphabet, validation_starts, output, device, resume):
    directory = output / f'{variant}_seed{seed}'
    directory.mkdir(exist_ok=resume)
    settings, context = config['training'], config['data']['context']
    objective = settings.get('objective', 'last')
    model = make_model(config['model'], variant, len(alphabet), seed, objective).to(device)
    targets_per_window = model.targets_per_window(context) if objective == 'dense' else 1
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['lr'],
                                  weight_decay=settings['weight_decay'])
    sampler = torch.Generator(device=device).manual_seed(seed + 12345)
    reg_rng = torch.Generator(device=device).manual_seed(seed + 54321)
    regularizer = PerExampleSIGReg(settings.get('num_projections', 1024)).to(device)
    weight = settings['regularizer_weight'] if variant == 'staircase_sigreg' else 0.
    if weight and model.transformer.readout_slots.num_slots < 2:
        raise ValueError('Per-example SIGReg requires at least two added slots')
    compilation = compile_transformer_blocks(model, settings,
                                             dtype=torch.bfloat16 if device.type == 'cuda' else None,
                                             input_length=context)
    parameters = sum(p.numel() for p in model.parameters())
    write_json(directory / 'run.json', dict(variant=variant, seed=seed, model=asdict(model.config),
               parameters=parameters, device=str(device), precision='bfloat16' if device.type == 'cuda' else 'float32',
               gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
               compilation=compilation, regularizer_weight=weight, objective=objective,
               targets_per_window=targets_per_window, validation_selection='final_context_nll',
               loss_normalization='mean over all available prediction targets'))
    logging.info('%s seed=%s objective=%s targets_per_window=%s parameters=%s',
                 variant, seed, objective, targets_per_window, parameters)
    history, first_step, best, train_seconds = [], 1, float('inf'), 0.
    checkpoint_path = directory / 'last.pt'
    if resume and checkpoint_path.exists():
        saved = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        sampler.set_state(saved['sampler'].cpu())
        reg_rng.set_state(saved['reg_rng'].cpu())
        torch.set_rng_state(saved['rng'].cpu())
        if device.type == 'cuda':
            torch.cuda.set_rng_state(saved['cuda_rng'].cpu(), device)
        history, first_step, best = saved['history'], saved['step'] + 1, saved['best']
        train_seconds = saved['train_seconds']
    totals = [0., 0., 0, 0.]
    for step in range(first_step, settings['steps'] + 1):
        if device.type == 'cuda':
            torch.cuda.synchronize()
        started = time.perf_counter()
        begin_compiled_step(compilation, device)
        warmup = settings['warmup_steps']
        fraction = max(0., (step - warmup) / max(1, settings['steps'] - warmup))
        lr = settings['lr'] * (step / warmup if step <= warmup and warmup else
                                .1 + .9 * .5 * (1 + math.cos(math.pi * fraction)))
        for group in optimizer.param_groups:
            group['lr'] = lr
        starts = torch.randint(len(splits['train']) - context, (settings['batch_size'],),
                               generator=sampler, device=device)
        x, y = windows(splits['train'], starts, context)
        optimizer.zero_grad(set_to_none=True)
        with precision(device):
            if objective == 'dense':
                predictions = model.dense_forward(x)
                features = predictions.slots
                logits = predictions.logits[:, -1]
                ce = predictions.loss(x, y)
            else:
                features = model.transformer(x)
                logits = model.classify(features)
                ce = F.cross_entropy(logits.float(), y)
            final_ce = F.cross_entropy(logits.float(), y)
        penalty = regularizer(features, generator=reg_rng) if weight else ce.new_zeros(())
        loss = ce + weight * penalty
        if not torch.isfinite(loss):
            raise RuntimeError(f'Nonfinite loss at {variant}/{seed}/{step}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        totals[0] += ce.item()
        totals[1] += penalty.item()
        totals[2] += 1
        totals[3] += final_ce.item()
        if device.type == 'cuda':
            torch.cuda.synchronize()
        train_seconds += time.perf_counter() - started
        if step % settings['log_every'] == 0:
            logging.info('%s seed=%s step=%s train_nll=%.4f reg=%.4f training_seconds=%.1f',
                         variant, seed, step, totals[0] / totals[2], totals[1] / totals[2], train_seconds)
        if step % settings['eval_every'] == 0 or step == settings['steps']:
            metrics = evaluate(model, splits['validation'], validation_starts, context,
                               settings['batch_size'], device)
            row = dict(step=step, train_nll=totals[0] / totals[2],
                       regularizer_loss=totals[1] / totals[2], train_seconds=train_seconds,
                       train_final_nll=totals[3] / totals[2], targets_per_window=targets_per_window,
                       predicted_training_characters=step * settings['batch_size'] * targets_per_window,
                       validation=metrics)
            history.append(row)
            if metrics['nll'] < best:
                best = metrics['nll']
                torch.save(dict(model=model.state_dict(), config=config, variant=variant, seed=seed,
                                alphabet=alphabet, step=step, validation=metrics), directory / 'best.pt')
            saved = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                         sampler=sampler.get_state(), reg_rng=reg_rng.get_state(),
                         rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(device)
                         if device.type == 'cuda' else None, step=step, history=history,
                         best=best, train_seconds=train_seconds)
            torch.save(saved, directory / 'last.tmp.pt')
            (directory / 'last.tmp.pt').replace(checkpoint_path)
            write_json(directory / 'history.json', history)
            logging.info('%s seed=%s step=%s validation_bpc=%.4f validation_nll=%.4f',
                         variant, seed, step, metrics['bits_per_character'], metrics['nll'])
            totals = [0., 0., 0, 0.]
    selected = torch.load(directory / 'best.pt', map_location=device, weights_only=False)
    model.load_state_dict(selected['model'])
    sample = generate(model, splits['train'], alphabet, context,
                      settings['sample_characters'], device)
    write_json(directory / 'sample.json', sample)
    (directory / 'sample.txt').write_text(sample['prompt'] + '\n--- generated ---\n' + sample['continuation'])
    result = dict(variant=variant, seed=seed, parameters=parameters, train_seconds=train_seconds,
                  final_validation=history[-1]['validation'], best_validation=selected['validation'],
                  best_step=selected['step'], completed_steps=settings['steps'], objective=objective,
                  targets_per_window=targets_per_window)
    write_json(directory / 'result.json', result)
    return result


def report(output, results):
    config = json.loads((output / 'config.json').read_text())
    context = config['data']['context']
    objective = config['training'].get('objective', 'last')
    rows = ['# Tiny Shakespeare pilot', '',
            (f'Dense supervision over {context}-character windows: regular uses every position; '
             'staircase uses surviving earlier states plus one final concat prediction.'
             if objective == 'dense' else f'One next-character target per {context}-character window.'),
            'Scores and checkpoint selection use the final-context prediction for all variants.',
            'Training loss is averaged over all available targets, plus weighted SIGReg on raw concat slots.',
            'Dense validation losses are diagnostic; models have different position/context distributions.',
            'Raw text split 90/5/5 before windowing. No test evaluation.',
            'Validation uses a fixed, uniformly sampled set of windows; lower BPC is better.',
            'Matched steps, batches, backbone initialization and data order; total head sizes differ.',
            'Single-seed results are exploratory. Training time includes compilation, excludes evaluation.', '',
            '| Variant | Seeds | Targets/window | Parameters | Training seconds (mean) | Final validation BPC (mean ± SD) | Best validation BPC (mean) |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for variant in VARIANTS:
        group = [r for r in results if r['variant'] == variant]
        if group:
            values = [r['final_validation']['bits_per_character'] for r in group]
            sd = f'{statistics.stdev(values):.4f}' if len(values) > 1 else 'n/a'
            rows.append(f'| {variant} | {len(group)} | {group[0].get("targets_per_window", 1)} | '
                        f'{group[0]["parameters"]} | {statistics.mean(r["train_seconds"] for r in group):.2f} | '
                        f'{statistics.mean(values):.4f} ± {sd} | '
                        f'{statistics.mean(r["best_validation"]["bits_per_character"] for r in group):.4f} |')
    (output / 'REPORT.md').write_text('\n'.join(rows) + '\n')
    write_json(output / 'comparison.json', results)


def run(args):
    config = yaml.safe_load(args.config.read_text())
    if args.device:
        config['training']['device'] = args.device
    if args.smoke:
        config['model'].update(d_model=16, n_heads=2, d_ff=32, dropout=0.)
        config['data'].update(context=16, validation_windows=16)
        config['training'].update(steps=3, batch_size=4, eval_every=3, log_every=1,
                                  sample_characters=8, num_projections=8)
        if config['training']['device'] == 'cpu':
            config['training']['compile_mode'] = None
        config['study']['seeds'] = [0]
    output = args.output
    output.mkdir(parents=True, exist_ok=args.resume)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                        handlers=[logging.FileHandler(output / 'train.log'), logging.StreamHandler()])
    if args.resume:
        if json.loads((output / 'config.json').read_text()) != config:
            raise ValueError('Resume configuration must match the original run')
    else:
        write_json(output / 'config.json', config)
        for path in [*Path('src').rglob('*.py'), args.config]:
            destination = output / 'source' / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
        manifest = {str(p.relative_to(output / 'source')): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (output / 'source').rglob('*') if p.is_file()}
        write_json(output / 'source_manifest.json', manifest)
    torch.set_num_threads(config['training']['cpu_threads'])
    device = torch.device(config['training']['device'])
    if device.type == 'cuda' and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError('CUDA BF16 required for this GPU configuration; no silent CPU fallback')
    splits, alphabet, audit = load_text(config['data']['path'], config['data']['context'])
    if args.resume and json.loads((output / 'data_audit.json').read_text()) != audit:
        raise ValueError('Dataset changed since original run')
    write_json(output / 'data_audit.json', audit)
    splits = {key: value.to(device) for key, value in splits.items() if key != 'test'}
    count = min(config['data']['validation_windows'], len(splits['validation']) - config['data']['context'])
    validation_starts = torch.randperm(len(splits['validation']) - config['data']['context'],
                                      generator=torch.Generator().manual_seed(2718))[:count].to(device)
    write_json(output / 'validation_starts.json', validation_starts.tolist())
    counts = torch.bincount(splits['train'] - 1, minlength=len(alphabet)).double()
    targets = splits['validation'][validation_starts + config['data']['context']] - 1
    baseline = -((counts + 1) / (counts.sum() + len(alphabet))).log()[targets].mean().item()
    write_json(output / 'baselines.json', dict(uniform_bpc=math.log2(len(alphabet)),
                                              training_unigram_validation_bpc=baseline / math.log(2)))
    logging.info('device=%s alphabet=%s train_characters=%s validation_windows=%s',
                 device, len(alphabet), len(splits['train']), count)
    results = []
    for seed in config['study']['seeds']:
        for variant in VARIANTS:
            result_path = output / f'{variant}_seed{seed}' / 'result.json'
            if args.resume and result_path.exists():
                result = json.loads(result_path.read_text())
            else:
                result = train_run(config, variant, seed, splits, alphabet, validation_starts,
                                   output, device, args.resume)
            results.append(result)
            report(output, results)
    logging.info('Completed all %s runs; report=%s', len(results), output / 'REPORT.md')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/tiny_shakespeare.yaml'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'))
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--detach', action='store_true')
    args = parser.parse_args()
    if args.detach:
        if args.output.exists() and not args.resume:
            raise FileExistsError(args.output)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        launch_log = Path(str(args.output) + '.launch.log')
        command = [sys.executable, '-u', '-m', 'src.training.tiny_shakespeare',
                   *[arg for arg in sys.argv[1:] if arg != '--detach']]
        with launch_log.open('a' if args.resume else 'x') as stream:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        print(json.dumps(dict(pid=process.pid, launch_log=str(launch_log),
                              training_log=str(args.output / 'train.log'))))
    else:
        try:
            run(args)
        except Exception:
            logging.exception('Tiny Shakespeare experiment failed')
            raise


if __name__ == '__main__':
    main()
