from contextlib import nullcontext
import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F
import yaml

from src.benchmarks import make_dataset
from src.benchmarks.graph_reachability import collate
from src.models import ModelConfig, TransformerClassifier
from .evaluation import evaluate
from .metrics import flop_estimate, parameter_count, sequence_positions, sequence_lengths
from .sigreg import make_regularizer
from .compilation import compile_transformer_blocks, begin_compiled_step


def load_config(path):
    with open(path) as f:
        config = yaml.safe_load(f)
    for key in ('model', 'data', 'training'):
        if key not in config:
            raise ValueError(f'Missing {key} configuration')
    return config


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def runtime(settings):
    requested = settings.get('device', 'auto')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if requested == 'auto' else torch.device(requested)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('Supported devices are cpu and cuda')
    torch.set_num_threads(settings.get('cpu_threads', 2))
    if device.type == 'cuda':
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        amp_context = lambda: torch.autocast(device_type='cuda', dtype=dtype)
        scaler = torch.amp.GradScaler('cuda', enabled=dtype == torch.float16)
        precision = str(dtype).split('.')[-1]
    else:
        amp_context, scaler, precision = nullcontext, torch.amp.GradScaler('cpu', enabled=False), 'float32'
    return device, amp_context, scaler, precision


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def write_history(path, rows):
    if rows:
        with open(path, 'w', newline='') as f:
            fields = list(dict.fromkeys(key for row in rows for key in row))
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def dataset_digest(dataset):
    digest = hashlib.sha256()
    for item in dataset:
        digest.update(item['tokens'].numpy().tobytes())
        digest.update(str(item['label']).encode())
    return digest.hexdigest()


def training_examples(dataset, indices, step, batch_size, seed):
    """Shared by training and diagnostic replay; step is zero based."""
    if getattr(dataset.config, 'training_augmentation', False):
        return [dataset.sample_training(index, (seed + 1) * 1000000007 + step * batch_size + offset)
                for offset, index in enumerate(indices)]
    return [dataset[index] for index in indices]


def train(config, output, resume=None, stop_after=None, extend_to=None, stopping_rule=None,
          initialize_from=None):
    """Resume exactly, or explicitly extend a completed run at its terminal LR.

    stop_after interrupts without changing the planned budget or schedule.
    extend_to increases the total budget while retaining the original schedule
    duration, optimizer state, and sampling/RNG streams.
    stopping_rule optionally returns a reason from validation history; it stops
    after saving the current checkpoint without altering the planned schedule.
    initialize_from loads only compatible model weights for a new task stage,
    resetting optimizer, schedule, counters and RNG streams; records provenance.
    """
    if initialize_from is not None and (resume is not None or extend_to is not None):
        raise ValueError('Weight initialization cannot be combined with resume or extension')
    config = copy.deepcopy(config)
    checkpoint = torch.load(resume, map_location='cpu', weights_only=False) if resume else None
    config['model'].setdefault('shift_init',
                              checkpoint['config']['model'].get('shift_init', 'learned')
                              if checkpoint is not None else 'copy')
    config['model'].setdefault('readout',
                              checkpoint['config']['model'].get('readout', 'last')
                              if checkpoint is not None else 'last')
    config['model'].setdefault('readout_init',
                              checkpoint['config']['model'].get('readout_init', 'random')
                              if checkpoint is not None else 'random')
    if checkpoint is not None and 'shift_start_layer' in checkpoint['config']['model']:
        config['model'].setdefault('shift_start_layer',
                                  checkpoint['config']['model'].get('shift_start_layer', 0))
    if checkpoint is not None and 'retain_input_slots' in checkpoint['config']['model']:
        config['model'].setdefault('retain_input_slots', checkpoint['config']['model']['retain_input_slots'])
    t = config['training']
    regularizer_weight, regularizer = make_regularizer(t.get('regularizer'))
    if extend_to is not None:
        if checkpoint is None:
            raise ValueError('Extending training requires a completed resume checkpoint')
        previous_steps = checkpoint['config']['training'].get('steps', 1000)
        if (extend_to <= previous_steps or checkpoint['state']['step'] != previous_steps
                or t.get('steps', 1000) != previous_steps):
            raise ValueError('Extension requires a completed budget and a larger total step count')
        t['steps'] = extend_to
        t['schedule_steps'] = checkpoint['config']['training'].get('schedule_steps', previous_steps)
    if t.get('steps', 1000) < 1 or t.get('batch_size', 32) < 1 or t.get('eval_every', 100) < 1:
        raise ValueError('steps, batch_size and eval_every must be positive')
    if regularizer is not None and t.get('batch_size', 32) < regularizer.min_batch_size:
        raise ValueError(f'{type(regularizer).__name__} requires a batch size of at least '
                         f'{regularizer.min_batch_size}')
    if t.get('max_train_flops', math.inf) <= 0:
        raise ValueError('max_train_flops must be positive')
    seed = t.get('seed', 0)
    seed_everything(seed)
    device, amp_context, scaler, precision = runtime(t)
    regularizer_rng = None
    if regularizer is not None:
        regularizer = regularizer.to(device)
        regularizer_rng = torch.Generator(device=device).manual_seed(seed + 987654321)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'last.pt').exists() and resume is None:
        raise FileExistsError(f'{output} already contains a run; use --resume or a new output')
    datasets = {split: make_dataset(config['data'], split) for split in ('train', 'validation')}
    model = TransformerClassifier.from_config(ModelConfig(**config['model']), datasets['train'].vocab_size,
                                  datasets['train'].num_classes,
                                  getattr(datasets['train'], 'token_factors', None)).to(device)
    initialization = None
    if initialize_from is not None:
        source_path = Path(initialize_from)
        source = torch.load(source_path, map_location='cpu', weights_only=False)
        if ModelConfig.from_checkpoint(source['config']['model']) != model.config:
            raise ValueError('Weight initialization requires identical model configurations')
        # Hop changes preserve token/label meanings; reject encoding changes even
        # when their embedding tensors happen to have the same shape.
        source_data, target_data = (copy.deepcopy(c['data']) for c in (source['config'], config))
        for settings in (source_data, target_data):
            for key in ('hops', 'applications', 'train_size', 'validation_size', 'test_size', 'seed'):
                settings.pop(key, None)
        if source_data != target_data:
            raise ValueError('Weight initialization requires matching data encoding and task settings')
        model.load_state_dict(source['model'], strict=True)
        initialization = {'checkpoint': str(source_path.resolve()),
                          'sha256': hashlib.sha256(source_path.read_bytes()).hexdigest(),
                          'source_step': source['state']['step'],
                          'source_data': source['config']['data'],
                          'optimizer_reset': True, 'schedule_reset': True}
    if regularizer is not None and model.transformer.readout_slots.num_slots < regularizer.min_slots:
        raise ValueError(f'{type(regularizer).__name__} requires at least '
                         f'{regularizer.min_slots} readout slots')
    optimizer = torch.optim.AdamW(model.parameters(), lr=t.get('lr', 3e-4),
                                  weight_decay=t.get('weight_decay', 0.01))
    batch_size = t.get('batch_size', 32)
    cost = flop_estimate(model, batch_size, config['data'].get('sequence_length', 128))
    if regularizer is not None:
        projection_flops = (2 * batch_size * model.transformer.readout_slots.num_slots
                            * model.config.d_model * regularizer.num_projections)
        cost['regularizer_projection_forward_flops_estimate'] = projection_flops
        cost['forward_flops_estimate'] += projection_flops
        cost['train_flops_estimate'] += 3 * projection_flops
    step_flops = cost['train_flops_estimate']
    steps = t.get('steps', 1000)
    if 'max_train_flops' in t:
        steps = min(steps, int(t['max_train_flops'] // step_flops))
    if steps < 1:
        raise ValueError('Compute budget is smaller than one training step')
    if extend_to is not None and steps != extend_to:
        raise ValueError('Compute budget does not permit the requested extension')
    schedule_steps = t.get('schedule_steps', steps)
    if schedule_steps < 1:
        raise ValueError('schedule_steps must be positive')
    warmup = t.get('warmup_steps', 50)
    def schedule(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = min(1.0, (step - warmup) / max(1, schedule_steps - warmup - 1))
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    generator = torch.Generator().manual_seed(seed + 1234567)
    fingerprints = {s: dataset_digest(d) for s, d in datasets.items()}
    state = {'step': 0, 'best_validation_accuracy': -1.0, 'history': [],
             'training_seconds': 0.0, 'flops_estimate': 0, 'examples_seen': 0,
             'loss_sum': 0.0, 'loss_count': 0, 'gpu_seconds': 0.0, 'peak_vram_bytes': 0,
             'train_correct': 0, 'train_count': 0}
    if resume:
        saved_config = copy.deepcopy(checkpoint['config'])
        saved_config['model'].setdefault('shift_init', 'learned')
        saved_config['model'].setdefault('readout', 'last')
        saved_config['model'].setdefault('readout_init', 'random')
        if 'shift_start_layer' in config['model']:
            saved_config['model'].setdefault('shift_start_layer', 0)
        if 'retain_input_slots' in config['model']:
            saved_config['model'].setdefault('retain_input_slots', False)
        if extend_to is not None:
            saved_config['training']['steps'] = extend_to
            saved_config['training'].setdefault('schedule_steps', previous_steps)
        if saved_config != config or checkpoint['fingerprints'] != fingerprints:
            raise ValueError('Resume requires identical config and datasets')
        if checkpoint['precision'] != precision:
            raise ValueError('Exact resume requires the same precision/device type')
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        scaler.load_state_dict(checkpoint['scaler'])
        generator.set_state(checkpoint['sampler_rng'])
        if regularizer_rng is not None:
            regularizer_rng.set_state(checkpoint['regularizer_rng'])
        torch.set_rng_state(checkpoint['torch_rng'])
        random.setstate(checkpoint['python_rng'])
        np.random.set_state(checkpoint['numpy_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
        state = checkpoint['state']
        state.setdefault('train_correct', 0)
        state.setdefault('train_count', 0)
        # Carry the selected checkpoint when resuming into a different directory.
        best_source = Path(resume).parent / 'best.pt'
        if not (output / 'best.pt').exists() and best_source.exists():
            import shutil
            shutil.copyfile(best_source, output / 'best.pt')
    if initialization is not None:
        state['initialization'] = initialization
    if regularizer is not None:
        state.setdefault('regularizer_loss_sum', 0.0)
        state.setdefault('total_loss_sum', 0.0)
    compilation = compile_transformer_blocks(
        model, t, input_length=config['data'].get('sequence_length', 128),
        dtype={'bfloat16': torch.bfloat16, 'float16': torch.float16,
               'float32': torch.float32}[precision])
    (output / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    hardware = {'device': str(device), 'precision': precision, 'torch': torch.__version__,
                'name': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
                'parameters': parameter_count(model), 'fingerprints': fingerprints,
                'sequence_positions': sequence_positions(model, config['data'].get('sequence_length', 128)),
                'block_sequence_positions': sequence_lengths(model, config['data'].get('sequence_length', 128)),
                'retain_input_slots': model.config.retain_input_slots,
                'step_cost': cost, 'planned_steps': steps,
                'flop_method': 'dense matmul algorithmic estimate; backward=2*forward; not measured hardware FLOPs'}
    if compilation['enabled']:
        hardware['compilation'] = compilation
    if 'initialization' in state:
        hardware['initialization'] = state['initialization']
    if regularizer is not None:
        hardware['regularizer'] = t['regularizer']
        hardware['flop_method'] += '; includes regularizer projection, excludes trigonometry/reductions'
    write_json(output / 'run.json', hardware)
    augmented = getattr(datasets['train'].config, 'training_augmentation', False)
    augmentation = 'query+edge_order' if augmented else 'off'
    if augmented and config['data'].get('task') == 'function_application':
        augmentation = 'table_row_order'
    if augmented and config['data'].get('query_resampling') is not None:
        augmentation = '+'.join(name for name, key in
                                (('query', 'query_resampling'), ('edge_order', 'edge_order_shuffling'))
                                if config['data'][key]) or 'off'
    if config['data'].get('vertex_relabel_augmentation'):
        augmentation += '+vertex_relabel'
    print(f"task={config['data'].get('task', 'graph')} train={len(datasets['train'])} "
          f"validation={len(datasets['validation'])} chance={1 / datasets['train'].num_classes:.3f} "
          f"augmentation={augmentation} "
          f"shift_init={model.config.shift_init} "
          f"readout={model.config.readout} "
          f"readout_init={model.config.readout_init} "
          f"device={device} precision={precision} "
          f"compile={compilation.get('mode', 'eager')}", flush=True)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)

    def save(path):
        value = {'config': config, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                 'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(),
                 'state': state, 'fingerprints': fingerprints, 'precision': precision,
                 'sampler_rng': generator.get_state(), 'torch_rng': torch.get_rng_state(),
                 'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
                 'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None}
        if regularizer_rng is not None:
            value['regularizer_rng'] = regularizer_rng.get_state()
        temp = path.with_suffix('.tmp')
        torch.save(value, temp)
        temp.replace(path)

    limit = min(steps, stop_after) if stop_after is not None else steps
    for step in range(state['step'], limit):
        stopping_reason = None
        model.train()
        begin_compiled_step(compilation, device)
        sync(device)
        started = time.perf_counter()
        if device.type == 'cuda':
            gpu_start, gpu_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            gpu_start.record()
        indices = torch.randint(len(datasets['train']), (batch_size,), generator=generator).tolist()
        examples = training_examples(datasets['train'], indices, step, batch_size, seed)
        tokens, targets, _ = collate(examples)
        tokens, targets = tokens.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        with amp_context():
            if regularizer is None:
                logits = model(tokens)
            else:
                features = model.transformer(tokens)
                logits = model.classify(features)
            classification_loss = F.cross_entropy(logits.float(), targets)
        loss = classification_loss
        if regularizer is not None:
            regularizer_loss = regularizer(features, generator=regularizer_rng)
            loss = loss + regularizer_weight * regularizer_loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Nonfinite loss at step {step + 1}')
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), t.get('grad_clip', 1.0),
                                       error_if_nonfinite=not scaler.is_enabled())
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= previous_scale:
            scheduler.step()
        if device.type == 'cuda':
            gpu_end.record()
        sync(device)
        state['training_seconds'] += time.perf_counter() - started
        if device.type == 'cuda':
            state['gpu_seconds'] += gpu_start.elapsed_time(gpu_end) / 1000
            state['peak_vram_bytes'] = max(state['peak_vram_bytes'], torch.cuda.max_memory_allocated(device))
        state['step'] = step + 1
        state['flops_estimate'] += step_flops
        state['examples_seen'] += batch_size
        state['loss_sum'] += classification_loss.item()
        if regularizer is not None:
            state['regularizer_loss_sum'] += regularizer_loss.item()
            state['total_loss_sum'] += loss.item()
        state['loss_count'] += 1
        state['train_correct'] += (logits.detach().argmax(-1) == targets).sum().item()
        state['train_count'] += targets.numel()
        if state['step'] % t.get('eval_every', 100) == 0 or state['step'] == steps:
            metrics, _ = evaluate(model, datasets['validation'], device, batch_size, amp_context,
                                  compilation=compilation)
            improved = metrics['accuracy'] > state['best_validation_accuracy']
            state['best_validation_accuracy'] = max(state['best_validation_accuracy'], metrics['accuracy'])
            row = {'step': state['step'], 'train_loss': state['loss_sum'] / state['loss_count'],
                   'train_accuracy': state['train_correct'] / state['train_count'],
                   'validation_loss': metrics['loss'], 'validation_accuracy': metrics['accuracy'],
                   'validation_prediction_counts': json.dumps(metrics['prediction_counts'], sort_keys=True),
                   'validation_predicted_classes': len(metrics['prediction_counts']),
                   'validation_majority_prediction_fraction':
                       max(metrics['prediction_counts'].values()) / metrics['count'],
                   'lr': optimizer.param_groups[0]['lr'], 'train_flops_estimate': state['flops_estimate'],
                   'training_seconds': state['training_seconds'],
                   'gpu_seconds': state['gpu_seconds'] if device.type == 'cuda' else None,
                   'examples_per_second': state['examples_seen'] / state['training_seconds'],
                   'peak_vram_bytes': state['peak_vram_bytes'] if device.type == 'cuda' else None}
            if regularizer is not None:
                row['regularizer_loss'] = state['regularizer_loss_sum'] / state['loss_count']
                row['total_train_loss'] = state['total_loss_sum'] / state['loss_count']
                state['regularizer_loss_sum'], state['total_loss_sum'] = 0.0, 0.0
            state['history'].append(row)
            state['loss_sum'], state['loss_count'] = 0.0, 0
            state['train_correct'], state['train_count'] = 0, 0
            write_history(output / 'history.csv', state['history'])
            print(f"step={step + 1} train_loss={row['train_loss']:.4f} "
                  f"train_acc={row['train_accuracy']:.3f} val_loss={metrics['loss']:.4f} "
                  f"val_acc={metrics['accuracy']:.3f} "
                  f"best_val={state['best_validation_accuracy']:.3f}"
                  + (f" sigreg={row['regularizer_loss']:.4f} total_loss={row['total_train_loss']:.4f}"
                     if regularizer is not None else ''), flush=True)
            if improved:
                save(output / 'best.pt')
            if stopping_rule is not None:
                stopping_reason = stopping_rule(state['history'])
        if state['step'] % t.get('checkpoint_every', t.get('eval_every', 100)) == 0 or state['step'] == limit:
            save(output / 'last.pt')
        if stopping_reason is not None:
            state['stopping_reason'] = stopping_reason
            save(output / 'last.pt')
            break
    write_history(output / 'history.csv', state['history'])
    hardware.update(completed_steps=state['step'], train_flops_estimate=state['flops_estimate'],
                    training_seconds=state['training_seconds'],
                    examples_per_second=state['examples_seen'] / max(state['training_seconds'], 1e-9),
                    gpu_seconds=state.get('gpu_seconds') if device.type == 'cuda' else None,
                    peak_vram_bytes=state.get('peak_vram_bytes') if device.type == 'cuda' else None)
    write_json(output / 'run.json', hardware)
    return state


def evaluate_checkpoint(checkpoint_path, split='test', data_overrides=None, output=None):
    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    config = copy.deepcopy(checkpoint['config'])
    if data_overrides:
        config['data'].update(data_overrides)
    device, amp_context, _, precision = runtime(config['training'])
    dataset = make_dataset(config['data'], split)
    model = TransformerClassifier.from_config(ModelConfig.from_checkpoint(config['model']), dataset.vocab_size, dataset.num_classes,
                                  getattr(dataset, 'token_factors', None)).to(device)
    model.load_state_dict(checkpoint['model'])
    compilation = compile_transformer_blocks(
        model, config['training'], input_length=config['data'].get('sequence_length', 128),
        dtype={'bfloat16': torch.bfloat16, 'float16': torch.float16,
               'float32': torch.float32}[precision])
    metrics, records = evaluate(model, dataset, device, config['training'].get('batch_size', 32), amp_context,
                                compilation=compilation)
    # Validation selection does not refund the compute used to finish the run.
    consumed = checkpoint['state']
    last_path = checkpoint_path.parent / 'last.pt'
    if checkpoint_path.name == 'best.pt' and last_path.exists():
        last = torch.load(last_path, map_location='cpu', weights_only=False)
        last_config, selected_config = copy.deepcopy(last['config']), copy.deepcopy(checkpoint['config'])
        for saved_config in (last_config, selected_config):
            saved_config['model'].setdefault('shift_init', 'learned')
            saved_config['model'].setdefault('readout', 'last')
            saved_config['model'].setdefault('readout_init', 'random')
            saved_config['model'].setdefault('shift_start_layer', 0)
            saved_config['model'].setdefault('retain_input_slots', False)
        if last_config == selected_config and last['fingerprints'] == checkpoint['fingerprints']:
            consumed = last['state']
    result = {'architecture': config['model']['architecture'], 'seed': config['training'].get('seed', 0),
              'shift_init': model.config.shift_init,
              'retain_input_slots': model.config.retain_input_slots,
              'readout': model.config.readout,
              'readout_init': model.config.readout_init,
              'n_layers': model.config.n_layers, 'parameters': parameter_count(model),
              'step': consumed['step'], 'checkpoint_step': checkpoint['state']['step'],
              'train_flops_estimate': consumed['flops_estimate'],
              'checkpoint_flops_estimate': checkpoint['state']['flops_estimate'],
              'training_seconds': consumed['training_seconds'],
              'examples_per_second': consumed['examples_seen'] / max(consumed['training_seconds'], 1e-9),
              'split': split, 'dataset_fingerprint': dataset_digest(dataset), 'metrics': metrics,
              'data_overrides': data_overrides or {}}
    if compilation['enabled']:
        result['compilation'] = compilation
    output = Path(output) if output else checkpoint_path.parent / f'{split}.json'
    write_json(output, result)
    write_json(output.with_name(output.stem + '_predictions.json'), records)
    return result
