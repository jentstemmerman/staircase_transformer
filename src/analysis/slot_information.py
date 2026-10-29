"""Inspect slot features, exact linear contributions, and frozen-head ablations."""

import argparse
import copy
import hashlib
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.benchmarks import make_dataset
from src.benchmarks.graph_reachability import collate
from src.models import ModelConfig, TransformerClassifier
from src.training.trainer import runtime, write_json


def metrics(logits, labels, reference=None):
    predictions = logits.argmax(-1)
    result = {'accuracy': (predictions == labels).float().mean().item(),
              'loss': F.cross_entropy(logits.float(), labels).item()}
    if reference is not None:
        result['prediction_change_rate'] = (predictions != reference.argmax(-1)).float().mean().item()
        result['logit_change_rms'] = (logits - reference).square().mean().sqrt().item()
    return result


def feature_statistics(features):
    """Describe numerical diversity; these are not mutual-information estimates."""
    normalized = F.normalize(features, dim=-1)
    cosine = torch.einsum('bsd,btd->st', normalized, normalized) / features.shape[0]
    distance = (features[:, :, None] - features[:, None, :]).square().mean(dim=(0, 3)).sqrt()
    centered = features - features.mean(dim=0, keepdim=True)
    # Cosine between flattened, dataset-centered feature matrices for each slot.
    centered = F.normalize(centered.permute(1, 0, 2).flatten(1), dim=-1)
    return {'mean_feature_cosine': cosine.tolist(), 'feature_pair_rms_difference': distance.tolist(),
            'dataset_centered_feature_cosine': (centered @ centered.T).tolist()}


@torch.no_grad()
def analyze_features(features, labels, weight, bias, score=None, shuffle_repeats=10):
    """features: [examples, slots, width], in the classifier's actual input order.

    Contributions use FP32 arithmetic. score optionally preserves the original
    device/AMP/batching for ablations. Dropping means zeroing a normalized slot
    immediately before the classifier, without changing transformer computation.
    """
    features, weight, bias = features.float(), weight.float(), bias.float()
    count, slots, width = features.shape
    if score is None:
        score = lambda x: F.linear(x.flatten(1), weight, bias)
    baseline = score(features)
    contributions = torch.einsum('bsd,csd->bsc', features, weight.reshape(-1, slots, width))
    reconstruction = contributions.sum(dim=1) + bias
    centered_weights = weight - weight.mean(dim=0, keepdim=True)
    result = {'examples': count, 'slots': slots, 'feature_width': width,
              'baseline': metrics(baseline, labels), **feature_statistics(features),
              'head_weight_l2_per_slot': weight.reshape(-1, slots, width).square().sum(dim=(0, 2)).sqrt().tolist(),
              'class_centered_head_weight_l2_per_slot': centered_weights.reshape(-1, slots, width).square().sum(dim=(0, 2)).sqrt().tolist(),
              'fp32_decomposition_vs_runtime_logits_max_abs': (reconstruction - baseline).abs().max().item(),
              'fp32_decomposition_prediction_changes': int((reconstruction.argmax(-1) != baseline.argmax(-1)).sum()),
              'ablations': {}}
    if weight.shape[0] == 2:
        margin = contributions[..., 1] - contributions[..., 0]
        signed = margin * (labels.float() * 2 - 1)[:, None]
        correlation = torch.corrcoef(margin.T)
        result['binary_decision'] = {
            'definition': 'margin = logit(class 1) - logit(class 0); bias counted once',
            'bias_margin': (bias[1] - bias[0]).item(),
            'slot_margin_rms': margin.square().mean(dim=0).sqrt().tolist(),
            'slot_label_signed_margin_mean': signed.mean(dim=0).tolist(),
            'slot_margin_correlation': [[v if torch.isfinite(torch.tensor(v)) else None for v in row]
                                        for row in correlation.tolist()]}
    for slot in range(slots):
        dropped = features.clone()
        dropped[:, slot] = 0
        only = torch.zeros_like(features)
        only[:, slot] = features[:, slot]
        replaced = features.clone()
        replaced[:, slot] = features[:, -1]
        for name, changed in (('drop', dropped), ('only', only), ('replace_with_last', replaced)):
            result['ablations'][f'{name}_{slot + 1}'] = metrics(score(changed), labels, baseline)
        generator = torch.Generator().manual_seed(424242)
        shuffled_metrics = []
        for _ in range(shuffle_repeats):
            shuffled = features.clone()
            shuffled[:, slot] = features[torch.randperm(count, generator=generator), slot]
            shuffled_metrics.append(metrics(score(shuffled), labels, baseline))
        result['ablations'][f'shuffle_{slot + 1}'] = {
            key: sum(row[key] for row in shuffled_metrics) / shuffle_repeats
            for key in shuffled_metrics[0]}
    result['ablations']['all_replaced_with_last'] = metrics(
        score(features[:, -1:].expand_as(features)), labels, baseline)
    return result


@torch.no_grad()
def inspect_checkpoint(path, output, split='test', device_override=None):
    path = Path(path)
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    config = copy.deepcopy(checkpoint['config'])
    if config['model'].get('readout', 'last') != 'concat':
        raise ValueError('Slot analysis requires a concatenation checkpoint')
    if device_override is not None:
        config['training']['device'] = device_override
    device, amp, _, precision = runtime(config['training'])
    dataset = make_dataset(config['data'], split)
    model = TransformerClassifier.from_config(ModelConfig.from_checkpoint(config['model']), dataset.vocab_size,
                                  dataset.num_classes, getattr(dataset, 'token_factors', None)).to(device).eval()
    model.load_state_dict(checkpoint['model'])
    features, targets, original = [], [], []
    slots, width = model.transformer.readout_slots.num_slots, model.config.d_model
    def capture(module, args):
        features.append(args[0].detach().reshape(-1, slots, width).float().cpu())
    hook = model.classifier.register_forward_pre_hook(capture)
    batch_size = config['training'].get('batch_size', 32)
    try:
        for tokens, labels, _ in DataLoader(dataset, batch_size=batch_size, collate_fn=collate):
            with amp():
                original.append(model(tokens.to(device)).float().cpu())
            targets.append(labels)
    finally:
        hook.remove()
    features, labels, original = torch.cat(features), torch.cat(targets), torch.cat(original)
    def score(changed):
        predictions = []
        for batch in changed.split(batch_size):
            with amp():
                predictions.append(model.classifier(batch.flatten(1).to(device)).float().cpu())
        return torch.cat(predictions)
    result = analyze_features(features, labels, model.classifier.weight.cpu(), model.classifier.bias.cpu(), score)
    # Tensor.cpu() above returns a copy; the model stays on its evaluation device.
    result.update(checkpoint=str(path.resolve()), checkpoint_step=checkpoint['state']['step'],
                  split=split, device=str(device), precision=precision,
                  initial_capture_replay_logits_max_abs=(score(features) - original).abs().max().item(),
                  interpretation='Ablations alter head inputs with a frozen transformer/head. They measure reliance, not unique information or retrained capacity.')
    result['checkpoint_unchanged'] = hashlib.sha256(path.read_bytes()).hexdigest() == before
    output = Path(output) / f'{path.parent.name}_{path.stem}'
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'summary.json', result)
    print(f"{path.parent.name}/{path.stem}, step {result['checkpoint_step']}, baseline {result['baseline']['accuracy']:.3f}", flush=True)
    for key in ('head_weight_l2_per_slot', 'mean_feature_cosine'):
        print(f'  {key}: {result[key]}', flush=True)
    for key, row in result['ablations'].items():
        print(f"  {key}: accuracy={row['accuracy']:.3f} loss={row['loss']:.4f} flips={row['prediction_change_rate']:.3f}", flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', nargs='+', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--split', choices=['validation', 'test'], default='test')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'])
    args = parser.parse_args()
    for checkpoint in args.checkpoint:
        inspect_checkpoint(checkpoint, args.output, args.split, args.device)
