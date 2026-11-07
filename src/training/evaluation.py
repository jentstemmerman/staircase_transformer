from collections import Counter, defaultdict

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.benchmarks.graph_reachability import collate
from .compilation import begin_compiled_step


@torch.no_grad()
def evaluate(model, dataset, device, batch_size=64, amp_context=None, compilation=None):
    model.eval()
    records, total_loss = [], 0.0
    groups = defaultdict(lambda: [0, 0])
    from contextlib import nullcontext
    for tokens, targets, metadata in DataLoader(dataset, batch_size=batch_size, collate_fn=collate):
        if compilation is not None:
            begin_compiled_step(compilation, device)
        tokens, targets = tokens.to(device), targets.to(device)
        with amp_context() if amp_context else nullcontext():
            logits = model(tokens)
            loss = F.cross_entropy(logits.float(), targets, reduction='sum')
        total_loss += loss.item()
        predictions = logits.argmax(-1).cpu().tolist()
        for pred, target, meta in zip(predictions, targets.cpu().tolist(), metadata):
            correct = int(pred == target)
            records.append(dict(meta, prediction=pred, label=target, correct=correct))
            groups[f'label={target}'][0] += correct
            groups[f'label={target}'][1] += 1
            for key in ('hops', 'input_length', 'order', 'queried_position', 'digits', 'ordering'):
                if key in meta:
                    group = groups[f'{key}={meta[key]}']
                    group[0] += correct
                    group[1] += 1
    by_group = {k: {'accuracy': v[0] / v[1], 'count': v[1]} for k, v in groups.items()}
    # Group predictions across equivalent orderings (including the query/label).
    problems = defaultdict(list)
    for record in records:
        identity = (record.get('graph_id', record.get('problem_id')),
                    record.get('source'), record.get('target'), record['label'])
        problems[identity].append(record['prediction'])
    repeated = [v for v in problems.values() if len(v) > 1]
    confusion = [[0] * dataset.num_classes for _ in range(dataset.num_classes)]
    for record in records:
        confusion[record['label']][record['prediction']] += 1
    return {'loss': total_loss / len(records),
            'accuracy': sum(r['correct'] for r in records) / len(records),
            'count': len(records), 'groups': by_group,
            'prediction_counts': dict(Counter(str(r['prediction']) for r in records)),
            'confusion_matrix': confusion,
            'ordering_disagreement': (sum(len(set(v)) > 1 for v in repeated) / len(repeated)
                                      if repeated else None)}, records
