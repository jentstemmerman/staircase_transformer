"""Frozen-checkpoint evaluation separating seen inputs, new queries, and new graphs."""
from collections import Counter, defaultdict
import copy
import csv
import hashlib
from pathlib import Path
import random

import torch

from src.benchmarks import make_dataset
from src.benchmarks.graph_reachability import distances
from src.models import ModelConfig, TransformerClassifier
from src.training.evaluation import evaluate
from src.training.trainer import dataset_digest, runtime, training_examples, write_json


SET_TITLES = {
    'seen_training': 'Seen training inputs',
    'new_queries': 'New queries / same graphs',
    'unseen_graphs': 'Unseen graphs',
}


def query_key(example):
    meta = example['metadata']
    return meta['graph_id'], meta['source'], meta['target']


def input_digest(example):
    return hashlib.sha256(example['tokens'].numpy().tobytes()).hexdigest()


def replay_observations(checkpoint, training):
    """Replay inputs processed up to this checkpoint, not later last.pt steps.

    The sampler is separate from model/dropout RNG. Stream replay avoids storing
    all batches; the caller retains only query identities and reservoir anchors.
    """
    settings = checkpoint['config']['training']
    seed, batch = settings.get('seed', 0), settings.get('batch_size', 32)
    generator = torch.Generator().manual_seed(seed + 1234567)
    for step in range(checkpoint['state']['step']):
        indices = torch.randint(len(training), (batch,), generator=generator).tolist()
        for offset, example in enumerate(training_examples(training, indices, step, batch, seed)):
            yield dict(example, metadata=dict(example['metadata'], exposure_step=step + 1,
                                              exposure_batch_offset=offset))
    if not torch.equal(generator.get_state(), checkpoint['sampler_rng']):
        raise ValueError('Sampler replay does not match checkpoint RNG; training exposure cannot be verified')


class ObservationPool:
    """Memory is bounded by graphs, semantic queries, and degree strata, not steps."""
    def __init__(self, dataset, seed):
        self.dataset, self.rng = dataset, random.Random(seed)
        self.graphs, self.groups, self.queries = {}, {}, set()
        self.exposures = 0

    def add(self, example):
        meta, label = example['metadata'], example['label']
        identity = meta['graph_id']
        if identity not in self.graphs:
            edges = self.dataset.decode_edges(example['tokens'])
            n = self.dataset.config.n_vertices
            incoming, outgoing = [0] * n, [0] * n
            for a, b in edges:
                outgoing[a] += 1
                incoming[b] += 1
            self.graphs[identity] = dict(edges=edges, incoming=incoming, outgoing=outgoing, distances={})
        graph = self.graphs[identity]
        source, target = meta['source'], meta['target']
        stratum = (meta['hops'], graph['incoming'][source], graph['outgoing'][source],
                   graph['incoming'][target], graph['outgoing'][target])
        group = self.groups.setdefault((identity, stratum), {'anchors': {}, 'counts': Counter()})
        group['counts'][label] += 1
        # Reservoir sampling over actual exposures; do not pretend base dataset
        # entries were seen when training used augmentation or stopped early.
        if self.rng.randrange(group['counts'][label]) == 0:
            group['anchors'][label] = example
        self.queries.add(query_key(example))
        self.exposures += 1

    def complete_groups(self):
        return {key: group['anchors'] for key, group in self.groups.items()
                if set(group['anchors']) == {0, 1}}


def novel_pair(pool, identity, stratum, anchors, rng):
    hop, source_in, source_out, target_in, target_out = stratum
    graph = pool.graphs[identity]
    incoming, outgoing = graph['incoming'], graph['outgoing']
    candidates = []
    for source in range(pool.dataset.config.n_vertices):
        if (incoming[source], outgoing[source]) != (source_in, source_out):
            continue
        if source not in graph['distances']:
            graph['distances'][source] = distances(len(incoming), graph['edges'], source)
        reachable = graph['distances'][source]
        positives = [target for target, depth in sorted(reachable.items()) if depth == hop
                     and (incoming[target], outgoing[target]) == (target_in, target_out)
                     and (identity, source, target) not in pool.queries]
        negatives = [target for target in range(len(incoming)) if target not in reachable
                     and (incoming[target], outgoing[target]) == (target_in, target_out)
                     and (identity, source, target) not in pool.queries]
        if positives and negatives:
            candidates.append((source, positives, negatives))
    if not candidates:
        return None
    source, positives, negatives = rng.choice(candidates)
    targets = {1: rng.choice(positives), 0: rng.choice(negatives)}
    pair = {}
    for label in (0, 1):
        anchor = anchors[label]
        # Change only the query. Even for augmented checkpoints, use an exact
        # serialization observed during training for this anchor and label.
        edges = pool.dataset.decode_edges(anchor['tokens'], sort=False)
        tokens = torch.tensor(pool.dataset.encode(edges, source, targets[label]))
        query_width = 1 if pool.dataset.config.edge_tokens else 2
        if not torch.equal(tokens[:-query_width], anchor['tokens'][:-query_width]):
            raise AssertionError('Novel query changed the anchor graph serialization')
        metadata = dict(anchor['metadata'], source=source, target=targets[label], hops=hop,
                        actual_hops=hop if label else -1, order='training_anchor',
                        original_order=anchor['metadata']['order'],
                        anchor_input_digest=input_digest(anchor),
                        anchor_query=[anchor['metadata']['source'], anchor['metadata']['target']])
        # These describe the anchor, not an exposure of the new query.
        metadata['anchor_exposure_step'] = metadata.pop('exposure_step', None)
        metadata['anchor_exposure_batch_offset'] = metadata.pop('exposure_batch_offset', None)
        metadata.pop('augmented', None)
        pair[label] = {'tokens': tokens, 'label': label, 'metadata': metadata}
    return pair


def match_groups(training_groups, heldout_groups, max_pairs, rng):
    """Match hop and source/target degrees, with one pair per distinct graph."""
    left, right = defaultdict(list), defaultdict(list)
    for (identity, stratum), entry in sorted(training_groups.items()):
        left[stratum].append((identity, entry))
    for (identity, stratum), entry in sorted(heldout_groups.items()):
        right[stratum].append((identity, entry))
    for items in list(left.values()) + list(right.values()):
        rng.shuffle(items)
    strata = sorted(left.keys() & right.keys())
    selected, used_left, used_right = [], set(), set()
    while len(selected) < max_pairs:
        progressed = False
        for stratum in strata:
            for items, used in ((left[stratum], used_left), (right[stratum], used_right)):
                while items and items[-1][0] in used:
                    items.pop()
            if not left[stratum] or not right[stratum]:
                continue
            left_id, train_entry = left[stratum].pop()
            right_id, heldout_entry = right[stratum].pop()
            selected.append((train_entry, heldout_entry))
            used_left.add(left_id)
            used_right.add(right_id)
            progressed = True
            if len(selected) == max_pairs:
                break
        if not progressed:
            break
    return selected


def make_diagnostic_sets(training, heldout, observations, max_examples=128, seed=424242):
    if max_examples < 2 or max_examples % 2:
        raise ValueError('max_examples must be a positive even number, at least 2')
    observed, unseen = ObservationPool(training, seed), ObservationPool(heldout, seed + 1)
    for example in observations:
        observed.add(example)
    for example in heldout:
        unseen.add(example)
    complete = observed.complete_groups()
    rng = random.Random(seed + 2)
    novel = {}
    for (identity, stratum), anchors in sorted(complete.items()):
        fresh = novel_pair(observed, identity, stratum, anchors, rng)
        if fresh is not None:
            novel[(identity, stratum)] = (anchors, fresh)
    matched = match_groups(novel, unseen.complete_groups(), max_examples // 2, rng)
    has_novel = bool(matched)
    if not has_novel:
        # Preserve useful seen-vs-unseen evaluation if balanced novel queries
        # have been exhausted. Never relabel seen queries as "new" to fill it.
        fallback = {key: (anchors, None) for key, anchors in complete.items()}
        matched = match_groups(fallback, unseen.complete_groups(), max_examples // 2, rng)
    sets = {name: [] for name in SET_TITLES}
    for (anchors, fresh), heldout_pair in matched:
        for label in (0, 1):
            sets['seen_training'].append(anchors[label])
            sets['unseen_graphs'].append(heldout_pair[label])
            if fresh is not None:
                sets['new_queries'].append(fresh[label])
    graph_ids = {name: {x['metadata']['graph_id'] for x in examples} for name, examples in sets.items()}
    configured_graphs = {x['metadata']['graph_id'] for x in training}
    novel_overlap = sum(query_key(x) in observed.queries for x in sets['new_queries'])
    graph_overlap = len(graph_ids['unseen_graphs'] & configured_graphs)
    if novel_overlap or graph_overlap:
        raise AssertionError('Diagnostic query/graph leakage')
    audit = {
        'processed_training_examples': observed.exposures,
        'observed_training_graphs': len(observed.graphs),
        'observed_semantic_queries': len(observed.queries),
        'configured_training_graphs': len(configured_graphs),
        'requested_max_examples_per_set': max_examples,
        'matched_examples': len(sets['seen_training']),
        'matching_fields': ['hops', 'source_in_degree', 'source_out_degree',
                            'target_in_degree', 'target_out_degree', 'label'],
        'new_query_overlap_with_all_observed_queries': novel_overlap,
        'unseen_graph_overlap_with_configured_training_graphs': graph_overlap,
        'seen_and_new_graphs_identical': graph_ids['seen_training'] == graph_ids['new_queries'] if has_novel else None,
        'new_query_status': 'ok' if has_novel else 'unavailable_no_matched_balanced_unseen_query_pairs',
        'same_graph_edge_order': 'unchanged from the corresponding observed training anchor',
        'novelty_scope': 'graph/source/target across all processed batches and edge orderings, up to checkpoint step',
        'training_exposure_note': 'reconstructed actual inputs; not the entire configured base training pool',
    }
    return sets, audit


class ExampleDataset:
    num_classes = 2

    def __init__(self, examples):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


def plot_diagnostic(result, output):
    import os
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/sct-matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4))
    for index, (name, entry) in enumerate(result['sets'].items()):
        if entry['metrics'] is None:
            ax.text(index, 0.05, 'Unavailable', ha='center', color='gray')
        else:
            value = entry['metrics']['accuracy']
            ax.bar(index, value, width=0.55)
            ax.text(index, min(value + 0.025, 1.06), f'{value:.1%}\nN={entry["count"]}', ha='center')
    ax.axhline(0.5, color='gray', linestyle='--', label='Chance (balanced labels)')
    ax.set_xticks(range(3), ['Seen training\ninputs', 'Same graphs\nnew queries',
                            f'Unseen graphs\n({result["heldout_split"]})'])
    ax.set(ylim=(0, 1.15), ylabel='Accuracy',
           title=f'{result["architecture"]}, checkpoint step {result["checkpoint_step"]}')
    ax.legend(loc='upper left', fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def diagnose_checkpoint(checkpoint_path, output=None, max_examples=128, seed=424242,
                        heldout_split='test', device_override=None):
    if heldout_split not in ('validation', 'test'):
        raise ValueError('heldout_split must be validation or test')
    if max_examples < 2 or max_examples % 2:
        raise ValueError('max_examples must be even and at least 2')
    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    config = copy.deepcopy(checkpoint['config'])
    if config['data'].get('task', 'graph') != 'graph':
        raise ValueError('Three-way query/graph diagnostics currently support the graph benchmark only')
    if checkpoint['state']['step'] < 1:
        raise ValueError('Checkpoint has no processed training batches')
    training, heldout = (make_dataset(config['data'], split) for split in ('train', heldout_split))
    fingerprint = dataset_digest(training)
    if fingerprint != checkpoint.get('fingerprints', {}).get('train'):
        raise ValueError('Training dataset fingerprint mismatch; cannot reconstruct checkpoint exposure')
    print(f'Replaying {checkpoint["state"]["step"]} training batches for {checkpoint_path}', flush=True)
    sets, audit = make_diagnostic_sets(training, heldout, replay_observations(checkpoint, training), max_examples, seed)
    audit.update(training_fingerprint_verified=True, sampler_rng_verified=True)
    if device_override is not None:
        config['training']['device'] = device_override
    device, amp_context, _, precision = runtime(config['training'])
    model = TransformerClassifier.from_config(ModelConfig.from_checkpoint(config['model']), training.vocab_size, training.num_classes,
                                  training.token_factors).to(device)
    model.load_state_dict(checkpoint['model'])
    result = {'schema_version': 1, 'checkpoint': str(checkpoint_path.resolve()),
              'checkpoint_step': checkpoint['state']['step'], 'architecture': model.config.architecture,
              'shift_init': model.config.shift_init,
              'readout': model.config.readout,
              'readout_init': model.config.readout_init,
              'training_seed': config['training'].get('seed', 0), 'diagnostic_seed': seed,
              'heldout_split': heldout_split, 'device': str(device), 'precision': precision,
              'training_augmentation': training.config.training_augmentation,
              'training_dataset_fingerprint': fingerprint, 'audit': audit, 'sets': {}}
    path_tag = hashlib.sha256(str(checkpoint_path.resolve()).encode()).hexdigest()[:6]
    root = Path(output) if output else checkpoint_path.parent / 'diagnostics'
    directory = root / f'{checkpoint_path.parent.name}_{checkpoint_path.stem}_step{result["checkpoint_step"]}_seed{seed}_{path_tag}'
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    print(f'\n{model.config.architecture}, step {result["checkpoint_step"]}, frozen weights ({precision})')
    print(f'{"Set":<29} {"N":>6} {"Accuracy":>9} {"Loss":>8}  Predicted 0/1')
    for name, examples in sets.items():
        labels = dict(Counter(str(x['label']) for x in examples))
        metrics, predictions = (evaluate(model, ExampleDataset(examples), device,
                                         config['training'].get('batch_size', 32), amp_context)
                                if examples else (None, []))
        entry = {'status': 'ok' if examples else ('unavailable_no_matched_balanced_unseen_query_pairs'
                                                 if name == 'new_queries' else 'unavailable_no_matched_pairs'),
                 'count': len(examples), 'graph_count': len({x['metadata']['graph_id'] for x in examples}),
                 'class_counts': labels, 'fingerprint': dataset_digest(examples), 'metrics': metrics}
        result['sets'][name] = entry
        counts = metrics['prediction_counts'] if metrics else {}
        accuracy = f'{metrics["accuracy"]:.1%}' if metrics else 'N/A'
        loss = f'{metrics["loss"]:.4f}' if metrics else 'N/A'
        print(f'{SET_TITLES[name]:<29} {len(examples):>6} {accuracy:>9} {loss:>8}  '
              f'{counts.get("0", 0)}/{counts.get("1", 0)}')
        rows.append({'set': name, 'status': entry['status'], 'count': len(examples),
                     'graph_count': entry['graph_count'], 'accuracy': metrics['accuracy'] if metrics else None,
                     'loss': metrics['loss'] if metrics else None,
                     'labels_0': labels.get('0', 0), 'labels_1': labels.get('1', 0),
                     'predictions_0': counts.get('0', 0), 'predictions_1': counts.get('1', 0)})
        write_json(directory / f'{name}_predictions.json', predictions)
    write_json(directory / 'summary.json', result)
    with (directory / 'summary.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_diagnostic(result, directory / 'accuracy.png')
    print(f'Audit: novel-query overlap={audit["new_query_overlap_with_all_observed_queries"]}; '
          f'held-out/training graph overlap={audit["unseen_graph_overlap_with_configured_training_graphs"]}')
    if not sets['new_queries']:
        print('New-query comparison unavailable: no balanced novel-query pairs match the held-out strata.')
    if audit['matched_examples'] < max_examples:
        print(f'Coverage: matched {audit["matched_examples"]} of up to {max_examples} requested examples per set.')
    print(f'Results: {directory / "summary.json"}', flush=True)
    return result
