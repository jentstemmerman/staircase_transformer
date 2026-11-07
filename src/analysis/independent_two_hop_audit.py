"""Audit two-hop labels from raw model tokens without generator graph helpers."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch

from src.benchmarks import make_dataset
from src.training.trainer import load_config, write_json


def solve(tokens, vertices, edge_count):
    """Decode the wire format independently and solve by a set intersection."""
    values = tokens.tolist()
    if (len(values) != edge_count + 2 or values[-2] != 1 or
            any(not 2 <= value < 2 + vertices ** 2 for value in values[:-2] + values[-1:])):
        raise ValueError('Invalid edge/query serialization')
    edges = [divmod(value - 2, vertices) for value in values[:-2]]
    source, target = divmod(values[-1] - 2, vertices)
    if len(set(edges)) != edge_count or any(a == b for a, b in edges):
        raise ValueError('Duplicate edge or self-loop')
    outgoing = {b for a, b in edges if a == source}
    incoming = {a for a, b in edges if b == target}
    witnesses = sorted(outgoing & incoming)
    prediction = int(bool(witnesses) and (source, target) not in edges and source != target)
    # Separate independent frontier search checks reachability and actual distance.
    reached, frontier, distance = {source}, {source}, 0
    while target not in reached and frontier:
        frontier = {b for a, b in edges if a in frontier} - reached
        reached |= frontier
        distance += 1
    distance = distance if target in reached else None
    if prediction != int(distance == 2):
        raise ValueError('Independent intersection and frontier solvers disagree')
    key = bytes(sorted(values[:-2]) + [source, target])
    graph = bytes(sorted(values[:-2]))
    return dict(prediction=prediction, distance=distance, source=source, target=target,
                edges=edges, witnesses=witnesses, key=key, graph=graph)


def run(config, output, reference=None, augmentation_stride=64):
    data = config['data']
    if (not data['edge_tokens'] or data['hops'] != [2] or data.get('query_tag') or
            data['sequence_length'] != data['n_edges'] + 2 or data['n_vertices'] > 15):
        raise ValueError('Audit supports the current unpadded, untagged two-hop edge-token task')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    semantic_labels, graph_sets, report = {}, {}, dict(splits={})
    counts = Counter()
    examples = {}

    def inspect(example, split):
        decoded = solve(example['tokens'], data['n_vertices'], data['n_edges'])
        meta, label = example['metadata'], example['label']
        counts['checked'] += 1
        counts['oracle_errors'] += decoded['prediction'] != label
        counts['query_metadata_errors'] += (decoded['source'], decoded['target']) != (meta['source'], meta['target'])
        counts['distance_metadata_errors'] += decoded['distance'] != meta['actual_hops']
        counts['invalid_negative_or_direct_edge'] += (decoded['distance'] is None or
                                                      decoded['distance'] < 2)
        key = decoded['key']
        if key in semantic_labels:
            counts['repeated_semantic_inputs'] += 1
            counts['conflicting_labels'] += semantic_labels[key] != label
        else:
            semantic_labels[key] = label
        if label not in examples:
            examples[label] = dict(source=decoded['source'], target=decoded['target'],
                                   edges=decoded['edges'], label=label,
                                   actual_distance=decoded['distance'], two_hop_witnesses=decoded['witnesses'])
        graph_sets.setdefault(split, set()).add(decoded['graph'])
        return decoded

    datasets = {}
    for split in ('train', 'validation'):
        print(f'Generating {split}', flush=True)
        dataset = make_dataset(data, split)
        datasets[split] = dataset
        fingerprint, labels, distances = hashlib.sha256(), Counter(), Counter()
        previous = None
        for index, example in enumerate(dataset):
            decoded = inspect(example, split)
            labels[str(example['label'])] += 1
            distances[f"label={example['label']},distance={decoded['distance']}"] += 1
            fingerprint.update(example['tokens'].numpy().tobytes())
            fingerprint.update(str(example['label']).encode())
            if index % 2 == 0:
                previous = (example, decoded)
            else:
                a, b = previous
                assert b['graph'] == decoded['graph'] and b['source'] == decoded['source']
                assert {a['label'], example['label']} == {0, 1}
                assert b['edges'] == decoded['edges']
                edges = decoded['edges']
                def degrees(target):
                    return (sum(x == target for x, y in edges), sum(y == target for x, y in edges))
                assert degrees(b['target']) == degrees(decoded['target'])
            if (index + 1) % 50000 == 0:
                print(f'Audited {split}: {index + 1}', flush=True)
        assert labels['0'] == labels['1']
        report['splits'][split] = dict(examples=len(dataset), labels=dict(labels),
                                       distance_counts=dict(distances), fingerprint=fingerprint.hexdigest())
    assert graph_sets['train'].isdisjoint(graph_sets['validation'])
    report['train_validation_graphs_disjoint'] = True
    if reference:
        audited = json.loads(Path(reference).read_text())['splits']
        assert all(report['splits'][s]['fingerprint'] == audited[s]['fingerprint'] for s in report['splits'])
        report['fingerprints_match_training_artifacts'] = True
    # Replay the actual trainer's isolated index RNG and nonce construction.
    seed = config['training']['seed']
    generator = torch.Generator().manual_seed(seed + 1234567)
    batch, steps = config['training']['batch_size'], config['training']['steps']
    augmented = Counter()
    for step in range(steps):
        indices = torch.randint(len(datasets['train']), (batch,), generator=generator).tolist()
        if step % augmentation_stride:
            continue
        for offset, index in enumerate(indices):
            nonce = (seed + 1) * 1000000007 + step * batch + offset
            example = datasets['train'].sample_training(index, nonce)
            decoded = inspect(example, 'train')
            assert decoded['graph'] in graph_sets['train']
            augmented[str(example['label'])] += 1
    report.update(augmentation_samples=sum(augmented.values()), augmented_labels=dict(augmented),
                  augmentation_step_stride=augmentation_stride, counts=dict(counts),
                  examples=examples, oracle='Set intersection from raw edge/query tokens; independent frontier cross-check',
                  test_inference=False)
    bad = [key for key in ('oracle_errors', 'query_metadata_errors', 'distance_metadata_errors',
                           'invalid_negative_or_direct_edge', 'conflicting_labels') if counts[key]]
    report['passed'] = not bad
    write_json(output / 'audit.json', report)
    lines = ['# Independent two-hop data audit', '',
             f"Raw-input oracle checks: {counts['checked']:,}. Oracle label errors: {counts['oracle_errors']}. "
             f"Conflicting semantic labels: {counts['conflicting_labels']}.", '',
             f"Fixed train examples: {len(datasets['train']):,}; validation: {len(datasets['validation']):,}; "
             f"actual-stream augmented samples: {sum(augmented.values()):,}.", '',
             'Decoder reads source/target from the final token and edges from preceding tokens. '
             'It does not use generator decoding, graph-distance, encoding or label helpers. '
             'A deterministic set-intersection two-hop oracle and a separate frontier solver agree. '
             'Metadata is checked against decoded inputs, not used to answer the query. '
             'Semantic keys ignore edge ordering, detecting conflicting labels across permutations.', '',
             'Train/validation graph sets are disjoint; paired base labels balance and target '
             'degrees match. Dataset fingerprints match archived training artifacts when supplied. '
             'No neural training or held-out test inference was performed.', '',
             'This verifies labels and information availability. It does not prove the neural '
             'representation, optimizer or sampling distribution is suitable for learning. '
             'Only a sampled subset of augmented presentations is checked, not every possible query.', '',
             f"Passed: {report['passed']}. Failures: {bad}."]
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    if bad:
        raise ValueError(f'Data audit failures: {bad}')
    print(json.dumps(dict(passed=True, checked=counts['checked'], augmentation_samples=sum(augmented.values()))), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--reference')
    parser.add_argument('--augmentation-stride', type=int, default=64)
    args = parser.parse_args()
    run(load_config(args.config), args.output, args.reference, args.augmentation_stride)
