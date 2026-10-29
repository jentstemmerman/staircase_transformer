"""Verify edge-token graph labels, paired degrees, and split fingerprints."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from src.benchmarks import make_dataset
from src.benchmarks.graph_reachability import distances, graph_id, split_for
from src.training.trainer import dataset_digest, load_config, write_json


def check_example(dataset, example):
    c, meta = dataset.config, example['metadata']
    edges = dataset.decode_edges(example['tokens'])
    assert len(edges) == len(set(edges)) == c.n_edges
    assert graph_id(edges) == meta['graph_id']
    assert split_for(meta['graph_id']) == dataset.split
    assert meta['hops'] in c.hops
    source, target = meta['source'], meta['target']
    reachable = distances(c.n_vertices, edges, source)
    expected = meta['hops'] if example['label'] else None
    assert reachable.get(target) == expected
    assert example['tokens'].tolist() == dataset.encode(edges=dataset.decode_edges(
        example['tokens'], sort=False), source=source, target=target)
    return tuple(sum(a == vertex for a, _ in edges) for vertex in (source, target)) + tuple(
        sum(b == vertex for _, b in edges) for vertex in (source, target))


def audit_graph_data(config, augmentation_pairs=64):
    assert config['data'].get('edge_tokens'), 'Audit requires edge-token encoding'
    datasets = {s: make_dataset(config['data'], s) for s in ('train', 'validation', 'test')}
    report, identities = {'splits': {}}, {}
    training_pairs = []
    for split, dataset in datasets.items():
        pairs, counts = defaultdict(list), Counter()
        for index, example in enumerate(dataset):
            degrees = check_example(dataset, example)
            meta = example['metadata']
            pairs[(meta['graph_id'], meta['hops'], meta['ordering'])].append(
                (index, example['label'], meta['source'], degrees))
            counts[f"hops={meta['hops']},label={example['label']}"] += 1
        for pair in pairs.values():
            assert len(pair) == 2 and {item[1] for item in pair} == {0, 1}
            assert pair[0][2:] == pair[1][2:]
        if split == 'train':
            training_pairs = list(pairs.values())
        identities[split] = {e['metadata']['graph_id'] for e in dataset}
        report['splits'][split] = {
            'examples': len(dataset), 'graphs': len(identities[split]),
            'counts': dict(sorted(counts.items())), 'fingerprint': dataset_digest(dataset),
            'path_labels_verified': True, 'paired_endpoint_degrees_verified': True,
        }
    for a, b in (('train', 'validation'), ('train', 'test'), ('validation', 'test')):
        assert identities[a].isdisjoint(identities[b])
    train = datasets['train']
    for nonce in range(augmentation_pairs):
        pair = training_pairs[nonce % len(training_pairs)]
        examples = [train.sample_training(item[0], nonce) for item in pair]
        degrees = [check_example(train, example) for example in examples]
        assert degrees[0] == degrees[1]
        assert examples[0]['metadata']['source'] == examples[1]['metadata']['source']
    report.update(graph_splits_disjoint=True, augmentation_samples_checked=2 * augmentation_pairs)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    report = audit_graph_data(load_config(args.config))
    report['config'] = args.config
    write_json(Path(args.output), report)
    print(f"Graph data audit passed: {args.output}")
