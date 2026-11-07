"""Degree-matched paired reachability with controlled or random directed graphs.

Each graph contributes both labels with identical source and target degrees.
Graph hash partitioning prevents overlap between dataset splits. The default
paired_components family is restricted; family=random samples general graphs.
"""
from collections import deque
from dataclasses import dataclass
import hashlib
import json
import random

import torch
from torch.utils.data import Dataset


def graph_id(edges):
    return hashlib.sha256(json.dumps(sorted(edges)).encode()).hexdigest()


def split_for(identity):
    bucket = int(identity[:8], 16) % 10
    return 'train' if bucket < 8 else ('validation' if bucket == 8 else 'test')


def distances(n, edges, source):
    adjacency = [[] for _ in range(n)]
    for a, b in edges:
        adjacency[a].append(b)
    result = {source: 0}
    queue = deque([source])
    while queue:
        a = queue.popleft()
        for b in adjacency[a]:
            if b not in result:
                result[b] = result[a] + 1
                queue.append(b)
    return result


@dataclass
class GraphConfig:
    family: str = 'paired_components'
    negative_mode: str = 'unreachable'
    seed: int = 1729
    train_size: int = 2048
    validation_size: int = 512
    test_size: int = 512
    n_vertices: int = 32
    n_edges: int = 32
    hops: tuple = (1, 2, 4, 6, 8, 10, 12)
    sequence_length: int = 128
    order: str = 'random'
    orderings: int = 1
    training_augmentation: bool = False
    query_resampling: bool | None = None
    edge_order_shuffling: bool | None = None
    edge_markers: bool = False
    typed_vertices: bool = False
    edge_tokens: bool = False
    query_tag: bool = False
    max_generation_attempts: int | None = None


def matched_negative_targets(config, reachable, target, indegree, outdegree, hop):
    """Degree-matched negatives, optionally reachable at a wrong shortest distance.

    For multi-hop tasks both labels exclude direct edges, preventing direct-edge
    presence from distinguishing them. This is shortest distance, not length-k walks.
    """
    def eligible(vertex):
        if config.negative_mode == 'unreachable':
            return vertex not in reachable
        distance = reachable.get(vertex)
        return (distance is not None and distance > 0 and distance != hop
                and (hop == 1 or distance > 1))
    return [v for v in range(config.n_vertices) if eligible(v)
            and indegree[v] == indegree[target] and outdegree[v] == outdegree[target]]


class GraphReachability(Dataset):
    num_classes = 2

    def __init__(self, config, split='train'):
        self.config, self.split = config, split
        c = config
        if split not in ('train', 'validation', 'test'):
            raise ValueError('Unknown split')
        if c.family not in ('paired_components', 'random'):
            raise ValueError('family must be paired_components or random')
        if c.negative_mode not in ('unreachable', 'reachable_wrong_hop'):
            raise ValueError('Unknown negative_mode')
        if c.negative_mode == 'reachable_wrong_hop' and c.family != 'random':
            raise ValueError('reachable_wrong_hop requires family=random')
        if c.negative_mode == 'reachable_wrong_hop' and len(c.hops) != 1:
            raise ValueError('Wrong-hop tasks require one fixed query distance per dataset')
        if c.n_vertices < 4:
            raise ValueError('n_vertices must be at least 4')
        m = c.n_vertices // 2
        if c.family == 'paired_components':
            if c.n_vertices % 2 or c.n_edges % 2 or not c.n_vertices <= c.n_edges <= 2 * m * (m - 1):
                raise ValueError('Paired components require even vertex/edge counts, n_vertices <= n_edges <= 2*m*(m-1)')
        elif not 1 <= c.n_edges <= c.n_vertices * (c.n_vertices - 1):
            raise ValueError('Invalid edge count')
        max_hop = m - 1 if c.family == 'paired_components' else c.n_vertices - 1
        if not c.hops or min(c.hops) < 1 or max(c.hops) > max_hop:
            raise ValueError('Requested hops exceed graph family limits')
        if c.edge_tokens and (c.edge_markers or c.typed_vertices):
            raise ValueError('edge_tokens is a separate encoding from edge_markers/typed_vertices')
        if c.query_tag and not c.edge_tokens:
            raise ValueError('query_tag requires edge_tokens')
        required_length = c.n_edges + 2 if c.edge_tokens else (3 if c.edge_markers else 2) * c.n_edges + 3
        if c.sequence_length < required_length:
            raise ValueError('sequence_length must fit all edges and the query')
        if c.order not in ('random', 'path_first', 'path_last', 'reverse_path'):
            raise ValueError('Unknown edge ordering')
        controls = (c.query_resampling, c.edge_order_shuffling)
        if any(value is not None and type(value) is not bool for value in controls):
            raise ValueError('Augmentation controls must be bool or None')
        if any(value is not None for value in controls):
            if any(value is None for value in controls):
                raise ValueError('Set both augmentation controls explicitly')
            if not c.training_augmentation or c.order != 'random':
                raise ValueError('Explicit augmentation controls require training_augmentation and random order')
        size = getattr(c, split + '_size')
        if size < 2 or size % 2 or c.orderings < 1:
            raise ValueError('Split sizes must be positive even numbers, orderings >= 1')
        attempt_limit = c.max_generation_attempts
        if attempt_limit is None:
            attempt_limit = max(10000, size * 1000)
        if attempt_limit < 1:
            raise ValueError('max_generation_attempts must be positive')
        # PAD=0, QUERY=1; optional EDGE=2, then vertex IDs.
        self.vertex_offset = 3 if c.edge_markers else 2
        self.vocab_size = c.n_vertices * (2 if c.typed_vertices else 1) + self.vertex_offset
        self.token_factors = None
        if c.edge_tokens:
            self.vocab_size = c.n_vertices ** 2 + 2
            self.token_factors = [(0, 0), (1, 0)]
            self.token_factors += [(a + 2, b + 1) for a in range(c.n_vertices) for b in range(c.n_vertices)]
            if c.query_tag:
                self.vocab_size += c.n_vertices ** 2
                self.token_factors = [(0, 0, 0), (1, 0, 0)]
                self.token_factors += [(a + 2, b + 1, kind) for kind in (1, 2)
                                       for a in range(c.n_vertices) for b in range(c.n_vertices)]
        elif c.typed_vertices:
            # Both endpoint roles share node identity, plus a source/destination
            # field embedding. These are semantic roles, not absolute positions.
            self.token_factors = [(v, 0) for v in range(self.vertex_offset)]
            self.token_factors += [(v + self.vertex_offset, 1) for v in range(c.n_vertices)]
            self.token_factors += [(v + self.vertex_offset, 2) for v in range(c.n_vertices)]
        self.examples = []
        self._query_cache = {}
        rng = random.Random(c.seed + {'train': 0, 'validation': 1000003, 'test': 2000003}[split])
        seen = set()
        attempts = 0
        while len(self.examples) < size * c.orderings:
            attempts += 1
            if attempts > attempt_limit:
                raise ValueError(f'Cannot generate requested unique graphs/hops: '
                                 f'{len(self.examples)}/{size * c.orderings} examples after '
                                 f'{attempt_limit} attempts in {split}')
            hop = c.hops[(len(self.examples) // (2 * c.orderings)) % len(c.hops)]
            if c.family == 'paired_components':
                template = [(i, (i + 1) % m) for i in range(m)]
                candidates = [(a, b) for a in range(m) for b in range(m)
                              if a != b and (a, b) not in template]
                template += rng.sample(candidates, c.n_edges // 2 - m)
                source = rng.randrange(m)
                reachable = distances(m, template, source)
            else:
                template = rng.sample([(a, b) for a in range(c.n_vertices)
                                       for b in range(c.n_vertices) if a != b], c.n_edges)
                source = rng.randrange(c.n_vertices)
                reachable = distances(c.n_vertices, template, source)
            targets = [t for t, d in reachable.items() if d == hop]
            if not targets:
                continue
            target = rng.choice(targets)
            if c.family == 'random':
                indegree = [0] * c.n_vertices
                outdegree = [0] * c.n_vertices
                for a, b in template:
                    outdegree[a] += 1
                    indegree[b] += 1
                negative_targets = matched_negative_targets(c, reachable, target,
                                                           indegree, outdegree, hop)
                if not negative_targets:
                    continue
                negative = rng.choice(negative_targets)
            else:
                negative = target + m
            labels = list(range(c.n_vertices))
            rng.shuffle(labels)
            offsets = (0, m) if c.family == 'paired_components' else (0,)
            edges = [(labels[a + offset], labels[b + offset])
                     for offset in offsets for a, b in template]
            identity = graph_id(edges)
            if split_for(identity) != split or identity in seen:
                continue
            seen.add(identity)
            # A shortest path is used only for controlled order interventions.
            path, current = [], target
            while current != source:
                parent = next(a for a, b in template
                              if b == current and reachable.get(a) == reachable[current] - 1)
                path.append((labels[parent], labels[current]))
                current = parent
            path.reverse()
            for ordering in range(c.orderings):
                arranged = list(edges)
                rng.shuffle(arranged)
                irrelevant = [e for e in arranged if e not in path]
                if c.order == 'path_first':
                    arranged = path + irrelevant
                elif c.order == 'path_last':
                    arranged = irrelevant + path
                elif c.order == 'reverse_path':
                    arranged = irrelevant + list(reversed(path))
                pair = []
                for answer in (0, 1):
                    goal = labels[target if answer else negative]
                    tokens = self.encode(arranged, labels[source], goal)
                    pair.append({'tokens': torch.tensor(tokens), 'label': answer,
                                 'metadata': {'graph_id': identity, 'hops': hop,
                                              'actual_hops': hop if answer else reachable.get(negative, -1),
                                              'input_length': c.sequence_length,
                                              'order': c.order, 'ordering': ordering,
                                              'n_edges': len(edges), 'source': labels[source],
                                              'target': goal}})
                rng.shuffle(pair)
                self.examples.extend(pair)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]

    def encode(self, edges, source, target):
        if self.config.edge_tokens:
            n = self.config.n_vertices
            query_id = 2 + source * n + target + (n * n if self.config.query_tag else 0)
            tokens = [2 + a * n + b for a, b in edges] + [1, query_id]
            return [0] * (self.config.sequence_length - len(tokens)) + tokens
        offset = self.vertex_offset
        destination_offset = offset + (self.config.n_vertices if self.config.typed_vertices else 0)
        tokens = [v for a, b in edges
                  for v in ((2, a + offset, b + destination_offset) if self.config.edge_markers
                            else (a + offset, b + destination_offset))]
        tokens += [1, source + offset, target + destination_offset]
        return [0] * (self.config.sequence_length - len(tokens)) + tokens

    def decode_edges(self, tokens, *, sort=True):
        if self.config.edge_tokens:
            flat = tokens[tokens.ne(0)].tolist()[:-2]
            n = self.config.n_vertices
            edges = [((v - 2) // n, (v - 2) % n) for v in flat]
        else:
            flat = tokens[tokens.ne(0)].tolist()[:-3]
            if self.config.edge_markers:
                flat = [v for v in flat if v != 2]
            destination_offset = self.vertex_offset + (self.config.n_vertices if self.config.typed_vertices else 0)
            edges = [(a - self.vertex_offset, b - destination_offset)
                     for a, b in zip(flat[::2], flat[1::2])]
        return sorted(edges) if sort else edges

    def sample_training(self, index, nonce):
        """Independently intervene on queries and edge order, or replay legacy RNG.

        Omitted controls retain the original joint-augmentation stream exactly.
        Explicit controls share query draws across query-only/both and edge
        permutations across shuffle-only/both for identical indices/nonces.
        """
        c = self.config
        if c.query_resampling is None and c.edge_order_shuffling is None:
            return self._sample_joint_training(index, nonce)
        if self.split != 'train':
            raise ValueError('Augmentation is restricted to training graphs')
        original = self.examples[index]
        if not c.query_resampling and not c.edge_order_shuffling:
            return original
        queried = self._sample_joint_training(index, nonce) if c.query_resampling else original
        meta = queried['metadata']
        arranged = self.decode_edges(original['tokens'], sort=False)
        if c.edge_order_shuffling:
            random.Random(nonce ^ 0x5EED0D3).shuffle(arranged)
        return {'tokens': torch.tensor(self.encode(arranged, meta['source'], meta['target'])),
                'label': original['label'], 'metadata': dict(meta, augmented=True)}

    def _sample_joint_training(self, index, nonce):
        """Fresh query and serialization on an existing training graph.

        No vertex relabeling: that could map a training graph into a held-out
        graph. Stateless randomness makes samples identical across models and
        after checkpoint resumption. Original per-index labels/hop strata stay
        fixed, and both classes use the same source/positive-target distribution.
        """
        if self.split != 'train':
            raise ValueError('Augmentation is restricted to training graphs')
        original = self.examples[index]
        if not self.config.training_augmentation:
            return original
        meta = original['metadata']
        key = (meta['graph_id'], meta['hops'])
        if key not in self._query_cache:
            edges = self.decode_edges(original['tokens'])
            n = self.config.n_vertices
            indegree, outdegree = [0] * n, [0] * n
            for a, b in edges:
                outdegree[a] += 1
                indegree[b] += 1
            queries = []
            for source in range(n):
                reachable = distances(n, edges, source)
                for target, hop in sorted(reachable.items()):
                    if hop != meta['hops']:
                        continue
                    negatives = matched_negative_targets(self.config, reachable, target,
                                                         indegree, outdegree, hop)
                    if negatives:
                        queries.append((source, target, negatives))
            self._query_cache[key] = edges, queries
        edges, queries = self._query_cache[key]
        rng = random.Random(nonce)
        source, positive, negatives = rng.choice(queries)
        target = positive if original['label'] else rng.choice(negatives)
        arranged = list(edges)
        rng.shuffle(arranged)
        # Respect configured order interventions, using the matched positive path
        # for either label, just as in the fixed-example generator.
        if self.config.order != 'random':
            reachable = distances(self.config.n_vertices, edges, source)
            path, current = [], positive
            while current != source:
                parent = next(a for a, b in edges if b == current
                              and reachable.get(a) == reachable[current] - 1)
                path.append((parent, current))
                current = parent
            path.reverse()
            irrelevant = [edge for edge in arranged if edge not in path]
            if self.config.order == 'path_first':
                arranged = path + irrelevant
            else:
                arranged = irrelevant + (list(reversed(path))
                                         if self.config.order == 'reverse_path' else path)
        tokens = self.encode(arranged, source, target)
        actual_hops = (distances(self.config.n_vertices, edges, source)[target]
                       if self.config.negative_mode == 'reachable_wrong_hop'
                       else meta['actual_hops'])
        return {'tokens': torch.tensor(tokens), 'label': original['label'],
                'metadata': dict(meta, source=source, target=target, augmented=True,
                                 actual_hops=actual_hops)}


def collate(examples):
    return (torch.stack([x['tokens'] for x in examples]),
            torch.tensor([x['label'] for x in examples]),
            [x['metadata'] for x in examples])
