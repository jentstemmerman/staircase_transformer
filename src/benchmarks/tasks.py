"""Small classification counterbenchmarks; complete arithmetic generation is deferred."""
from dataclasses import dataclass
import hashlib
import json
import random

import torch
from torch.utils.data import Dataset

from .graph_reachability import split_for


def implied_parity(n, constraints, source, target):
    """Exact binary XOR constraint solver; raises on inconsistent systems."""
    adjacency = [[] for _ in range(n)]
    for a, b, parity in constraints:
        adjacency[a].append((b, parity))
        adjacency[b].append((a, parity))
    values = {source: 0}
    queue = [source]
    for a in queue:
        for b, parity in adjacency[a]:
            value = values[a] ^ parity
            if b in values and values[b] != value:
                raise ValueError('Inconsistent constraints')
            if b not in values:
                values[b] = value
                queue.append(b)
    return values.get(target)


def carry_profile(a, b):
    """Least-significant digit first. Entry i is carry OUT of column i."""
    carry, run, longest, result = 0, 0, 0, []
    for x, y in zip(a, b):
        carry = int(x + y + carry >= 10)
        result.append(carry)
        run = run + 1 if carry else 0
        longest = max(longest, run)
    return result, longest


@dataclass
class TaskConfig:
    seed: int = 1729
    train_size: int = 2048
    validation_size: int = 512
    test_size: int = 512
    sequence_length: int = 128
    orderings: int = 1
    order: str = 'random'
    n_variables: int = 32
    chain_length: int = 6
    irrelevant_constraints: int = 4
    n_digits: int = 8
    max_digits: int = 32
    digit_order: str = 'lsd_first'
    n_pairs: int = 16
    n_keys: int = 32
    n_values: int = 16
    query_position: int = -1


class TaskDataset(Dataset):
    def __init__(self, task, options, split):
        if task not in ('constraints', 'arithmetic', 'recall'):
            raise ValueError('task must be graph, constraints, arithmetic, or recall')
        c = self.config = TaskConfig(**options)
        if split not in ('train', 'validation', 'test'):
            raise ValueError('Unknown split')
        if c.orderings < 1 or c.order not in ('random', 'forward', 'reverse'):
            raise ValueError('Invalid order or orderings')
        if not 1 <= c.chain_length < c.n_variables or c.irrelevant_constraints < 0:
            raise ValueError('Invalid constraint dimensions')
        if not 1 <= c.n_digits <= c.max_digits or c.digit_order not in ('lsd_first', 'msd_first'):
            raise ValueError('Invalid arithmetic dimensions')
        if not 1 <= c.n_pairs <= c.n_keys or c.n_values < 2:
            raise ValueError('Invalid recall dimensions')
        if c.query_position < -1 or c.query_position >= c.n_pairs:
            raise ValueError('Invalid query_position')
        self.task, self.split = task, split
        self.num_classes = c.n_values if task == 'recall' else 2
        self.vocab_size = {'constraints': c.n_variables + 4,
                           'arithmetic': 14 + c.max_digits,
                           'recall': 2 + c.n_keys + c.n_values}[task]
        size = getattr(c, split + '_size')
        if size < 2 or size % self.num_classes:
            raise ValueError('Split size must be a positive multiple of num_classes')
        rng = random.Random(c.seed + {'train': 0, 'validation': 1000003, 'test': 2000003}[split])
        self.examples, seen, attempts = [], set(), 0
        while len(self.examples) < size * c.orderings:
            attempts += 1
            if attempts > max(20000, size * 1000):
                raise ValueError('Requested dataset exceeds available unique problems')
            requested = (len(self.examples) // c.orderings) % self.num_classes
            # Generation and partitioning precede ordering, so permutations share a split.
            problem = self._problem(rng, requested)
            if task == 'constraints':
                partition_problem = {'constraints': sorted(problem['constraints'])}
            elif task == 'arithmetic':
                partition_problem = {'operands': sorted([problem['a'], problem['b']])}
            else:
                partition_problem = {'pairs': sorted(problem['pairs'])}
            # Query choices/proposals cannot put the same underlying problem in
            # different splits; order permutations also retain their identity.
            canonical = json.dumps(partition_problem, sort_keys=True)
            identity = hashlib.sha256(canonical.encode()).hexdigest()
            if identity in seen or split_for(identity) != split:
                continue
            seen.add(identity)
            for ordering in range(c.orderings):
                tokens, answer, metadata = self._serialize(problem, rng)
                if len(tokens) > c.sequence_length:
                    raise ValueError('sequence_length is too short for this task')
                tokens = [0] * (c.sequence_length - len(tokens)) + tokens
                metadata.update(problem_id=identity, input_length=c.sequence_length,
                                order=c.order, ordering=ordering)
                self.examples.append({'tokens': torch.tensor(tokens), 'label': answer,
                                      'metadata': metadata})

    def _problem(self, rng, requested):
        c = self.config
        if self.task == 'constraints':
            vertices = rng.sample(range(c.n_variables), c.n_variables)
            chain = vertices[:c.chain_length + 1]
            constraints = [(a, b, rng.randrange(2)) for a, b in zip(chain, chain[1:])]
            unused = vertices[c.chain_length + 1:]
            possible = [(a, b) for i, a in enumerate(unused) for b in unused[i + 1:]]
            if c.irrelevant_constraints > len(possible):
                raise ValueError('Too few unused variables for irrelevant constraints')
            assignments = {v: rng.randrange(2) for v in unused}
            constraints += [(a, b, assignments[a] ^ assignments[b])
                            for a, b in rng.sample(possible, c.irrelevant_constraints)]
            truth = implied_parity(c.n_variables, constraints, chain[0], chain[-1])
            return {'constraints': constraints, 'source': chain[0], 'target': chain[-1],
                    'proposal': truth if requested else 1 - truth}
        if self.task == 'arithmetic':
            for _ in range(10000):
                a = [rng.randrange(10) for _ in range(c.n_digits)]
                b = [rng.randrange(10) for _ in range(c.n_digits)]
                index = rng.randrange(c.n_digits)
                if carry_profile(a, b)[0][index] == requested:
                    return {'a': a, 'b': b, 'index': index}
            raise RuntimeError('Could not sample carry class')
        keys = rng.sample(range(c.n_keys), c.n_pairs)
        values = [rng.randrange(c.n_values) for _ in keys]
        query = rng.randrange(c.n_pairs)
        values[query] = requested
        return {'pairs': list(zip(keys, values)), 'query': keys[query]}

    def _serialize(self, problem, rng):
        c = self.config
        if self.task == 'constraints':
            constraints = list(problem['constraints'])
            if c.order == 'random':
                rng.shuffle(constraints)
            elif c.order == 'reverse':
                constraints.reverse()
            tokens = [v for a, b, p in constraints for v in (a + 4, b + 4, p + 2)]
            tokens += [1, problem['source'] + 4, problem['target'] + 4, problem['proposal'] + 2]
            truth = implied_parity(c.n_variables, constraints, problem['source'], problem['target'])
            return tokens, int(truth == problem['proposal']), {'hops': c.chain_length}
        if self.task == 'arithmetic':
            a, b = problem['a'], problem['b']
            carries, longest = carry_profile(a, b)
            if c.digit_order == 'msd_first':
                a, b = list(reversed(a)), list(reversed(b))
            tokens = [x + 4 for x in a] + [2] + [x + 4 for x in b]
            tokens += [1, 14 + problem['index']]
            return tokens, carries[problem['index']], {'hops': longest,
                       'carry_count': sum(carries), 'digits': c.n_digits,
                       'queried_position': problem['index'], 'digit_order': c.digit_order}
        pairs = list(problem['pairs'])
        if c.order == 'random':
            rng.shuffle(pairs)
        elif c.order == 'reverse':
            pairs.reverse()
        queried = next(p for p in pairs if p[0] == problem['query'])
        if c.query_position >= 0:
            pairs.remove(queried)
            pairs.insert(c.query_position, queried)
        position = pairs.index(queried)
        tokens = [v for key, value in pairs for v in (key + 2, value + 2 + c.n_keys)]
        tokens += [1, problem['query'] + 2]
        return tokens, queried[1], {'queried_position': position, 'distractors': c.n_pairs - 1}

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]
