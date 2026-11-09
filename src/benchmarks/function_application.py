"""Repeated application of a fully specified finite lookup table."""

from dataclasses import dataclass
import hashlib
import json
import random

import torch
from torch.utils.data import Dataset

from .graph_reachability import split_for


def apply_function(table, start, applications):
    """Exact f^k(start); k=0 returns start."""
    if (type(applications) is not int or applications < 0 or
            type(start) is not int or not 0 <= start < len(table) or
            any(type(value) is not int or not 0 <= value < len(table) for value in table)):
        raise ValueError('Invalid finite function, start, or application count')
    value = start
    for _ in range(applications):
        value = table[value]
    return value


@dataclass
class FunctionApplicationConfig:
    seed: int = 1729
    train_size: int = 9216
    validation_size: int = 1152
    test_size: int = 1152
    n_symbols: int = 12
    applications: tuple = (1, 2, 3)
    # Keep this fixed when evaluating other application counts with a checkpoint.
    max_applications: int = 8
    family: str = 'single_cycle'
    sequence_length: int = 30
    order: str = 'random'
    orderings: int = 1
    training_augmentation: bool = False


class FunctionApplicationDataset(Dataset):
    """Table-disjoint splits with balanced (application count, answer) strata.

    A table is a sequence of n_symbol outputs indexed by source symbol. The
    default random single cycle has no fixed points/short cycles. Other explicit
    options are unrestricted permutations and arbitrary total functions.

    Token grammar: TABLE (source destination)* START symbol APPLY count ANSWER.
    Symbols share one vocabulary across source, destination and start roles.
    Count IDs have a disjoint fixed range. No answer or intermediate chain is
    included in the model input. PAD=0; markers=1..4; symbols start at 5.
    """

    TABLE, START, APPLY, ANSWER = 1, 2, 3, 4
    SYMBOL_OFFSET = 5

    def __init__(self, options, split='train'):
        c = self.config = FunctionApplicationConfig(**options)
        if split not in ('train', 'validation', 'test'):
            raise ValueError('Unknown split')
        if type(c.n_symbols) is not int or c.n_symbols < 2:
            raise ValueError('n_symbols must be an integer of at least two')
        if (type(c.max_applications) is not int or c.max_applications < 0 or not c.applications
                or len(set(c.applications)) != len(c.applications)
                or any(type(k) is not int or not 0 <= k <= c.max_applications for k in c.applications)):
            raise ValueError('applications must be distinct counts within max_applications')
        if c.family not in ('single_cycle', 'permutation', 'random_function'):
            raise ValueError('Unknown function family')
        if c.family == 'single_cycle' and max(c.applications) >= c.n_symbols:
            raise ValueError('single_cycle application counts must be smaller than n_symbols')
        if (c.order not in ('random', 'forward', 'reverse') or type(c.orderings) is not int
                or c.orderings < 1 or type(c.training_augmentation) is not bool):
            raise ValueError('Invalid ordering or augmentation options')
        if c.sequence_length < 2 * c.n_symbols + 6:
            raise ValueError('sequence_length is too short for the table and query')
        size = getattr(c, split + '_size')
        strata = c.n_symbols * len(c.applications)
        if type(size) is not int or size < strata or size % strata:
            raise ValueError('Split size must be a positive multiple of n_symbols * len(applications)')
        self.task, self.split = 'function_application', split
        self.num_classes = c.n_symbols
        self.count_offset = self.SYMBOL_OFFSET + c.n_symbols
        self.vocab_size = self.count_offset + c.max_applications + 1
        rng = random.Random(c.seed + {'train': 0, 'validation': 1000003, 'test': 2000003}[split])
        self.examples, self.problems, seen = [], [], set()
        for _ in range(max(20000, size * 1000)):
            if len(self.problems) == size:
                break
            table = self._table(rng)
            identity = hashlib.sha256(json.dumps(table).encode()).hexdigest()
            if identity in seen or split_for(identity) != split:
                continue
            index = len(self.problems)
            count = c.applications[(index // c.n_symbols) % len(c.applications)]
            requested = index % c.n_symbols
            # For permutations there is exactly one preimage of each answer.
            # For general functions, reject tables without a suitable start.
            starts = [start for start in range(c.n_symbols)
                      if apply_function(table, start, count) == requested]
            if not starts:
                continue
            start = rng.choice(starts)
            seen.add(identity)
            problem = dict(table=table, start=start, applications=count, problem_id=identity)
            self.problems.append(problem)
            for ordering in range(c.orderings):
                self.examples.append(self.serialize(table, start, count, rng,
                                                    problem_id=identity, ordering=ordering))
        if len(self.problems) != size:
            raise ValueError('Requested dataset exceeds available distinct tables; reduce split sizes or increase n_symbols')

    def _table(self, rng):
        n, family = self.config.n_symbols, self.config.family
        if family == 'random_function':
            return [rng.randrange(n) for _ in range(n)]
        order = rng.sample(range(n), n)
        if family == 'permutation':
            return order
        table = [0] * n
        for source, destination in zip(order, order[1:] + order[:1]):
            table[source] = destination
        return table

    def serialize(self, table, start, count, rng, **metadata):
        c = self.config
        if len(table) != c.n_symbols or not 0 <= count <= c.max_applications:
            raise ValueError('Table or count does not fit this vocabulary')
        answer = apply_function(table, start, count)
        rows = list(range(c.n_symbols))
        if c.order == 'random':
            rng.shuffle(rows)
        elif c.order == 'reverse':
            rows.reverse()
        tokens = [self.TABLE]
        for source in rows:
            tokens.extend((self.SYMBOL_OFFSET + source, self.SYMBOL_OFFSET + table[source]))
        tokens.extend((self.START, self.SYMBOL_OFFSET + start, self.APPLY,
                       self.count_offset + count, self.ANSWER))
        tokens = [0] * (c.sequence_length - len(tokens)) + tokens
        meta = dict(metadata, source=start, target=count, applications=count, hops=count,
                    input_length=c.sequence_length, order=c.order, family=c.family)
        return dict(tokens=torch.tensor(tokens, dtype=torch.long), label=answer, metadata=meta)

    def decode(self, tokens):
        """Independently decode the raw table/query grammar for data audits."""
        raw = [int(token) for token in tokens if token != 0]
        n = self.config.n_symbols
        if (len(raw) != 2 * n + 6 or raw[0] != self.TABLE or
                raw[-5] != self.START or raw[-3] != self.APPLY or raw[-1] != self.ANSWER):
            raise ValueError('Invalid function-application token grammar')
        rows = [(raw[i] - self.SYMBOL_OFFSET, raw[i + 1] - self.SYMBOL_OFFSET)
                for i in range(1, 2 * n + 1, 2)]
        if (sorted(source for source, _ in rows) != list(range(n)) or
                any(not 0 <= destination < n for _, destination in rows)):
            raise ValueError('Table must specify exactly one output for every input')
        table = [dict(rows)[source] for source in range(n)]
        start, count = raw[-4] - self.SYMBOL_OFFSET, raw[-2] - self.count_offset
        apply_function(table, start, count)
        if count > self.config.max_applications:
            raise ValueError('Count exceeds vocabulary')
        return table, start, count

    def sample_training(self, index, nonce):
        if self.split != 'train':
            raise ValueError('Augmentation is only available for training')
        problem = self.problems[index // self.config.orderings]
        return self.serialize(problem['table'], problem['start'], problem['applications'],
                              random.Random(nonce), problem_id=problem['problem_id'],
                              ordering=index % self.config.orderings, augmented=True)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]
