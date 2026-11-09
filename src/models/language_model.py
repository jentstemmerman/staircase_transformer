"""Dense causal LM and staircase LM with separate earlier/final prediction heads."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .common.classifier import TransformerClassifier


@dataclass
class DensePredictions:
    logits: torch.Tensor
    # Original input positions whose NEXT characters are being predicted.
    positions: torch.Tensor
    slots: torch.Tensor

    def targets(self, tokens, final_target):
        """Input IDs reserve zero for PAD; final_target is already a class ID."""
        all_targets = torch.cat((tokens[:, 1:] - 1, final_target[:, None]), dim=1)
        return all_targets[:, self.positions]

    def loss(self, tokens, final_target):
        targets = self.targets(tokens, final_target)
        return F.cross_entropy(self.logits.float().flatten(0, 1), targets.flatten())


class DenseLanguageModel(TransformerClassifier):
    """Keep the existing final readout; add a tokenwise head for shifted states.

    After S discarded slots, surviving original state j can depend on original
    inputs through j+S. Its next-token target is therefore j+S+1. The last
    surviving original state is excluded: the concat head supplies that target
    exactly once. Earlier states cannot attend to appended slots on their right.
    In append-only mode no originals are discarded: earlier predictions use
    their ordinary causal positions, with the final target supplied by concat.

    forward() retains the final-context prediction API used by generation.
    dense_forward() returns all available training predictions in one pass.
    Dense batches must be unpadded; no validity/target masking is implicit.
    """

    def __init__(self, transformer, num_classes):
        c = transformer.config
        if (c.architecture, c.readout) not in (('causal', 'last'), ('shifted', 'concat')):
            raise ValueError('Dense LM supports causal/last and shifted/concat')
        if c.classifier_head != 'linear':
            raise ValueError('Dense LM requires linear prediction heads')
        super().__init__(transformer, num_classes)
        self.discarded_slots = ((c.n_layers - 1 - c.shift_start_layer) * c.shift_size
                                if c.architecture == 'shifted' and not c.retain_input_slots else 0)
        if c.architecture == 'shifted':
            self.earlier_norm = nn.LayerNorm(c.d_model)
            # Match the ordinary head without advancing the dropout RNG stream.
            with torch.random.fork_rng(devices=[]):
                self.earlier_head = nn.Linear(c.d_model, num_classes)
            with torch.no_grad():
                self.earlier_head.weight.copy_(self.classifier.weight[:, -c.d_model:])
                self.earlier_head.bias.copy_(self.classifier.bias)
            self.earlier_norm.load_state_dict(self.final_norm.state_dict())

    def targets_per_window(self, context):
        if context <= self.discarded_slots:
            raise ValueError('Dense context must exceed the total number of discarded slots')
        return context - self.discarded_slots

    def dense_forward(self, tokens):
        count = self.targets_per_window(tokens.shape[1])
        if (tokens == 0).any():
            raise ValueError('Dense LM requires unpadded contexts')
        slots, states = self.transformer(tokens, return_states=True)
        final = self.classify(slots)[:, None]
        if self.config.architecture == 'causal':
            earlier = self.classifier(self.final_norm(states[:, :-1]))
        else:
            earlier = self.earlier_head(self.earlier_norm(states[:, :count - 1]))
        logits = torch.cat((earlier, final), dim=1)
        positions = torch.arange(self.discarded_slots, tokens.shape[1], device=tokens.device)
        return DensePredictions(logits=logits, positions=positions, slots=slots)
