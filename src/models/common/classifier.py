"""Task-specific classifier that contains and calls a transformer backbone."""

from collections import OrderedDict

import torch
from torch import nn

from .base import Transformer
from .factory import build_transformer


def make_classifier(width, num_classes, num_slots, initialization):
    """Optionally embed the standard last-slot head in a wider linear head.

    To match the last-slot CPU RNG stream, construct on CPU before device
    placement, as the trainer does. This helper follows the default device and
    only preserves CPU RNG state; it does not enforce CPU construction.
    """
    if initialization not in ('random', 'last_slot'):
        raise ValueError('readout_init must be random or last_slot')
    if initialization == 'random' or num_slots == 1:
        return nn.Linear(width * num_slots, num_classes)
    last = nn.Linear(width, num_classes)
    with torch.random.fork_rng(devices=[]):
        classifier = nn.Linear(width * num_slots, num_classes)
    with torch.no_grad():
        classifier.weight.zero_()
        classifier.weight[:, -width:].copy_(last.weight)
        classifier.bias.copy_(last.bias)
    return classifier


class TransformerClassifier(nn.Module):
    """Normalize backbone features, concatenate their slots, and predict logits."""

    def __init__(self, transformer, num_classes):
        super().__init__()
        if not isinstance(transformer, Transformer):
            raise TypeError('transformer must be a Transformer backbone')
        self.transformer = transformer
        c = transformer.config
        self.final_norm = nn.LayerNorm(c.d_model)
        if c.classifier_head not in ('linear', 'mlp'):
            raise ValueError('classifier_head must be linear or mlp')
        if type(c.classifier_hidden_dim) is not int or c.classifier_hidden_dim < 0:
            raise ValueError('classifier_hidden_dim must be a nonnegative integer')
        if c.classifier_head == 'linear':
            self.classifier = make_classifier(c.d_model, num_classes,
                                              transformer.readout_slots.num_slots, c.readout_init)
        else:
            if c.readout_init != 'random':
                raise ValueError('MLP classifier requires readout_init=random')
            hidden = c.classifier_hidden_dim or c.d_model
            self.classifier = nn.Sequential(
                nn.Linear(c.d_model * transformer.readout_slots.num_slots, hidden),
                nn.GELU(), nn.Linear(hidden, num_classes))

    @classmethod
    def from_config(cls, config, vocab_size, num_classes, token_factors=None):
        return cls(build_transformer(config, vocab_size, token_factors), num_classes)

    @property
    def config(self):
        return self.transformer.config

    @property
    def vocab_size(self):
        return self.transformer.vocab_size

    def specification(self):
        return self.transformer.specification()

    def classify(self, features):
        """Apply the task head to raw transformer readout vectors."""
        return self.classifier(self.final_norm(features).flatten(1))

    def forward(self, tokens, trace=False):
        result = self.transformer(tokens, trace=trace)
        features, history = result if trace else (result, None)
        logits = self.classify(features)
        return (logits, history) if trace else logits

    def load_state_dict(self, state_dict, strict=True, assign=False):
        # Historical checkpoints kept backbone weights beside the head. Migrate
        # those names on load; new checkpoints reflect the module composition.
        if not any(key.startswith('transformer.') for key in state_dict):
            def migrate(key):
                return key if key.startswith(('final_norm.', 'classifier.')) else 'transformer.' + key

            converted = OrderedDict((migrate(key), value) for key, value in state_dict.items())
            if hasattr(state_dict, '_metadata'):
                converted._metadata = {'': state_dict._metadata.get('', {}),
                                       'transformer': state_dict._metadata.get('', {})}
                for key, value in state_dict._metadata.items():
                    if key:
                        converted._metadata[key if key in ('final_norm', 'classifier')
                                            else 'transformer.' + key] = value
            state_dict = converted
        return super().load_state_dict(state_dict, strict=strict, assign=assign)
