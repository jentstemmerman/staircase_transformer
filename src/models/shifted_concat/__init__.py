"""Shifted causal attention returning every added slot’s last hidden vector."""

from .model import ShiftedConcatTransformer

__all__ = ["ShiftedConcatTransformer"]
