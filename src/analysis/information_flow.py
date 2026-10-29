"""Perturb original input tokens and inspect differentiable block-output traces."""
import argparse
import json
from pathlib import Path

import torch

from src.models import ModelConfig, TransformerClassifier


@torch.no_grad()
def perturbation_flow(model, tokens):
    model.eval()
    _, original = model(tokens, trace=True)
    per_token = []
    for position in range(tokens.shape[1]):
        changed = tokens.clone()
        changed[:, position] = (changed[:, position] % (model.vocab_size - 1)) + 1
        _, perturbed = model(changed, trace=True)
        per_token.append(torch.stack([(a - b).norm(dim=-1)[0]
                                     for a, b in zip(original['outputs'], perturbed['outputs'])]))
    return torch.stack(per_token).permute(1, 0, 2).cpu()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--architecture', default='shifted')
    parser.add_argument('--output', default='results/information_flow.json')
    args = parser.parse_args()
    torch.manual_seed(0)
    model = TransformerClassifier.from_config(ModelConfig(architecture=args.architecture, d_model=32,
                                             n_heads=4, d_ff=64, n_layers=4), 20, 2)
    flow = perturbation_flow(model, torch.tensor([[2, 3, 4, 5, 6, 7]]))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({'axes': ['layer', 'original_token', 'current_slot'],
                                 'architecture': args.architecture, 'norm_difference': flow.tolist()}, indent=2))
    import os
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/sct-matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(1, flow.shape[0], figsize=(12, 3), constrained_layout=True)
    for layer, ax in enumerate(axes):
        ax.imshow((flow[layer] > 1e-6).numpy(), origin='lower', vmin=0, vmax=1)
        ax.set(title=f'Block {layer + 1}', xlabel='Current slot', ylabel='Perturbed original token')
    fig.savefig(output.with_suffix('.png'), dpi=150)
    plt.close(fig)
