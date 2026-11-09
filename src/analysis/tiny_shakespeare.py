"""Plot validation curves from the Tiny Shakespeare window-readout pilot."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(output):
    figure, panels = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained', sharey=True)
    labels = {'regular': 'Regular transformer', 'staircase': 'Staircase',
              'staircase_sigreg': 'Staircase + SIGReg'}
    data = {}
    for variant, label in labels.items():
        histories = sorted(output.glob(f'{variant}_seed*/history.json'))
        for index, path in enumerate(histories):
            rows = json.loads(path.read_text())
            steps = [row['step'] for row in rows]
            bpc = [row['validation']['bits_per_character'] for row in rows]
            seconds = [row['train_seconds'] for row in rows]
            for axes, x in zip(panels, (steps, seconds)):
                axes.plot(x, bpc, label=label if index == 0 else None)
            data[path.parent.name] = dict(steps=steps, training_seconds=seconds, validation_bpc=bpc)
    baseline = json.loads((output / 'baselines.json').read_text())
    config = json.loads((output / 'config.json').read_text())
    dense = config['training'].get('objective', 'last') == 'dense'
    for axes, xlabel in zip(panels, ('Training updates', 'Training seconds (includes compilation)')):
        axes.axhline(baseline['training_unigram_validation_bpc'], color='gray', linestyle='--',
                     label='Training unigram baseline')
        axes.set(xlabel=xlabel)
        axes.grid(alpha=.2)
    panels[0].set_ylabel('Final-context validation bits per character (lower is better)')
    panels[1].legend(frameon=False)
    figure.suptitle('Tiny Shakespeare · ' + ('dense / two-head training' if dense else 'one target per context window'))
    figure.savefig(output / 'validation_bpc.png', dpi=180)
    figure.savefig(output / 'validation_bpc.svg')
    plt.close(figure)
    (output / 'plot_data.json').write_text(json.dumps(data, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    plot(parser.parse_args().results)
