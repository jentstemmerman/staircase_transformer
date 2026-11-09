"""Plot completed seeds of the function-application width sweep."""
import argparse
import json
import os
from pathlib import Path


def plot(output):
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/staircase-matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data = json.loads((output / 'comparison.json').read_text())['summary']
    chance = json.loads((output / 'dataset_audit.json').read_text())['chance_accuracy'] * 100
    figure, axes = plt.subplots(1, 3, figsize=(12, 4), layout='constrained', sharey=True)
    for ax, metric, title in zip(axes, ('overall', 'applications_2', 'applications_3'),
                                  ('Overall', 'Two applications', 'Three applications')):
        for variant, label in [('normal', 'Normal'), ('staircase_sigreg', 'Staircase + SIGReg')]:
            rows = sorted((r for r in data if r['variant'] == variant), key=lambda r: r['width'])
            if rows:
                ax.errorbar([r['width'] for r in rows], [100 * r['metrics'][metric]['mean'] for r in rows],
                            yerr=[100 * (r['metrics'][metric]['sd'] or 0) for r in rows],
                            marker='o', capsize=4, label=label)
        ax.axhline(chance, color='gray', linestyle='--', label='Uniform chance')
        ax.set(title=title, xlabel='Embedding width', xticks=[16, 32, 64], ylim=(0, 100))
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Final validation accuracy (%)')
    axes[-1].legend(frameon=False)
    figure.suptitle('Function application · mean ± sample SD over completed seeds')
    figure.savefig(output / 'width_sweep.png', dpi=180)
    figure.savefig(output / 'width_sweep.svg')
    plt.close(figure)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    plot(parser.parse_args().results)
