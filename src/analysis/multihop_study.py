"""Incremental reports for the calibrated, matched-budget multi-hop study."""

import json
import os
from pathlib import Path
from statistics import mean, stdev

os.environ.setdefault('MPLCONFIGDIR', '/tmp/sct-matplotlib')
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt


def report_study(output):
    output = Path(output)
    rows = json.loads((output / 'results.json').read_text()) if (output / 'results.json').exists() else []
    status = json.loads((output / 'status.json').read_text())
    plan = json.loads((output / 'plan.json').read_text())
    selection = json.loads((output / 'gain_selection.json').read_text())
    variants, hops = plan['base']['study']['variants'], plan['base']['study']['hops']
    groups = []
    for hop in hops:
        for variant in variants:
            group = [row for row in rows if row['hop'] == hop and row['variant'] == variant]
            if group:
                values = [row['test_accuracy'] for row in group]
                groups.append({'hop': hop, 'variant': variant, 'seeds': [row['seed'] for row in group],
                               'test_mean': mean(values), 'test_std': stdev(values) if len(values) > 1 else None,
                               'validation_mean': mean(row['validation_accuracy'] for row in group),
                               'final_train_mean': mean(row['final_train_accuracy'] for row in group),
                               'final_validation_mean': mean(row['final_validation_accuracy'] for row in group)})
    manifest = {'status': status, 'selected_gain': selection['selected_gain'], 'groups': groups,
                'calibration_optimizer_steps': sum(row['steps'] for row in selection['trials']),
                'main_additional_optimizer_steps': sum(row['additional_steps'] for row in rows),
                'main_steps_including_reused_calibration': sum(row['steps'] for row in rows),
                'runs': rows}
    reused = {(row['hop'], row['seed']): row for row in selection['trials']
              if row['gain'] == selection['selected_gain']}
    manifest['calibration_flops_estimate'] = sum(row['train_flops_estimate'] for row in selection['trials'])
    manifest['main_additional_flops_estimate'] = sum(
        row['train_flops_estimate'] - (reused[(row['hop'], row['seed'])]['train_flops_estimate']
                                      if row['reused_calibration_checkpoint'] else 0) for row in rows)
    manifest['calibration_training_seconds'] = sum(row['training_seconds'] for row in selection['trials'])
    manifest['main_additional_training_seconds'] = sum(
        row['training_seconds'] - (reused[(row['hop'], row['seed'])]['training_seconds']
                                   if row['reused_calibration_checkpoint'] else 0) for row in rows)
    (output / 'summary.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    lookup = {(group['hop'], group['variant']): group for group in groups}
    lines = ['# Longer multi-hop transformer study', '',
             f"State: {status['state']}; completed main runs: {len(rows)}/{len(plan['runs'])}.",
             f"Frozen SIGReg gain: {selection['selected_gain']:g}. Every main model receives "
             f"{plan['base']['study']['steps']:,} total optimizer steps with a fresh full-budget cosine schedule.", '',
             'Each positive shortest-path hop is a separately trained task; negatives are paired unreachable queries.',
             'All variants share examples, sampler streams, initialization seed, width, depth and optimizer settings.',
             'Regularization changes the objective and adds compute; this is a matched-step comparison.',
             'Selected checkpoints use earliest maximum validation accuracy; test scores never select hyperparameters.', '',
             '| Positive hops | ' + ' | '.join(variants) + ' |',
             '|---:|' + '---:|' * len(variants)]
    for hop in hops:
        cells = []
        for variant in variants:
            group = lookup.get((hop, variant))
            if group is None:
                cells.append('pending')
            else:
                spread = f" ± {100*group['test_std']:.2f}%" if group['test_std'] is not None else ''
                cells.append(f"{100*group['test_mean']:.2f}%{spread} (n={len(group['seeds'])})")
        lines.append(f'| {hop} | ' + ' | '.join(cells) + ' |')
    lines += ['', 'Scores are validation-selected test mean ± sample initialization-seed SD.',
              'Incomplete seed groups are marked by their sample count and must not be treated as final estimates.',
              'The data seed is fixed; seed SD does not capture uncertainty from different graph datasets.', '',
              '## Gain selection', '',
              'Candidates were evaluated only at the fixed calibration milestone, using the intended full-budget schedule.',
              'Selection orders mean validation accuracy descending, mean validation cross entropy ascending, then smaller gain.',
              'The same selected gain applies to both regularized variants on every main hop/seed.',
              'Causal SIGReg operates on 64 dimensions; concat SIGReg on 192 dimensions, with the same statistic normalization.',
              'Calibration uses hops 1/2 and seeds 0/1; hyperparameter selection can favor these cases.',
              'Winning calibration checkpoints retain their full weights, optimizer/RNG/sampler state and earliest-best history.',
              'The main run resumes them without resetting steps or restarting the schedule.', '',
              '| Gain | Fixed-milestone validation accuracy | Fixed-milestone validation loss |',
              '|---:|---:|---:|']
    for row in selection['ranking']:
        lines.append(f"| {row['gain']:g} | {row['mean_validation_accuracy']:.2%} | {row['mean_validation_loss']:.4f} |")
    lines += ['', f"Calibration steps consumed: {manifest['calibration_optimizer_steps']:,}.",
              f"Additional main training steps completed: {manifest['main_additional_optimizer_steps']:,}.",
              'The 8k/16k/24k milestones belong to a 32k schedule and are not schedule-matched to historical 8k runs.',
              'Chance-level accuracy does not establish an architectural reasoning limit.',
              'All original experiments remain preserved; this report writes only within the new study root.']
    (output / 'summary.md').write_text('\n'.join(lines) + '\n')
    if not groups:
        return
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    for variant in variants:
        data = [lookup[(hop, variant)] for hop in hops if (hop, variant) in lookup]
        ax.errorbar([row['hop'] for row in data], [row['test_mean'] for row in data],
                    yerr=[row['test_std'] or 0 for row in data], marker='o', capsize=3, label=variant)
    ax.axhline(.5, color='gray', linestyle='--', linewidth=1)
    ax.set(xlabel='Positive shortest-path hops (separate training tasks)', ylabel='Validation-selected test accuracy',
           xticks=hops, ylim=(0, 1))
    ax.legend()
    ax.grid(alpha=.2)
    fig.savefig(output / 'test_by_hops.png', dpi=160)
    plt.close(fig)
