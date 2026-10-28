"""Render a candid research note from the checked-in Phase 1/smoke artifacts."""
import argparse
import csv
import json
from pathlib import Path
import statistics


def mean_std(values, percent=False, digits=2):
    scale = 100 if percent else 1
    mean = statistics.mean(values) * scale
    std = statistics.stdev(values) * scale if len(values) > 1 else 0
    return f'{mean:.{digits}f} ± {std:.{digits}f}'


def report(results, output):
    root = Path(results)
    text = [
        '# Shifted Causal Transformer: initial implementation report',
        '',
        'The implementation passes architecture and pipeline correctness tests. '
        'The initial held-out graph results do not demonstrate an SCT advantage. '
        'The experiments below validate software behavior and expose optimization '
        'and generalization limitations; they do not establish the research hypothesis.',
        '',
        'Follow-up experiments with training augmentation and structured graph inputs '
        'are recorded separately in [LEARNING_DIAGNOSTICS.md](LEARNING_DIAGNOSTICS.md). '
        'The tables in this report preserve the original experimental protocol.',
        '',
        '## Protocol and scope',
        '',
        'Runs use fixed synthetic dataset seeds with independent model initialization '
        'seeds 0, 1, and 2. All architectures receive identical examples and sampled '
        'training indices within a configuration. Checkpoints are selected by '
        'validation accuracy (earliest wins ties); the selected checkpoint is then '
        'evaluated on an unseen graph/problem partition. Test results were not used '
        'to alter these training configurations. Values below are mean ± sample '
        'standard deviation across initialization seeds, not confidence intervals '
        'over independent test datasets.',
        '',
        'The sandbox hides the GPU, so initial experiments use CPU FP32. '
        'An approved execution outside the sandbox additionally validated all '
        'four architectures across three seeds in BF16 on an NVIDIA GeForce '
        'RTX 4070 Ti SUPER with 16 GB VRAM. The full 8-layer, width-256 GPU '
        'configuration and FP16 fallback were not run. Some CPU experiments '
        'shared resources; timing does not establish a hardware-efficiency ranking.',
        '',
        '## Results',
    ]
    groups = [('smoke_comparison', 'Four-model graph smoke test: 40 steps, 1–2 hops'),
              ('gpu_smoke', 'GPU BF16 graph smoke test: 40 steps, 1–2 hops'),
              ('smoke_compute', 'Graph smoke test with a matched estimated-compute cap'),
              ('phase1', 'Phase 1: one-hop graph learning, 1,200 steps'),
              ('recall_smoke', 'Associative recall smoke test: four classes, four pairs')]
    for directory, title in groups:
        runs = []
        for path in sorted((root / directory).glob('*/test.json')):
            result = json.loads(path.read_text())
            run = json.loads((path.parent / 'run.json').read_text())
            with (path.parent / 'history.csv').open() as f:
                history = list(csv.DictReader(f))
            runs.append((result, run, history))
        if not runs:
            continue
        text += ['', f'### {title}', '',
                 '| Architecture | Seeds | Parameters | Positions | Test accuracy (%) | Best validation (%) | Final train loss | Steps | Consumed estimated GFLOPs |',
                 '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for architecture in ('causal', 'scratchpad', 'shifted', 'bidirectional'):
            items = [r for r in runs if r[0]['architecture'] == architecture]
            if not items:
                continue
            accuracy = [r[0]['metrics']['accuracy'] for r in items]
            validation = [max(float(x['validation_accuracy']) for x in r[2]) for r in items]
            losses = [float(r[2][-1]['train_loss']) for r in items]
            parameters = ', '.join(str(x) for x in sorted({r[1]['parameters'] for r in items}))
            positions = ', '.join(str(x) for x in sorted({r[1]['sequence_positions'] for r in items}))
            steps = ', '.join(str(x) for x in sorted({r[0]['step'] for r in items}))
            cost = statistics.mean(r[0]['train_flops_estimate'] / 1e9 for r in items)
            text.append(f'| {architecture} | {len(items)} | {parameters} | {positions} | '
                        f'{mean_std(accuracy, True)} | {mean_std(validation, True)} | '
                        f'{mean_std(losses, digits=4)} | {steps} | {cost:.3f} |')
    text += ['',
             'The short graph runs stay close to 50% chance. In Phase 1, the causal '
             'model can fit its finite training set while test performance remains '
             'weak. SCT has slower, inconsistent training-loss reduction at this '
             'budget. Correct gradients and stable finite losses do not imply '
             'successful held-out reasoning. The Phase 1 learning/generalization '
             'milestone is therefore incomplete as a scientific result.',
             '',
             'Recall smoke results exceed the 25% chance rate in some configurations, '
             'but these tiny, short runs do not measure depth-dependent information '
             'loss. The constraint and carry generators have exact-label unit tests; '
             'they do not yet have substantive training comparisons.',
             '', '## GPU practicality smoke measurements', '',
             'These tiny models fit comfortably in device memory and train with '
             'finite BF16 losses. Timing includes initialization/warmup effects '
             'in the training steps and desktop GPU contention; it is not a '
             'performance ranking. Peak allocated bytes exclude other processes '
             'and the CUDA allocator reserved pool. The full-size proposed '
             'model still requires a separate memory/performance validation.', '',
             '| Architecture | CUDA elapsed seconds, 40 steps | Examples/s | Peak allocated MiB |',
             '|---|---:|---:|---:|']
    for architecture in ('causal', 'scratchpad', 'shifted', 'bidirectional'):
        hardware = [json.loads(p.read_text()) for p in
                    sorted((root / 'gpu_smoke').glob(f'{architecture}_seed*/run.json'))]
        if hardware:
            text.append(f"| {architecture} | {mean_std([x['gpu_seconds'] for x in hardware])} | "
                        f"{mean_std([x['examples_per_second'] for x in hardware])} | "
                        f"{mean_std([x['peak_vram_bytes'] / 2**20 for x in hardware])} |")
    text += ['', '## Ordering intervention', '']
    order_runs = []
    for path in sorted((root / 'phase1').glob('*/test_orderings.json')):
        order_runs.append(json.loads(path.read_text()))
    if order_runs:
        text += ['Each selected Phase 1 model was evaluated on four random '
                 'serializations per held-out graph/query. No additional training '
                 'or checkpoint selection was performed. Changing the number of '
                 'orderings changes the deterministically sampled set as well as '
                 'replicating each query, so compare disagreement within this '
                 'intervention, not a difference against the original test accuracy.', '',
                 '| Architecture | Test accuracy (%) | Problems with prediction disagreement (%) |',
                 '|---|---:|---:|']
        for architecture in ('causal', 'shifted'):
            items = [r for r in order_runs if r['architecture'] == architecture]
            if items:
                text.append(f"| {architecture} | {mean_std([r['metrics']['accuracy'] for r in items], True)} | "
                            f"{mean_std([r['metrics']['ordering_disagreement'] for r in items], True)} |")
    else:
        text.append('No ordering intervention artifacts are present.')
    text += ['', 'At near-chance accuracy, lower disagreement can result from '
             'nearly constant predictions. It is not evidence of better '
             'order-independent reasoning.']
    text += ['', '## Architecture validation', '',
             'Tests demonstrate that later input tokens cannot affect earlier '
             'slots within an individual causal block. With SCT, the perturbation '
             'frontier moves left one slot per inter-block shift. A scratchpad '
             'is input-independent at insertion and first gains context in its '
             'next block. Retained states, original embeddings, all blocks, and '
             'scratchpads receive gradients. Sequence length stays fixed, including '
             'when the number of transitions exceeds the original length. '
             'A dropout-enabled CPU interrupted run reproduces uninterrupted '
             'weights and losses exactly after restoring optimizer/scheduler/RNG state.',
             '',
             '[Causal information flow](results/information_flow_causal.png) · '
             '[SCT information flow](results/information_flow_shifted.png)',
             '', '## Compute and fairness', '',
             'The architectures share exactly the same transformer block design '
             'and core parameter count at each width/depth. Total parameters '
             'differ by their learned workspace/readout vectors; the tables report '
             'the difference. This is not an exact-total-parameter study. '
             'Appended scratchpads process more positions, whereas SCT preserves '
             'input length. The matched-compute smoke study stops each model '
             'under the same estimated budget, allowing a remainder smaller '
             'than one batch step. It does not match measured device FLOPs.',
             '',
             'Estimated FLOPs count dense attention and linear multiply-adds '
             '(multiply-add = two operations), approximate backward at twice '
             'forward, and exclude normalization/activation/softmax/optimizer '
             'operations. Fused causal kernels can skip masked attention work. '
             'The optional operator profiler reports a partial recognized FLOP '
             'count with coverage limitations, not a measurement of total '
             'executed hardware FLOPs. No claim of equal actual GPU compute '
             'is supported. Reported experiment cost includes all steps, even '
             'when an earlier checkpoint was selected.',
             '', '## Figures and structured artifacts', '',
             'The plotter emits means and standard deviations, plus source '
             'counts in `plot_data.json`. A one-point length/depth plot is a '
             'record of an evaluated configuration, not a scaling result.', '',
             '- [Graph accuracy by reasoning depth](results/smoke_plots/reasoning_depth.png)',
             '- [Validation accuracy by training steps](results/phase1_plots/steps.png)',
             '- [Validation accuracy by estimated compute](results/smoke_compute_plots/compute.png)',
             '- [Accuracy by input slots](results/plots/input_length.png)',
             '- [Accuracy by transformer depth](results/plots/transformer_depth.png)',
             '- [Recall accuracy by queried position](results/recall_plots/queried_position.png)',
             '- [All run summaries](results/plots/summary.csv)',
             '',
             'Run directories also contain `config.yaml`, `run.json`, `history.csv`, '
             'validation/test JSON, per-example predictions, and local checkpoints.',
             '', '## Limitations and next experiments', '',
             'The trained graph family uses two isomorphic disconnected directed '
             'cycle components and random vertex relabelings. Held-out labeled '
             'graphs are distinct, but their topologies can be isomorphic. Exact '
             'density and endpoint-degree matching block elementary shortcuts; '
             'they do not rule out component-membership or reverse-path shortcuts. '
             'Directed shortest-path length is not proven to equal the number '
             'of required neural reasoning steps. A more general random directed '
             'graph generator with exact endpoint-degree matching is implemented '
             'and tested, but has not been used for a training study here.',
             '',
             'Current results do not resolve the proposed reasoning/compression '
             'tradeoff. The next experiments should first establish robust '
             'above-chance validation learning with independent dataset seeds '
             'and broader graph families, then compare hop/depth/content-length '
             'generalization, slot-position recall, and ordering sensitivity '
             'across at least three model seeds. GPU profiling and actual '
             'hardware compute accounting are required before efficiency '
             'claims. Large scaling runs were intentionally not launched.',
             '',
             'Shared/zero scratchpads, larger shifts, and both positional modes '
             'are implemented and tested; systematic ablation studies are not '
             'included. Retained original-input access, gated compression, learned '
             'representation probes, controlled arithmetic carry strata, and '
             'complete arithmetic answer generation remain future work.', '']
    Path(output).write_text('\n'.join(text))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', default='results')
    parser.add_argument('--output', default='RESEARCH_REPORT.md')
    args = parser.parse_args()
    report(args.results, args.output)
