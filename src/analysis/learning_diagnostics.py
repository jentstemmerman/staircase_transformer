"""Report follow-up learnability checks without replacing the initial study."""
import argparse
import csv
import json
from pathlib import Path
import statistics


def generate(results='results', output='LEARNING_DIAGNOSTICS.md'):
    root = Path(results)
    main = root / 'phase1_edge_tokens_validation'
    runs = [json.loads(p.read_text()) for p in sorted(main.glob('*/test.json'))]
    text = ['# Graph learnability diagnostics', '',
            'The original Phase 1 runs execute correctly but do not generalize: '
            'training loss can approach zero while validation accuracy stays '
            'near the balanced task’s 50% chance rate. Increasing the number '
            'of repetitions of the same examples did not solve this problem. '
            'Architecture unit tests alone were insufficient to establish '
            'that the training setup was a useful learning benchmark.', '',
            '## Structured edge retrieval check', '',
            'The follow-up configuration `configs/phase1_edge_tokens.yaml` keeps '
            'the same 8-vertex, 8-edge cycle graph family and held-out graph '
            'partitions, but uses two changes: training-time query/edge-order '
            'augmentation, and one factorized token per directed edge. '
            'An edge token embeds as a source-vertex vector plus a separate '
            'destination-vertex vector. The query pair uses the same factors. '
            'There is no learned vector per vertex pair or graph. '
            'One-hop reachability becomes explicit edge retrieval; this '
            'does not test multi-hop reasoning.', '',
            'The sequence is eight edge tokens followed by QUERY and the query '
            'pair token: 10 slots total. Both architectures have width 64, '
            'four blocks, four heads, MLP width 128, and current-slot RoPE. '
            'AdamW uses the same schedule and 1,500-step budget. Each run has '
            '512 training graphs (1,024 base examples), 64 validation graphs '
            '(128 examples), and 64 test graphs (128 examples). Training '
            'resamples queries and edge ordering only within its graph partition; '
            'validation/test inputs stay fixed. No training vertex relabeling '
            'can map a graph into a held-out partition.', '',
            'The SCT definition is unchanged: independent input-free scratchpad '
            'insertion after each non-final block, constant sequence length, '
            'and final rightmost classification. The causal model retains both '
            'input query endpoint factors at the readout. SCT must learn to transfer query and '
            'task information to its scratchpads. This may affect optimization; '
            'the current experiment does not isolate that effect from compression.', '',
            '### Selected-checkpoint test results', '',
            'Selection uses validation accuracy only. Test evaluation happens '
            'after selection. CPU FP32 results are shown; this follow-up was '
            'not validated on CUDA. ± denotes sample standard deviation across '
            'initialization seeds, with a single fixed dataset seed.', '',
            '| Architecture | Seeds | Mean test accuracy (%) |',
            '|---|---:|---:|']
    for architecture in ('causal', 'shifted'):
        values = [r['metrics']['accuracy'] * 100 for r in runs if r['architecture'] == architecture]
        if values:
            std = statistics.stdev(values) if len(values) > 1 else 0
            text.append(f'| {architecture} | {len(values)} | {statistics.mean(values):.2f} ± {std:.2f} |')
    text += ['', '| Architecture | Seed | Test accuracy (%) | Selected step | Predictions 0 / 1 |',
             '|---|---:|---:|---:|---:|']
    for result in runs:
        counts = result['metrics'].get('prediction_counts', {})
        text.append(f"| {result['architecture']} | {result['seed']} | "
                    f"{100 * result['metrics']['accuracy']:.2f} | {result['checkpoint_step']} | "
                    f"{counts.get('0', 0)} / {counts.get('1', 0)} |")
    text += ['',
             'This establishes learning only for configurations whose held-out '
             'accuracy rises clearly above chance. An SCT run at chance, including '
             'a nearly constant predictor, remains a failed learning run. '
             'It must not be described as fixed because the code runs or '
             'architecture tests pass. These results do not support an SCT '
             'advantage or a general statement about deeper/larger SCTs.', '',
             'The encoding halves sequence length relative to the original flat '
             'vertex-token setup and changes the available input representation. '
             'Compare architectures within the new protocol; do not compare '
             'raw accuracy or FLOPs across the two protocols as evidence '
             'of an architectural improvement.', '',
             '## Other diagnostic variants', '',
             'These exploratory runs were selected/inspected using validation '
             'only; they are not recommended as established learning fixes. '
             'Rows marked partial were stopped before the planned budget; '
             'only the last completed logging interval is reported. '
             'All rows below use initialization seed 0.', '',
             '| Variant | Model | Last logged step | Best validation (%) | Last train accuracy (%) | Status |',
             '|---|---|---:|---:|---:|---|']
    variants = [('phase1_augmented_validation', 'query/order augmentation, flat input'),
                ('phase1_structured_validation', 'augmentation + edge markers'),
                ('graph_learning_control_validation', 'two-edge marker control, width 32'),
                ('graph_typed_control_validation', 'two-edge role control, width 32'),
                ('phase1_edge_query_validation', 'edge tokens + extra query type tag')]
    for directory, description in variants:
        for path in sorted((root / directory).glob('*/history.csv')):
            with path.open() as f:
                rows = list(csv.DictReader(f))
            if not rows:
                continue
            run = json.loads((path.parent / 'run.json').read_text())
            step = int(rows[-1]['step'])
            status = 'complete' if step == run['planned_steps'] else 'partial'
            architecture = path.parent.name.split('_seed')[0]
            accuracy = float(rows[-1]['train_accuracy']) * 100
            best = max(float(r['validation_accuracy']) for r in rows) * 100
            text.append(f'| {description} | {architecture} | {step} | {best:.2f} | {accuracy:.2f} | {status} |')
    text += ['',
             'The query-type-tag variant adds a label-independent type factor '
             'to distinguish questions from graph facts, while keeping endpoint '
             'factors shared. Adding that parameter also changes random '
             'initialization of subsequent modules. The single-seed comparison '
             'therefore does not isolate a causal effect of the tag.', '',
             '## Reproduce and inspect', '', '```bash',
             'python3 benchmark.py compare \\',
             '  --config configs/phase1_edge_tokens.yaml \\',
             '  --output results/my_edge_comparison \\',
             '  --architectures causal shifted --seeds 0 1 2 --evaluate-test', '',
             'python3 -m src.analysis.plotting \\',
             '  --results results/my_edge_comparison --output results/my_edge_plots', '',
             'python3 -m src.analysis.learning_diagnostics', '```', '',
             'The original configs and previous results are preserved. Use a '
             'new output directory. The new configuration is a diagnostic '
             'comparison with observed limitations, not a promise that SCT learns.', '',
             'Training output distinguishes batch training accuracy from fixed '
             'validation accuracy and prints both losses. Test output reports '
             'overall accuracy and hop strata. Evaluation JSON includes '
             '`prediction_counts`, per-label accuracy, and `confusion_matrix` '
             '(rows = true labels, columns = predictions). A score around 50% '
             'with almost all predictions in one class is not useful reasoning.', '',
             '[Validation curves](results/edge_tokens_plots/steps.png) · '
             '[Training versus validation loss](results/edge_tokens_plots/loss.png) · '
             '[Training accuracy](results/edge_tokens_plots/training_accuracy.png)', '',
             'Next work should separate readout/query-transfer optimization from '
             'compression, including appended-scratchpad and bidirectional '
             'controls under this same encoding, before moving to multiple '
             'hops or claiming architectural efficiency.', '']
    Path(output).write_text('\n'.join(text))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', default='results')
    parser.add_argument('--output', default='LEARNING_DIAGNOSTICS.md')
    args = parser.parse_args()
    generate(args.results, args.output)
