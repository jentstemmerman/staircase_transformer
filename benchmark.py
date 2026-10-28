"""Explicit test evaluation or a predeclared architecture/seed comparison."""
import argparse
import copy
import json
from pathlib import Path

import yaml

from src.training.trainer import evaluate_checkpoint, load_config, train
from src.analysis.generalization import diagnose_checkpoint


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    run = sub.add_parser('compare', help='Train a predeclared comparison; select on validation')
    run.add_argument('--config', default='configs/smoke.yaml')
    run.add_argument('--output', default='results/comparison')
    run.add_argument('--architectures', nargs='+', default=['causal', 'shifted'])
    run.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    run.add_argument('--evaluate-test', action='store_true', help='Evaluate each selected checkpoint once')
    evaluate = sub.add_parser('evaluate')
    evaluate.add_argument('--checkpoint', required=True)
    evaluate.add_argument('--split', choices=['train', 'validation', 'test'], default='test')
    evaluate.add_argument('--data-overrides', help='YAML mapping for declared length/hop/order interventions')
    evaluate.add_argument('--output')
    diagnose = sub.add_parser('diagnose', help='Frozen checkpoint: seen inputs, new queries, unseen graphs')
    diagnose.add_argument('--checkpoint', nargs='+', required=True, help='One or more trusted local checkpoints')
    diagnose.add_argument('--output', help='Output root; defaults to diagnostics beside each checkpoint')
    diagnose.add_argument('--max-examples', type=int, default=128, help='Maximum per set, even; actual matched counts may be lower')
    diagnose.add_argument('--diagnostic-seed', type=int, default=424242)
    diagnose.add_argument('--split', choices=['validation', 'test'], default='test', help='Unseen-graph split')
    diagnose.add_argument('--device', choices=['auto', 'cpu', 'cuda'], help='Override evaluation device')
    args = parser.parse_args()
    if args.command == 'diagnose':
        for checkpoint in args.checkpoint:
            diagnose_checkpoint(checkpoint, args.output, args.max_examples, args.diagnostic_seed,
                                args.split, args.device)
    elif args.command == 'evaluate':
        overrides = yaml.safe_load(Path(args.data_overrides).read_text()) if args.data_overrides else None
        print(json.dumps(evaluate_checkpoint(args.checkpoint, args.split, overrides, args.output), indent=2))
    else:
        base = load_config(args.config)
        for architecture in args.architectures:
            for seed in args.seeds:
                config = copy.deepcopy(base)
                config['model']['architecture'] = architecture
                config['training']['seed'] = seed
                output = Path(args.output) / f'{architecture}_seed{seed}'
                print(f'Training {architecture}, seed {seed}', flush=True)
                train(config, output)
                evaluate_checkpoint(output / 'best.pt', 'validation')
                if args.evaluate_test:
                    result = evaluate_checkpoint(output / 'best.pt', 'test')
                    print(f"TEST {architecture} seed={seed} accuracy={result['metrics']['accuracy']:.3f} "
                          f"loss={result['metrics']['loss']:.4f} "
                          f"selected_step={result['checkpoint_step']}", flush=True)
                    for group, metrics in sorted(result['metrics']['groups'].items()):
                        if group.startswith('hops='):
                            print(f"  {group} accuracy={metrics['accuracy']:.3f} n={metrics['count']}", flush=True)
