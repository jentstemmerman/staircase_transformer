import argparse

from src.training.trainer import load_config, train


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train a controlled transformer classification experiment')
    parser.add_argument('--config', default='configs/graph_exact_distance_per_example_sigreg.yaml')
    parser.add_argument('--output', default='results/graph_exact_distance_per_example_sigreg')
    parser.add_argument('--architecture', choices=['causal', 'scratchpad', 'shifted', 'bidirectional'])
    parser.add_argument('--seed', type=int)
    parser.add_argument('--resume', help='Trusted local last.pt; configuration must match exactly')
    args = parser.parse_args()
    config = load_config(args.config)
    if args.architecture:
        config['model']['architecture'] = args.architecture
    if args.seed is not None:
        config['training']['seed'] = args.seed
    train(config, args.output, args.resume)
