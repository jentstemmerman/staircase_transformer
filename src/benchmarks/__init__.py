from .graph_reachability import GraphConfig, GraphReachability
from .tasks import TaskDataset


def make_dataset(config, split):
    task = config.get('task', 'graph')
    options = {k: v for k, v in config.items() if k != 'task'}
    if task == 'graph':
        return GraphReachability(GraphConfig(**options), split)
    return TaskDataset(task, options, split)
