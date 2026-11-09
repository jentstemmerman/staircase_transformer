from .graph_reachability import GraphConfig, GraphReachability
from .tasks import TaskDataset
from .function_application import FunctionApplicationDataset


def make_dataset(config, split):
    task = config.get('task', 'graph')
    options = {k: v for k, v in config.items() if k != 'task'}
    if task == 'function_application':
        return FunctionApplicationDataset(options, split)
    if task == 'graph':
        relabel = options.pop('vertex_relabel_augmentation', False)
        if type(relabel) is not bool:
            raise ValueError('vertex_relabel_augmentation must be Boolean')
        dataset = GraphReachability(GraphConfig(**options), split)
        if relabel and split == 'train':
            from .vertex_relabel import VertexRelabeling
            return VertexRelabeling(dataset)
        return dataset
    return TaskDataset(task, options, split)
