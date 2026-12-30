"""Weights as plain .npz arrays (no pickle): observation statistics, policy network and value network."""
import numpy as np


def save(path, params):
    stats, *nets = params; a = {f'normalizer/{k}': np.asarray(getattr(stats, k)) for k in ('mean', 'std', 'summed_variance', 'std_eps')}
    a['normalizer/count'] = np.array([stats.count.hi, stats.count.lo], np.uint32)
    for name, net in zip(('policy', 'value'), nets):
        for layer, v in net['params'].items():
            for k, x in v.items(): a[f'{name}/{layer}/{k}'] = np.asarray(x)
    with open(path, 'wb') as f: np.savez(f, **a)


def load(path):
    from brax.training.acme.running_statistics import RunningStatisticsState
    from brax.training.types import UInt64
    with np.load(path, allow_pickle=False) as z: a = {k: z[k] for k in z.files}
    stats = RunningStatisticsState(count=UInt64(*a.pop('normalizer/count')), **{k: a.pop(f'normalizer/{k}') for k in ('mean', 'std', 'summed_variance', 'std_eps')})
    nets = {'policy': {'params': {}}, 'value': {'params': {}}}
    for k, x in a.items(): name, layer, leaf = k.split('/'); nets[name]['params'].setdefault(layer, {})[leaf] = x
    return stats, nets['policy'], nets['value']
