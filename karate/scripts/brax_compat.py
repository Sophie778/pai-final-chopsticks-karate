"""Brax 0.14.2's single removed JAX API, scoped to its PPO module.

Based on JAX's public migration recipe (stack a leading device axis):
https://docs.jax.dev/en/latest/migrate_pmap.html#drop-in-replacements
No site-packages files or global JAX attributes are changed.
"""
import jax
import jax.numpy as jp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec


def device_put_replicated(tree, devices):
    sharding = NamedSharding(Mesh(np.array(devices), ('replica',)),
                             PartitionSpec('replica'))
    return jax.tree.map(
        lambda value: jax.device_put(jp.stack([value] * len(devices)), sharding), tree)


class _PPOJax:
    device_put_replicated = staticmethod(device_put_replicated)

    def __getattr__(self, name):
        return getattr(jax, name)


def install(ppo):
    if not hasattr(jax, 'device_put_replicated'):
        ppo.jax = _PPOJax()
