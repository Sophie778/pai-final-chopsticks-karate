"""make_start_bank.py REFERENCE POLICY OUT [N]: run the first-move policy from frame 0 and record its states at the seam."""
import step2_runtime, sys, functools, weights_io
import numpy as np, jax, jax.numpy as jp
from brax.training.agents.ppo import networks
from brax.training.acme import running_statistics
from train_step2 import factory
from heian_env import HeianEnv
n = int(sys.argv[4]) if len(sys.argv) > 4 else 256
e = HeianEnv(sys.argv[1], 'data/unitree_g1/scene.xml', rsi=False, randomize=True, recipe='bm', pd_mode='bm_stiff', stiff_hz=20., body_tracking=True, com_tracking=True, kime_speed_scale=4., collision_proxy='v3', kime_weight=2., hand_position_weight=1.)
h = (512, 256, 128); net = factory(e.observation_size, e.action_size, preprocess_observations_fn=running_statistics.normalize, policy_hidden_layer_sizes=h, value_hidden_layer_sizes=h)
act = networks.make_inference_fn(net)(weights_io.load(sys.argv[2]), deterministic=True)
def one(key):
    s = e.reset(key)
    def f(c, _): s, fell = c; s = e.step(s, act(s.obs, key)[0]); return (s, fell | s.info['fallen']), None
    (s, fell), _ = jax.lax.scan(f, (s, jp.array(False)), None, length=e.seam); d = s.pipeline_state
    return d.qpos, d.qvel, s.info['previous'], s.info['phase'], fell
q, v, a, ph, fell = map(np.array, jax.jit(functools.partial(jax.lax.map, one, batch_size=32))(jax.random.split(jax.random.PRNGKey(1000), n)))
ok = ~fell; assert (ph == e.seam).all()
np.savez_compressed(sys.argv[3], qpos=q[ok], qvel=v[ok], previous=a[ok])
r = np.array(e.q[e.seam]); print('kept', ok.sum(), 'of', n, '| root spread cm', (100*q[ok, :3].std(0)).round(1), 'offset cm', (100*(q[ok, :3].mean(0)-r[:3])).round(1), '| joint spread deg max', np.degrees(q[ok, 7:].std(0).max()).round(1), '| speed', np.abs(v[ok, :3]).mean(0).round(3))
