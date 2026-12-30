"""Native MuJoCo counterpart of HeianEnv. Each worker owns one mutable model."""
from pathlib import Path
import os
import sys
import types

os.environ["JAX_PLATFORMS"] = "cpu"
import jax
import jax.numpy as jp
import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / "data/unitree_g1/scene.xml"
REFERENCE = ROOT / "reference/move12.npz"
# Avoid step2_runtime's work/ writes and two-thread settings.
sys.path.insert(0, str(ROOT / "scripts"))
sys.modules.setdefault("step2_runtime", types.SimpleNamespace(ROOT=ROOT))
from heian_env import HeianEnv, WEIGHTS
from train_step2 import factory
import weights_io
from step4_recipe import apply_pd

ENV_CHANGED = "環境が変わった。cpu_env.py の移植を更新せよ"


def check_env(reference=REFERENCE, scene=SCENE, **options):
    # Native MuJoCo integrates in double precision. Match it for this probe
    # only. With float32 MJX we observed joint speed differences of ~1e-3.
    with jax.enable_x64(True):
        _compare_observations(CpuEnv(reference, scene, **options))


def _compare_observations(cpu):
    """Compare independent seed-zero rollouts before loading any checkpoint."""
    source = cpu.training
    if source.action_size != cpu.m.nu:
        raise SystemExit(f"{ENV_CHANGED} (action: {source.action_size} vs {cpu.m.nu})")
    state = jax.jit(source.reset)(jax.random.PRNGKey(0))
    step = jax.jit(source.step)
    obs = cpu.reset(0)
    zero = np.zeros(source.action_size, np.float64)
    for tick in range(4):
        if tick:
            state = step(state, zero)
            obs = cpu.step(zero)
        expected = np.asarray(state.obs)
        if expected.shape != obs.shape or obs.shape != (source.observation_size,):
            raise SystemExit(f"{ENV_CHANGED} (step {tick}: {expected.shape} vs {obs.shape}, "
                             f"observation_size={source.observation_size})")
        obs_error = np.max(np.abs(expected - obs))
        reward_error = abs(float(state.reward) - cpu.reward)
        if bool(state.done) != cpu.done or bool(state.info["fallen"]) != cpu.fallen:
            raise SystemExit(ENV_CHANGED)
        if state.metrics.keys() != cpu.metrics.keys():
            raise SystemExit(f"{ENV_CHANGED} (metric keys)")
        differences = {k: abs(float(v) - cpu.metrics[k]) for k, v in state.metrics.items()}
        error = np.max([obs_error, reward_error, *differences.values()])
        print("metric_err", {k: float(v) for k, v in differences.items()}, file=sys.stderr)
        print(f"seed=0 step={tick} obs={obs.size} action={zero.size} obs_err={obs_error:.9g} reward_err={reward_error:.9g} max_abs={error:.9g}",
              file=sys.stderr, flush=True)
        if not np.isfinite(error) or error > 1e-4:
            raise SystemExit(ENV_CHANGED)


@jax.jit(static_argnames=("n", "rsi", "randomize"))
def initial(key, n, rsi, randomize, poses):
    k1, k2, k3, k4 = jax.random.split(key, 4)
    i = jax.random.randint(k1, (), 0, n-1) if rsi else jp.array(0)
    noise = jax.random.uniform(k2, (poses.shape[1]-7,), minval=-.015, maxval=.015)*randomize
    mass = 1. + randomize*jax.random.uniform(k3, (), minval=-.05, maxval=.05)
    friction = 1. + randomize*jax.random.uniform(k4, (), minval=-.1, maxval=.1)
    return i, poses[i].at[7:].add(noise), mass, friction


def load_policy(path, env, **sizes):
    if path is None:
        return lambda obs, seed, k: np.zeros(env.action_size, np.float32)
    from brax.training.agents.ppo import networks
    from brax.training.acme import running_statistics
    params = weights_io.load(path)
    net = factory(env.observation_size, env.action_size,
                  preprocess_observations_fn=running_statistics.normalize, **sizes)
    infer = jax.jit(networks.make_inference_fn(net)(params, deterministic=True))
    return lambda obs, seed, k: np.asarray(infer(obs, jax.random.PRNGKey(seed*1000+k))[0])


class CpuEnv:
    dt = .02

    def __init__(self, reference=REFERENCE, scene=SCENE, randomize=True, rsi=False,
                 *, full_collision=False, **options):
        self.training = HeianEnv(reference, scene, randomize=randomize, rsi=rsi, **options)
        source = self.training
        self.dtype = np.float64 if jax.config.x64_enabled else np.float32
        self.action_size = self.training.action_size
        self.observation_size = self.training.observation_size
        self.randomize, self.rsi = randomize, rsi
        m = self.m = mj.MjModel.from_xml_path(str(scene))
        self.action_scale = apply_pd(m, options.get('pd_mode') or source.recipe,
                                     options.get('stiff_hz', 20.)).astype(self.dtype)
        self.floor, self.ids = source.floor, source.ids
        if not full_collision:
            m.geom_contype[:] = source.m.geom_contype
            m.geom_conaffinity[:] = source.m.geom_conaffinity
        self.proxies = source.proxies
        # MJX implicitfast uses the affine velocity derivative even when
        # actuator forces saturate. G1 has one unit transmission per hinge.
        assert m.opt.integrator == mj.mjtIntegrator.mjINT_IMPLICITFAST
        assert m.ntendon == 0 and m.nu == m.nv-6
        assert np.array_equal(m.actuator_trnid[:, 0], np.arange(1, m.nu+1))
        assert np.all(m.actuator_gear[:, 0] == 1)
        self.matrix = np.empty((m.nv, m.nv))
        self.damping = m.dof_damping.copy()
        self.damping[6:] -= m.actuator_biasprm[:, 2]
        self.damping *= m.opt.timestep
        self.nsub = round(self.dt/m.opt.timestep)
        assert np.isclose(self.nsub*m.opt.timestep, self.dt)
        self.alpha = np.arange(self.nsub, dtype=self.dtype)[:, None]/self.nsub
        self.limits = m.jnt_range[1:].T.astype(self.dtype)
        self.base = [a.astype(self.dtype) for a in
                     (m.body_mass, m.body_inertia, m.geom_friction[:, 0])]
        self.n, self.poses = source.n, source.q
        self.q, self.contacts = np.asarray(source.q), np.asarray(source.contacts)
        self.vel, self.kime = np.asarray(source.vel), np.asarray(source.kime)
        self.kime_hands = np.asarray(source.kime_hands)
        self.target_offset = (None if getattr(source, 'target_offset', None) is None
                              else np.asarray(source.target_offset, np.float64))
        self.phase_angle = (None if getattr(source, 'phase_angle', None) is None
                            else np.asarray(source.phase_angle, np.float64))
        if source.com_tracking:
            self.com = np.asarray(source.com)
            self.robot = m.body_rootid == 1
        self.all_pos = np.asarray(source.all_pos)
        self.d = mj.MjData(m)

    def reset(self, seed):
        i, q, mass, friction = initial(jax.random.PRNGKey(seed), self.n,
                                       self.rsi, self.randomize, self.poses)
        self.phase = int(i)
        self.mass, self.friction = self.dtype(mass), self.dtype(friction)
        m, d = self.m, self.d
        # Like model.replace, leave XML-derived solver constants unchanged.
        m.body_mass[:] = self.base[0]*self.mass
        m.body_inertia[:] = self.base[1]*self.mass
        m.geom_friction[:, 0] = self.base[2]*self.friction
        mj.mj_resetData(m, d)
        d.qpos[:] = q
        if self.training.rsi_velocity:
            d.qvel[:] = self.vel[self.phase]
        d.ctrl[:] = d.qpos[7:]
        mj.mj_forward(m, d)
        self.previous = np.zeros(self.action_size, self.dtype)
        self.fallen = self.done = False
        self.metrics = dict.fromkeys((*self.training.weights, 'position_mm'), 0.)
        self.reward = 0.
        return self._obs()

    def _obs(self):
        d, i = self.d, self.phase
        phase = self.dtype(2*np.pi*i/(self.n-1) if self.phase_angle is None else self.phase_angle[i])
        future = self.q[np.minimum(i+np.array([1, 5, 10]), self.n-1)]
        future[:, :3] -= d.qpos[:3]
        inv = d.qpos[3:7]*[1., -1., -1., -1.]
        rot = np.empty(4)
        for pose in future:
            mj.mju_mulQuat(rot, inv, pose[3:7].astype(float))
            pose[3:7] = rot
        return np.concatenate(([np.sin(phase), np.cos(phase)], d.qpos[7:],
                               d.qvel[6:], -d.xmat[1, 6:], d.qvel[3:6],
                               future.ravel(), self.previous)).astype(self.dtype)

    def _integrate(self):
        """MJX forward.implicit with native dynamics and position integration."""
        m, d = self.m, self.d
        mj.mj_forward(m, d)
        mj.mj_fullM(m, d, self.matrix)
        self.matrix.flat[::m.nv+1] += self.damping
        acc = np.linalg.solve(self.matrix, d.qfrc_smooth+d.qfrc_constraint)
        d.qvel[:] += m.opt.timestep*acc
        mj.mj_integratePos(m, d.qpos, d.qvel, m.opt.timestep)
        d.qacc_warmstart[:] = d.qacc
        d.time += m.opt.timestep

    def _com(self):
        # Native subtree_com uses the XML subtree mass even after reset
        # scales body_mass. MJX normalizes by the current sum of masses.
        return np.average(self.d.xipos[self.robot], axis=0,
                          weights=self.m.body_mass[self.robot])

    def step(self, action):
        m, d, i = self.m, self.d, self.phase
        j = min(i+1, self.n-1)
        a = np.clip(np.asarray(action, self.dtype), -1, 1)
        old = d.xpos[self.ids]
        if self.training.com_tracking:
            old_com = self._com()
        targets = (1-self.alpha)*self.q[i, 7:] + self.alpha*self.q[j, 7:] + self.action_scale*a
        if self.target_offset is not None:
            targets = targets + (1-self.alpha)*self.target_offset[i] + self.alpha*self.target_offset[j]
        for ctrl in np.clip(targets, *self.limits):
            d.ctrl[:] = ctrl
            self._integrate()
        mj.mj_forward(m, d)
        feet = np.zeros(2, bool)
        for c in d.contact:
            if c.dist < 0 and self.floor in c.geom:
                feet |= self.ids[2:4] == m.geom_bodyid[c.geom1+c.geom2-self.floor]
        v = (d.xpos[self.ids]-old)/self.dt
        delta = d.xpos[1:]-self.all_pos[j]
        source = self.training
        hand = source.kime_index
        speed2 = np.sum(v[hand]**2)
        if source.kime_window == 'v2':
            error2 = np.sum(delta[self.ids[hand]-1]**2)
            kime = .5*np.exp(-4*speed2) + .5*np.exp(-100*error2)
        else:
            # Two-move clips switch the kime hand at the seam (MJX: kime_hands[j]).
            speed2 = np.sum(v[int(self.kime_hands[j])]**2)
            kime = np.exp(-source.kime_speed_scale*(speed2 + source.kime_torso_weight*np.sum(v[4]**2)))
        terms = dict(
            self_collision=float(self.proxies.penalty(d)),
            joint=np.exp(-4*np.mean((d.qpos[7:]-self.q[j, 7:])**2)),
            position=np.exp(-40*np.mean(delta[self.ids-1]**2)),
            orientation=np.exp(-10*(1-np.dot(d.qpos[3:7], self.q[j, 3:7])**2)),
            velocity=np.exp(-.1*np.mean((d.qvel-self.vel[j])**2)),
            contact=np.mean(feet == self.contacts[j]),
            slip=np.sum(np.sum(v[2:4, :2]**2, axis=1)*feet),
            smooth=np.mean((a-self.previous)**2),
            torque=np.mean(d.actuator_force**2),
            kime=kime if self.kime[j] else 0.)
        if source.hand_position_weight:
            hand_error2 = np.sum((d.xpos[self.ids[:2]]-self.all_pos[j][self.ids[:2]-1])**2, axis=1)
            terms['hand_position'] = np.mean(np.exp(-hand_error2/.05**2)) if self.kime[j] else 0.
        if source.com_tracking:
            com = self._com()
            vel_error = ((com-old_com) - (self.com[j]-self.com[i]))/self.dt
            terms.update(com_position=np.exp(-np.sum((com-self.com[j])**2)/.1**2),
                         com_velocity=np.exp(-np.sum(vel_error**2)/.2**2))
        if source.body_tracking:
            terms.update({k: float(value) for k, value in source.body_tracking_terms(d, j).items()})
        self.reward = sum(source.weights[k]*x for k, x in terms.items())
        self.metrics = dict(terms, position_mm=1000*np.mean(np.linalg.norm(delta, axis=1)))
        self.fallen = source.native_fallen(d)
        self.done = self.fallen or j >= self.n-1
        self.phase, self.previous = j, a
        return self._obs()
