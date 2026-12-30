"""Independent home, with demo3's causal DART controller and demo2's physics."""
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sim/demo3"))
from dart_teacher import ChopsticksEnv as DartEnv
from teacher import turn, instruction, COLORS, ik
from chopsticks_env import BaseEnv, PALETTE, sample_layout, perturb, quat
from helpers import collisions

HOME = np.array([-.023, 0., .555])  # midpoint of the tips, world metres
GUESS = np.array([-.32, 1.46, 2.10, -1.70, .35, 1.15, 1.49])


def rotation(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def yaw_quat(a, base):
    q = np.empty(4)
    mj.mju_mulQuat(q, np.array([np.cos(.5*a), 0., 0., np.sin(.5*a)]), base)
    return q


class ChopsticksEnv(DartEnv):
    def __init__(self, width=224, count=3):
        super().__init__(width, count)
        spaces = self.observation_space.spaces
        spaces["teacher_state"] = spaces["state"]
        spaces["state"] = spaces["qpos"]

    def observe(self):
        obs = super().observe()
        obs["teacher_state"] = obs["state"]
        obs["state"] = obs["qpos"].copy()
        return obs

    def reset(self, *, seed=None, options=None):
        if seed is None:
            seed = int(self.np_random.integers(2**31))
        count = int(np.random.default_rng(seed).integers(3, 7))
        if count != len(self.ids):
            pixels = self.pixels
            self.close()
            self.__init__(self.width, count)
            self.pixels = pixels
        # No call to demo2.reset or select_initial: even the redundant arm
        # joints must be decided without examining the pick or delivery path.
        home_seed = (options or {}).get("home_seed", seed)
        rng = np.random.default_rng([home_seed, 4, 20261221])
        self.home = HOME + rng.uniform(-1, 1, 3)*[.02, .02, .01]
        self.home_yaw = np.deg2rad(rng.uniform(-10., 10.))
        result = BaseEnv.reset(self, seed=seed, options=options)
        self.start = self.goal.copy()
        self.offset = rotation(-self.home_yaw) @ (self.data.site("tipA").xpos-self.start)
        self.closed = self.raw[7200, 7:27].copy()
        self.stroke = self.raw[5600, 7:27]-self.closed
        self.stroke[:2] = 0
        self.stroke[2:7] /= self.opening
        self.aborted = False
        self.yaw = 83.
        if not self.reachable():
            self.yaw = -97.
            self.aborted = not self.reachable()
        self.delay = 0.
        self.retry = None
        self.events = []
        self.anchor = self.initial_xy.copy()
        self.correction = np.zeros(3)
        self.reset_prediction()
        return result

    @property
    def initial_xy(self):
        return self.pick_xy

    def reset_task(self, options):
        m, d = self.model, self.data
        ref = self.raw[1200]
        d.qpos[7:32] = ref[34:59]
        d.ctrl[7:] = self.hand_goal = ref[7:27].copy()
        # Compute the rigid tip offset at the original hand posture by FK.
        d.qpos[:7] = GUESS
        mj.mj_forward(m, d)
        forearm = m.body("rh_forearm").id
        local = d.xmat[forearm].reshape(3, 3).T @ (self.midpoint()-d.xpos[forearm])
        self.gquat = yaw_quat(self.home_yaw, ref[30:34])
        offset = np.empty(3)
        mj.mju_rotVecQuat(offset, local, self.gquat)
        self.goal = self.home-offset
        self.prevq, self.initial_ik_score = ik(m, d, self.goal, self.gquat, GUESS, iters=150)
        self.prevv = np.zeros(7)
        self.lifted = False

        # Same RNG, draw order and initial free-joint poses as demo2.
        self.color = next((c for c in COLORS if f"the {c} bean" in self.instruction), None)
        if self.color is None:
            raise ValueError("unsupported instruction")
        rng = self.np_random
        count = int(rng.integers(3, 7))
        layout = sample_layout(rng, count)
        self.colors = rng.permutation(np.r_[np.arange(3), rng.integers(3, size=count-3)])
        self.target = int(np.flatnonzero(self.colors == COLORS.index(self.color))[0])
        self.pick_xy = layout[self.target].copy()
        for i, (bid, adr) in enumerate(zip(self.ids, self.adr)):
            m.geom_rgba[m.body_geomadr[bid]] = PALETTE[self.colors[i]]
            d.qpos[adr:adr+3] = np.r_[layout[i], .50325]
            d.qpos[adr+3:adr+7] = ref[62:66]
        self.kd.qpos[:] = d.qpos
        mj.mj_forward(m, d)
        if self.initial_ik_score > 1e-6 or collisions(m, d):
            raise RuntimeError(f"IK home: {self.initial_ik_score}, {collisions(m,d)}")
        # Wrist extrinsics are defined from the actual home, never the target.
        m.cam_pos[:], m.cam_quat[:] = self.camera_defaults
        cid = m.camera("wrist").id
        R = d.xmat[forearm].reshape(3, 3)
        back = np.array([.08, -.12, .12])
        m.cam_pos[cid] = R.T @ (self.midpoint()+back-d.xpos[forearm])
        back /= np.linalg.norm(back)
        right = np.cross([0, 0, 1], back)
        right /= np.linalg.norm(right)
        m.cam_quat[cid] = quat(R.T @ np.column_stack([right, np.cross(back, right), back]))
        for i in range(m.ncam):
            m.cam_pos[i] += perturb(rng)*rng.uniform(-.01, .01)
            dq = np.empty(4)
            mj.mju_axisAngle2Quat(dq, perturb(rng), np.deg2rad(rng.uniform(-2, 2)))
            mj.mju_mulQuat(m.cam_quat[i], m.cam_quat[i].copy(), dq)
        rgb = rng.uniform([.32, .35, .42], [.54, .56, .64])
        for name in ("table", "table_solid"):
            m.geom(name).rgba[:3] = rgb
        intensity = rng.uniform(.40, .55)
        m.vis.headlight.ambient[:] = .5*intensity
        m.light_specular[:] = .25*intensity
        m.light_diffuse[:] = .9*intensity
        m.vis.headlight.diffuse[:] = .8*intensity
        m.light_pos[0] = [rng.uniform(-.6, .6), rng.uniform(-1.3, -.6), 2]
        direction = np.array([0., 0., .5])-m.light_pos[0]
        m.light_dir[0] = direction/np.linalg.norm(direction)

    def midpoint(self):
        return (self.data.site("tipA").xpos+self.data.site("tipB").xpos)*.5

    def targets(self, t):
        # Interpolate in tip space while rotating the forearm around the tips.
        # At u=1 the pose, fingers and all subsequent phases are v3's.
        goal, rot, hand = super().targets(t)
        u = turn(t)
        if u < 1.:
            r = rotation(np.deg2rad(self.yaw)*u)
            delta = self.home_yaw*(1-u)
            # Undo v3's rotation of the start about the world origin.
            home_arm = self.home+rotation((np.deg2rad(self.yaw)-self.home_yaw)*u)@(self.start-self.home)
            goal += (home_arm-r@self.start)*(1-u)
            goal += u*r@(self.offset-rotation(delta)@self.offset)
        rot -= self.home_yaw*(u-turn(t-self.dt))
        return goal, rot, hand

    def reachable(self):
        kd = mj.MjData(self.model)
        kd.qpos[:] = self.data.qpos
        for k in range(1, 101):
            t = .1*k
            goal, _, _ = self.targets(t)
            q = yaw_quat((np.deg2rad(self.yaw)-self.home_yaw)*turn(t), self.gquat)
            v, err = ik(self.model, kd, goal, q, iters=12)
            limits = self.model.jnt_range[:7]
            if err > 1e-5 or np.min(np.minimum(v-limits[:, 0], limits[:, 1]-v)) < .02:
                return False
            mj.mj_forward(self.model, kd)
            if any(self.model.body(self.model.geom_bodyid[g]).name.startswith("link")
                   for g in kd.contact.geom.flat):
                return False
        return True
