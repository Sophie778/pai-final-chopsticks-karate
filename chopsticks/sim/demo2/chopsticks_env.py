"""Panda chopstick demo. Physics comes unchanged from the audited arm model."""

import sys, copy
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from gymnasium import spaces

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "shared"
sys.path.insert(0, str(BUNDLE if BUNDLE.exists() else Path.home() / "pai-oyo2-shared"))
from env.base import BaseEnv
from helpers import ik, quat
from initialization import select_initial

PALETTE = np.array([[0.85, 0.04, 0.03, 1], [0.04, 0.7, 0.08, 1], [0.95, 0.95, 0.9, 1]])


def sample_layout(rng, count):
    points = []
    for _ in range(10000):
        p = rng.uniform([-0.039, -0.040], [-0.007, 0.040])
        if all(np.linalg.norm(p - q) >= 0.018 for q in points):
            points.append(p)
            if len(points) == count:
                return np.array(points)
    raise RuntimeError("layout sampling failed")


def perturb(rng):
    axis = rng.normal(size=3)
    return axis / np.linalg.norm(axis)


COLORS = ("red", "green", "white")


class ChopsticksEnv(BaseEnv):
    def __init__(self, width=224, count=3):
        tree = ET.parse(ROOT / "work/arm/model_10.xml")
        root = tree.getroot()
        wb = root.find("worldbody")
        template = wb.find("body[@name='bean']")
        for i in range(count):
            color = str(i)
            b = template if i == 0 else copy.deepcopy(template)
            if i:
                for e in b.iter():
                    if e.get("name"):
                        e.set("name", e.get("name") + "_" + color)
                b.set("name", "bean_" + color)
                wb.append(b)
            b.find("geom").set("conaffinity", "2")
        for x in [-0.05, 0.05]:
            for y in [-0.05, 0.05]:
                ET.SubElement(
                    wb,
                    "geom",
                    type="box",
                    size=".006 .006 .25",
                    pos=f"{x} {y} .225",
                    rgba=".35 .25 .15 1",
                    contype="0",
                    conaffinity="0",
                )
        # Flush plate marking: same analytic support plane and contact parameters.
        ET.SubElement(
            wb,
            "geom",
            name="plate",
            type="cylinder",
            size=".023 .0001",
            pos=".038 0 .5001",
            rgba=".65 .75 .95 1",
            contype="0",
            conaffinity="0",
        )
        back = np.array([1.2, -1.4, 0.9])
        back /= np.linalg.norm(back)
        right = np.cross([0, 0, 1], back)
        right /= np.linalg.norm(right)
        camq = quat(np.column_stack([right, np.cross(back, right), back]))
        campos = np.array([0, 0.08, 0.38]) + back * 2.1
        ET.SubElement(
            wb,
            "camera",
            name="overview",
            pos=" ".join(map(str, campos)),
            quat=" ".join(map(str, camq)),
            fovy="45",
        )
        ET.SubElement(
            wb.find(".//body[@name='rh_forearm']"),
            "camera",
            name="wrist",
            pos="0 -.06 .02",
            xyaxes="1 0 0 0 0 1",
            fovy="70",
        )
        if BUNDLE.exists():
            for mesh in root.findall(".//mesh[@file]"):
                mesh.set("file", str(ROOT / mesh.get("file")))
        xml = ET.tostring(root, encoding="unicode")
        super().__init__(
            mujoco.MjModel.from_xml_string(xml),
            ("overview", "wrist"),
            "pick up the red bean and put it on the plate",
            spaces.Box(-np.inf, np.inf, (25,), np.float32),
            width=width,
            height=width,
            frame_skip=40,
            max_steps=700,
        )
        # Lighting-only adjustment: software EGL otherwise spends most time
        # casting shadows from the full robot mesh for both small cameras.
        self.model.light_castshadow[:] = False
        self.raw = np.load(ROOT / "work/arm/reference/target_10_00.npz")["rows"]
        self.kd = mujoco.MjData(self.model)
        self.ids = [
            self.model.body(n).id for n in ["bean"] + [f"bean_{i}" for i in range(1, count)]
        ]
        self.adr = [int(self.model.jnt_qposadr[self.model.body_jntadr[b]]) for b in self.ids]
        self.hand_order = [self.model.actuator(i).name for i in range(7, 27)]
        self.robot_nq = self.adr[0]
        self.observation_space.spaces["qpos"] = spaces.Box(
            -np.inf, np.inf, (self.robot_nq,), np.float32
        )
        self.camera_defaults = (self.model.cam_pos.copy(), self.model.cam_quat.copy())
        self.pixels = True

    def observe(self):
        # Object free-joint coordinates belong only to the privileged teacher state.
        return dict(
            state=self.teacher_state(),
            images=self.render() if self.pixels else {},
            qpos=self.data.qpos[: self.robot_nq].astype(np.float32).copy(),
        )

    def reset(self, *, seed=None, options=None):
        if seed is None:
            seed = int(self.np_random.integers(2**31))
        count = int(np.random.default_rng(seed).integers(3, 7))
        if count != len(self.ids):
            pixels = self.pixels
            self.close()
            self.__init__(self.width, count)
            self.pixels = pixels
        super().reset(seed=seed, options=options)
        self.initial_ik_score = select_initial(self, seed)
        return self.observe(), self._info(False, "")

    def reset_task(self, options):
        self.color = next((c for c in COLORS if f"the {c} bean" in self.instruction), None)
        if self.color is None:
            raise ValueError("unsupported instruction")
        rng = self.np_random
        count = int(rng.integers(3, 7))
        layout = sample_layout(rng, count)
        self.colors = rng.permutation(np.r_[np.arange(3), rng.integers(3, size=count - 3)])
        self.target = int(np.flatnonzero(self.colors == COLORS.index(self.color))[0])
        for i, bid in enumerate(self.ids):
            self.model.geom_rgba[self.model.body_geomadr[bid]] = PALETTE[self.colors[i]]
        a = self.raw.copy()
        a[:, :7] = a[:, 27:34]
        p = layout[self.target]
        delta = np.r_[p - self.raw[1200, 59:61], 0.5]
        a[:, :3] += delta
        self.path = a
        d = self.data
        m = self.model
        d.qpos[7:39] = self.raw[1200, 34:66]
        for i, adr in enumerate(self.adr):
            d.qpos[adr : adr + 3] = np.r_[layout[i], 0.50325]
            d.qpos[adr + 3 : adr + 7] = self.raw[1200, 62:66]
        d.ctrl[7:] = a[1200, 7:27]
        q, e = ik(
            m, d, a[1200, :3], a[1200, 3:7], np.array([0, -0.4, 0, -2.4, 0, 2.5, 0.785]), iters=200
        )
        self.kd.qpos[:] = d.qpos
        self.prevq = q.copy()
        self.prevv = np.zeros(7)
        self.place_drop = None
        self.hand_goal = a[1200, 7:27].copy()
        self.goal = a[1200, :3].copy()
        self.gquat = a[1200, 3:7].copy()
        self.lifted = False
        mujoco.mj_forward(m, d)
        m.cam_pos[:], m.cam_quat[:] = self.camera_defaults
        cid = m.camera("wrist").id
        bid = m.body("rh_forearm").id
        R = d.xmat[bid].reshape(3, 3)
        center = (d.site("tipA").xpos + d.site("tipB").xpos) / 2
        position = center + np.array([0.08, -0.12, 0.12])
        back = position - center
        back /= np.linalg.norm(back)
        right = np.cross([0, 0, 1], back)
        right /= np.linalg.norm(right)
        m.cam_pos[cid] = R.T @ (position - d.xpos[bid])
        m.cam_quat[cid] = quat(R.T @ np.column_stack([right, np.cross(back, right), back]))
        # Visual parameters stay fixed throughout an episode.
        for i in range(m.ncam):
            m.cam_pos[i] += perturb(rng) * rng.uniform(-0.01, 0.01)
            dq = np.empty(4)
            mujoco.mju_axisAngle2Quat(dq, perturb(rng), np.deg2rad(rng.uniform(-2, 2)))
            mujoco.mju_mulQuat(m.cam_quat[i], m.cam_quat[i].copy(), dq)
        rgb = rng.uniform([0.32, 0.35, 0.42], [0.54, 0.56, 0.64])
        for name in ("table", "table_solid"):
            m.geom(name).rgba[:3] = rgb
        intensity = rng.uniform(0.40, 0.55)
        m.vis.headlight.ambient[:] = 0.5 * intensity
        m.light_specular[:] = 0.25 * intensity
        m.light_diffuse[:] = 0.9 * intensity
        m.vis.headlight.diffuse[:] = 0.8 * intensity
        # Point the spot at the table as the source moves.
        m.light_pos[0] = [rng.uniform(-0.6, 0.6), rng.uniform(-1.3, -0.6), 2]
        direction = np.array([0.0, 0.0, 0.5]) - m.light_pos[0]
        m.light_dir[0] = direction / np.linalg.norm(direction)

    def teacher_state(self):
        # xyz and color index for six slots (-1 color marks padding), target slot.
        rows = np.zeros((6, 4), np.float32)
        rows[:, 3] = -1
        rows[: len(self.ids), :3] = self.data.xpos[self.ids]
        rows[: len(self.ids), 3] = self.colors
        return np.append(rows.ravel(), np.float32(self.target))

    def teacher(self, obs):
        k = min(1200 + (self.steps + 1) * self.frame_skip, 13199)
        row = self.path[k]
        goal = row[:3].copy()
        hand = row[7:27].copy()
        t = self.steps * self.dt
        if t >= 6:
            u = np.clip((t - 6) / 2, 0, 1)
            u = u * u * (3 - 2 * u)
            shift = np.array([0.038, 0]) - self.initial_xy
            goal = self.path[-1, :3] + np.r_[shift * u, 0]
            if t >= 8:
                if self.place_drop is None:
                    bid = self.ids[self.target]
                    gid = self.model.body_geomadr[bid]
                    radius = np.linalg.norm(
                        self.data.geom_xmat[gid].reshape(3, 3)[2] * self.model.geom_size[gid]
                    )
                    self.place_drop = float(self.data.xpos[bid, 2] - (0.5 + radius + 0.0001))
                v = np.clip((t - 8) / 0.8, 0, 1)
                v = v * v * v * (10 - 15 * v + 6 * v * v)
                goal[2] -= self.place_drop * v
            if t >= 9:
                v = np.clip((t - 9) / 1.6, 0, 1)
                v = v * v * (3 - 2 * v)
                hand = self.path[-1, 7:27] * (1 - v) + self.path[5000, 7:27] * v
            if t >= 11:
                v = np.clip((t - 11) / 0.6, 0, 1)
                v = v * v * v * (10 - 15 * v + 6 * v * v)
                goal[2] += 0.06 * v
            if t >= 11.6:
                u = np.clip((t - 11.6) / 2, 0, 1)
                u = u * u * u * (10 - 15 * u + 6 * u * u)
                goal = goal * (1 - u) + self.path[1200, :3] * u
        rot = np.empty(3)
        mujoco.mju_subQuat(rot, row[3:7], self.gquat)
        R = np.empty(9)
        mujoco.mju_quat2Mat(R, self.gquat)
        rot = R.reshape(3, 3) @ rot
        return np.r_[goal - self.goal, rot, hand].astype(np.float32)

    @property
    def initial_xy(self):
        return self.path[1200, :2] - self.raw[1200, 27:29] + self.raw[1200, 59:61]

    def apply_action(self, action):
        self.pending = action

    def step(self, action):
        # Substep interpolation and original bounded actuator feedforward.
        action = np.asarray(action, np.float32)
        if self._done or action.shape != (26,) or not np.isfinite(action).all():
            raise ValueError("invalid step")
        m, d = self.model, self.data
        start = self.goal.copy()
        target = start + action[:3]
        q0 = self.gquat.copy()
        dq = np.empty(4)
        mujoco.mju_axisAngle2Quat(
            dq, action[3:6] / max(np.linalg.norm(action[3:6]), 1e-15), np.linalg.norm(action[3:6])
        )
        q1 = np.empty(4)
        mujoco.mju_mulQuat(q1, dq, q0)
        for j in range(self.frame_skip):
            u = (j + 1) / self.frame_skip
            q = q0 * (1 - u) + q1 * u
            q /= np.linalg.norm(q)
            aq, e = ik(m, self.kd, start + (target - start) * u, q, iters=3)
            v = (aq - self.prevq) / m.opt.timestep
            acc = (v - self.prevv) / m.opt.timestep
            mass = np.zeros(m.nv)
            mass[:7] = acc
            ma = np.zeros(m.nv)
            mujoco.mj_mulM(m, d, ma, mass)
            d.ctrl[:7] = (
                aq
                + (d.qfrc_bias[:7] + ma[:7] - m.actuator_biasprm[:7, 2] * v)
                / m.actuator_gainprm[:7, 0]
            )
            d.ctrl[7:] = self.hand_goal * (1 - u) + action[6:] * u
            self.prevq = aq.copy()
            self.prevv = v.copy()
            mujoco.mj_step(m, d)
        self.hand_goal = action[6:].copy()
        self.goal = target
        self.gquat = q1
        self.steps += 1
        reward, success, reason = self.task_status()
        term = bool(success or reason)
        trunc = self.steps >= self.max_steps and not term
        self._done = term or trunc
        return self.observe(), reward, term, trunc, self._info(success, reason)

    def task_status(self):
        p = self.data.xpos[self.ids]
        self.lifted |= bool(p[self.target, 2] > 0.55)
        on = (np.linalg.norm(p[:, :2] - [0.038, 0], axis=1) < 0.018) & (
            abs(p[:, 2] - 0.50325) < 0.004
        )
        if any(on[i] for i in range(len(self.ids)) if self.colors[i] != self.colors[self.target]):
            return 0.0, False, "wrong_color"
        if self.steps * self.dt >= 14:
            ok = bool(on[self.target] and self.lifted)
            return float(ok), ok, "" if ok else ("drop" if self.lifted else "miss")
        return 0.0, False, ""
