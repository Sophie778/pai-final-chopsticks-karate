"""Task-specific chopstick motions on top of the unmodified demo2 robot."""
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'sim/demo2'))
from chopsticks_env import ChopsticksEnv as V2, COLORS
from rollout import instruction
from helpers import ik


def smooth(t, a, b):
    """Minimum-jerk progress with zero velocity and acceleration at both ends."""
    s = min(1., max(0., (t-a)/(b-a)))
    return s*s*s*(10+s*(-15+6*s))


def turn(t):
    return smooth(t, 0, 1.4)*(1-smooth(t, 7.5, 10))


def forces(e):
    """Total normal force in N between each chopstick and the requested bean."""
    m, d = e.model, e.data
    bean = m.body_geomadr[e.ids[e.target]]
    rods = [m.geom(n).id for n in ('A', 'B')]
    f = np.zeros(2)
    wrench = np.empty(6)
    for j, pair in enumerate(d.contact.geom):
        if bean in pair:
            other = pair[0] if pair[1] == bean else pair[1]
            if other in rods:
                mj.mj_contactForce(m, d, j, wrench)
                f[rods.index(other)] += wrench[0]
    return f


class ChopsticksEnv(V2):
    """The initial scene, human grasp, physics step and task status are all v2."""

    opening = 1.85
    squeeze = -.085
    # Millimetres from the target's projection on the table to the centre
    # of the rounded end of the palm-side chopstick at closure, before yaw.
    x, y, z = 6.45, .1, 2.95

    def reset(self, **kwargs):
        result = super().reset(**kwargs)
        self.start = self.goal.copy()
        self.offset = self.data.site('tipA').xpos.copy()-self.start
        self.closed = self.path[7200, 7:27].copy()
        self.stroke = self.path[5600, 7:27]-self.closed
        # Extend the index and middle finger stroke along the original
        # synergy. Keep both wrist axes fixed and the thumb excursion at v2.
        self.stroke[:2] = 0
        self.stroke[2:7] *= 1/self.opening
        self.aborted = False
        # The short axis of the ellipsoid is nearly perpendicular to
        # v2's pinch line. Both directions preserve the palm-side support.
        self.yaw = 83.
        if not self.reachable():
            self.yaw = -97.
            if not self.reachable():
                self.aborted = True
        return result

    def reachable(self):
        """Check both the pick and delivery arcs on independent IK data."""
        m = self.model
        kd = mj.MjData(m)
        kd.qpos[:] = self.data.qpos
        for k in range(1, 101):
            goal, _, _ = self.targets(k*.1)
            a = np.deg2rad(self.yaw)*turn(k*.1)
            q = np.empty(4)
            mj.mju_mulQuat(q, np.array([np.cos(.5*a), 0., 0., np.sin(.5*a)]), self.gquat)
            v, err = ik(m, kd, goal, q, iters=12)
            margin = min(min(v-m.jnt_range[:7, 0]), min(m.jnt_range[:7, 1]-v))
            if err > 1e-5 or margin < .02:
                return False
            mj.mj_forward(m, kd)
            if any(m.body(m.geom_bodyid[g]).name.startswith('link') for g in kd.contact.geom.flat):
                return False
        return True

    def teacher(self, obs):
        t = (self.steps+1)*self.dt
        # Gate the start of the lift. The independent replay never calls
        # this function and does not inherit this feedback.
        if self.steps == 150 and min(forces(self)) <= 1e-4:
            self.aborted = True
        if self.aborted:
            return np.r_[np.zeros(6), self.hand_goal].astype(np.float32)
        goal, rot, hand = self.targets(t)
        return np.r_[goal-self.goal, [0., 0., rot], hand].astype(np.float32)

    def targets(self, t):
        opening = self.opening*smooth(t, .3, 1.3)
        closing = smooth(t, 2.2, 2.9)
        release = smooth(t, 4.7, 5.3)
        g = opening+(self.squeeze-self.opening)*closing+(1.-self.squeeze)*release
        hand = self.closed+self.stroke*g

        xy = self.initial_xy+(np.array([.038, 0])-self.initial_xy)*smooth(t, 3.3, 4.4)
        lift = 58*smooth(t, 3, 3.75)-56.5*smooth(t, 3.95, 4.7)
        # Translate the palm by approximately half of tip B's swing so the
        # two tips close around the centre. Stop the shift before squeezing.
        mid = max(0., g-.04)
        a = np.array([self.x+3*mid, self.y-1.08*mid,
                      self.z+lift+.4*release+60*smooth(t, 6.5, 7.4)])
        u = turn(t)
        angle = np.deg2rad(self.yaw)*u
        c, s = np.cos(angle), np.sin(angle)
        r = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        hover = np.r_[xy, .5]+r@(a*.001-self.offset)
        hover[2] += .035*(1-smooth(t, 1.4, 2.1))
        goal = (r@self.start)*(1-u)+hover*u
        rot = np.deg2rad(self.yaw)*(u-turn(t-.02))
        hand -= self.stroke*smooth(t, 8, 10)
        return goal, rot, hand


def create(i):
    """Fixed benchmark layout. For other seeds use ChopsticksEnv.reset."""
    seed = 7000000+i
    e = ChopsticksEnv(count=int(np.random.default_rng(seed).integers(3, 7)))
    e.pixels = False
    e.reset(seed=seed, options={'instruction': instruction(COLORS[i%3])})
    return e
