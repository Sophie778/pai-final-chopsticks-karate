"""One wide colour-only wrist acquisition, level recenter, then unchanged v2."""
import numpy as np
from servo import Servo
from relative_capture import measure
from teacher import smooth

RADIUS = .030
PAUSE = 30  # 0.60 s at 50 Hz; no extension to the environment's 14 s limit
ACQUIRE = 70
MOVE_SECONDS = .48


class Capture(Servo):
    def acquire(self, rgb, pos, axes, fovy, tips, rods):
        f = .5*rgb.shape[0]/np.tan(np.deg2rad(.5*fovy))
        data = measure(rgb, self.color, pos, axes, f, tips, rods, 0., RADIUS)
        self.coarse_origin = self.pick_xy.copy()
        self.coarse_delta = np.zeros(2) if data is None else np.array(data['error_mm'])*.001
        return dict(step=ACQUIRE, phase='wide', used=data is not None,
                    **(data or {}), shift_mm=(1000*self.coarse_delta).tolist())

    def action(self, k, goal, hand_goal, tip):
        if k < ACQUIRE:
            return super().action(k, goal, hand_goal, tip)
        if k >= ACQUIRE+PAUSE:
            return super().action(k-PAUSE, goal, hand_goal, tip)
        self.steps = k
        self.goal, self.hand_goal = goal, hand_goal
        err = self.disturbance()
        self.pick_xy = self.coarse_origin + self.coarse_delta*smooth(
            (k+1-ACQUIRE)*self.dt, 0., MOVE_SECONDS)
        wanted, _, hand = self.motion(1.4)
        command = wanted.copy()
        if self.sent is not None:
            command += .66*(self.goal-self.wanted)
        self.wanted = wanted
        action = np.r_[command-self.goal-err[:3], 0., 0., 0., hand-err[3:]].astype(np.float32)
        self.sent = np.r_[self.goal+action[:3], action[6:]]
        return action

    def finish_recenter(self):
        self.pick_xy = self.coarse_origin+self.coarse_delta
        self.anchor = self.pick_xy.copy()
        self.sightings = []
