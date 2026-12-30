"""v4 with a visible teacher tie-break and a per-bean success test."""
import numpy as np
from home_env import ChopsticksEnv as HomeEnv, COLORS


def nearest(xy, origin, matches):
    slots = np.flatnonzero(matches)
    distances = np.linalg.norm(xy[slots] - origin, axis=1)
    # Treat horizontal distances within one micrometre of the minimum as tied.
    tied = slots[distances <= distances.min() + 1e-6]
    return int(min(tied, key=lambda j: tuple(xy[j])))


class ChopsticksEnv(HomeEnv):
    def reset_task(self, options):
        super().reset_task(options)
        xy = self.data.xpos[self.ids, :2]
        self.matches = self.colors == COLORS.index(self.color)
        self.target = nearest(xy, self.midpoint()[:2], self.matches)
        self.pick_xy = xy[self.target].copy()
        self.lifted_slots = np.zeros(len(self.ids), dtype=bool)

    def task_status(self):
        p = self.data.xpos[self.ids]
        self.lifted_slots |= self.matches & (p[:, 2] > .550)
        self.lifted = bool(self.lifted_slots.any())
        on = ((np.linalg.norm(p[:, :2] - [.038, 0], axis=1) < .018)
              & (np.abs(p[:, 2] - .50325) < .004))
        if np.any(on & ~self.matches):
            return 0., False, "wrong_color"
        if self.steps * self.dt >= 14:
            ok = bool(np.any(on & self.lifted_slots))
            return float(ok), ok, "" if ok else ("drop" if self.lifted else "miss")
        return 0., False, ""
