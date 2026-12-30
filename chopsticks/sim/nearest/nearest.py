"""Capture that is never told a colour. At the hover it takes the bean nearest to the chopsticks."""
import numpy as np
from controller import Capture, ACQUIRE, RADIUS
from relative_capture import measure


class NearestCapture(Capture):
    def acquire(self, rgb, pos, axes, fovy, tips, rods):
        self.color = None  # whatever the caller set is discarded
        f = .5*rgb.shape[0]/np.tan(np.deg2rad(.5*fovy))
        found = [(d['distance_mm'], name, d) for name in ('red', 'green', 'white')
                 if (d := measure(rgb, name, pos, axes, f, tips, rods, 0., RADIUS)) is not None]
        self.coarse_origin = self.pick_xy.copy()
        if not found:
            self.coarse_delta = np.zeros(2)
            self.color = 'white'  # refine() needs some mask; recorded as unused below
            return dict(step=ACQUIRE, phase='wide', used=False, shift_mm=[0., 0.])
        _, self.color, data = min(found, key=lambda x: x[0])
        self.coarse_delta = np.array(data['error_mm'])*.001
        return dict(step=ACQUIRE, phase='wide', used=True, seen=self.color, candidates=len(found),
                    **data, shift_mm=(1000*self.coarse_delta).tolist())
