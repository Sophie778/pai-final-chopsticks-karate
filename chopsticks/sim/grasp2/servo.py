"""DART trajectory with horizontal image feedback before closing."""
import numpy as np
from control import Controller
from relative import STEPS, measure
from vision5 import COLORS, detect


class Servo(Controller):
    def refine(self, k, rgb, pos, axes, fovy, tips, rods):
        mid = tips.mean(axis=0)
        if k == STEPS[0]:
            self.hover = mid.copy()
        f = .5*rgb.shape[0]/np.tan(np.deg2rad(.5*fovy))
        data = measure(rgb, self.color, pos, axes, f, tips, rods, self.hover[2]-mid[2])
        record = dict(step=k, used=False)
        if data is not None:
            record.update(data)
            # Express each correction relative to the first wrist observation,
            # accounting for motion already executed since that observation.
            shift = mid[:2]-self.hover[:2]+.001*np.array(data['error_mm'])
            if not self.sightings or np.linalg.norm(shift-np.median(self.sightings, axis=0)) < .003:
                self.sightings.append(shift)
                self.pick_xy = self.anchor + np.median(self.sightings, axis=0)
                record.update(used=True)
        record['shift_mm'] = ((self.pick_xy-self.anchor)*1000).tolist()
        return record


def start(rgb, j, home, yaw, start_pos, offset, closed, stroke):
    dets = detect(rgb)
    c, xy, uv, _ = dets[j]
    servo = Servo(xy, c, home, yaw, start_pos, offset, closed, stroke)
    return servo, dict(pick=xy.tolist(), uv=uv.tolist(), detected=COLORS[c], n=len(dets), index=j)
