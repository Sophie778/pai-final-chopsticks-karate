"""Fixed overview. Wrist extrinsics and v4 scene randomization are untouched."""
import numpy as np
from color_env import ChopsticksEnv as V4
from home_env import quat


def zoom(m):
    cam = m.camera('overview')
    angle = np.deg2rad(14.)
    back = np.array([0., -np.cos(angle), np.sin(angle)])
    right = np.array([1., 0., 0.])
    cam.pos[:] = [.004, -.190, .603]
    cam.quat[:] = quat(np.column_stack([right, np.cross(back, right), back]))
    m.cam_fovy[cam.id] = 47.


class ChopsticksEnv(V4):
    def reset_task(self, options):
        super().reset_task(options)
        zoom(self.model)


def margin(e, points):
    """Minimum distance to an image edge in pixels. Negative means clipped."""
    cam = e.data.camera('overview')
    local = (np.asarray(points) - cam.xpos) @ cam.xmat.reshape(3, 3)
    assert np.all(local[..., 2] < 0)
    scale = 112 / np.tan(np.deg2rad(e.model.cam_fovy[cam.id]/2))
    return float(112 - scale*np.max(np.abs(local[..., :2]/local[..., 2:])))


def framing(e):
    # The four corners bound the entire circular plate.
    plate = [[x, y, z] for x in (.015, .061) for y in (-.023, .023) for z in (.5000, .5002)]
    return dict(plate=margin(e, plate), palm=margin(e, e.data.body('rh_palm').xpos),
                tips=margin(e, [e.data.site(k).xpos for k in ('tipA', 'tipB')]))


def mask(e, camera):
    ren = e._renderer
    ren.enable_segmentation_rendering()
    try:
        ren.update_scene(e.data, camera=camera)
        seg = ren.render()
    finally:
        ren.disable_segmentation_rendering()
    import mujoco as mj
    return np.where(seg[..., 1] == mj.mjtObj.mjOBJ_GEOM, seg[..., 0], -1)


def pixels(e, ids):
    return [int((ids == g).sum()) for g in e.model.body_geomadr[e.ids]]


def visible(e, ids):
    m = e.model
    names = [m.body(b).name for b in m.geom_bodyid]
    rods = {k: m.geom(k).id for k in ('A', 'B')}
    hand = [i for i, n in enumerate(names) if n.startswith('rh_') and i not in rods.values()]
    return dict(plate=int((ids == m.geom('plate').id).sum()),
                hand=int(np.isin(ids, hand).sum()),
                **{k: int((ids == g).sum()) for k, g in rods.items()})
