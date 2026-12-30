import numpy as np
import mujoco
from helpers import ik, collisions


def select_initial(e, seed):
    m, d = e.model, e.data
    a = e.path
    # Same collision-free initial IK selection as sim/arm/run.py.
    rng = np.random.default_rng(seed + 100)
    best = None
    score = 1e9
    for k in range(240):
        guess = (
            np.array([0, -0.4, 0, -2.4, 0, 2.5, 0.785])
            if k == 0
            else rng.uniform(m.jnt_range[:7, 0] + 0.1, m.jnt_range[:7, 1] - 0.1)
        )
        q, err = ik(m, d, a[1200, :3], a[1200, 3:7], guess, iters=150)
        start = q.copy()
        errors = []
        ncon = 0
        margin = 10.0
        if err > 1e-5:
            continue
        for ix in [1200, 3200, 5599, 9199, 13199]:
            q, err = ik(m, d, a[ix, :3], a[ix, 3:7], iters=150)
            mujoco.mj_forward(m, d)
            errors.append(err)
            ncon += len(collisions(m, d))
            margin = min(
                margin, float(np.min(np.minimum(q - m.jnt_range[:7, 0], m.jnt_range[:7, 1] - q)))
            )
        value = (
            max(errors) * 1e4
            + ncon * 100
            + max(0, 0.05 - margin) * 10
            + np.linalg.norm(start - guess) * 0.001
        )
        if value < score:
            best = start
            score = value
        if max(errors) < 1e-5 and ncon == 0 and margin > 0.05:
            break
    if best is None or score > 1:
        raise RuntimeError(f"IK {seed}: {score}")
    d.qpos[:7] = best
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    e.kd.qpos[:] = d.qpos
    e.prevq = best.copy()
    e.prevv = np.zeros(7)
    return score
