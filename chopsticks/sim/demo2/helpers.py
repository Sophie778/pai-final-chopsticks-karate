"""Pure helpers copied from the arm controller (no file I/O)."""

import numpy as np
import mujoco


def quat(R):
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, R.ravel())
    return q


def ik(m, d, target, q, seed=None, iters=80):
    if seed is not None:
        d.qpos[:7] = seed
    bid = m.body("rh_forearm").id
    jp = np.zeros((3, m.nv))
    jr = jp.copy()
    err = np.zeros(3)
    for _ in range(iters):
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mju_subQuat(err, q, d.xquat[bid])
        e = np.r_[target - d.xpos[bid], d.xmat[bid].reshape(3, 3) @ err]
        if np.linalg.norm(e) < 1e-7:
            break
        mujoco.mj_jacBody(m, d, jp, jr, bid)
        J = np.vstack([jp[:, :7], jr[:, :7]])
        delta = J.T @ np.linalg.solve(J @ J.T + np.eye(6) * 1e-5, e)
        d.qpos[:7] = np.clip(
            d.qpos[:7] + np.clip(delta, -0.15, 0.15),
            m.jnt_range[:7, 0] + 0.001,
            m.jnt_range[:7, 1] - 0.001,
        )
    return d.qpos[:7].copy(), float(np.linalg.norm(e))


def collisions(m, d):
    out = []
    for c in d.contact:
        bodies = [m.body(m.geom_bodyid[g]).name for g in c.geom]
        if (
            any(b.startswith("link") for b in bodies)
            or ("world" in bodies and any(b.startswith("rh_") for b in bodies))
        ) and c.dist < -0.00001:
            out.append((bodies, float(c.dist)))
    return out
