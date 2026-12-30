"""Invisible body-local capsule proxies; no extra MJX solver contacts.

Dimensions (metres) follow the G1 collision mesh bounds. The torso proxy is
conservative, so native full-mesh evaluation remains the acceptance metric.
"""
import numpy as np
import jax.numpy as jp

# name, local centre-line endpoints, radius
CAPSULES = [
    ('torso_link', (0., 0., .06), (0., 0., .24), .075),
    ('pelvis', (0., 0., -.10), (0., 0., -.06), .065),
]
for side in ('left', 'right'):
    CAPSULES.extend([
        (side+'_hip_yaw_link', (-.015, 0., -.045), (-.075, 0., -.175), .045),
        (side+'_elbow_link', (.015, 0., -.005), (.145, 0., -.005), .032),
        (side+'_wrist_yaw_link', (0., 0., 0.), (.055, 0., 0.), .030),
    ])
# Exclude connected anatomical neighbours (including chains of tiny wrist and
# hip links). Arms vs trunk/legs, opposite arms and opposite thighs remain.
PAIRS = np.array([(a, b) for a in (3, 4, 6, 7) for b in (0, 1, 2, 5)]
                 + [(a, b) for a in (3, 4) for b in (6, 7)] + [(2, 5)])
# Opt-in upper arm and wrist bend proxies, calibrated against both references.
# Body-local mesh bounds.
CAPSULES_V2 = list(CAPSULES)
for side in ('left', 'right'):
    CAPSULES_V2.extend([
        (side+'_shoulder_yaw_link', (.020, -.015, -.110), (.020, -.015, -.055), .040),
        (side+'_wrist_pitch_link', (0., .015, 0.), (.045, .015, 0.), .026),
    ])
# Keep the original torso for original pairs: widening it would penalize the references.
CAPSULES_V2.append(('torso_link', (.020, 0., .06), (.020, 0., .24), .080))
PAIRS_V2 = np.concatenate([PAIRS, np.array([(12, i) for i in range(8,12)])])
# v3: v2 plus the shins. Without them a policy crossed its knees by 10 cm unseen (12/25).
CAPSULES_V3 = CAPSULES_V2 + [(side+'_knee_link', (.010, 0., -.020), (.010, 0., -.230), .040) for side in ('left', 'right')]
# 13/14 = left/right shin, 2/5 = left/right thigh: shin-shin and shin-opposite thigh.
PAIRS_V3 = np.concatenate([PAIRS_V2, np.array([(13, 14), (13, 5), (14, 2)])])

MARGIN = .005
PENALTY_SCALE = .02
V3_CAP = 3.


def segment_distance(p, q, r, s):
    """Exact segment distance, including parallel and degenerate segments.

    The minimum is either an interior stationary point or on one of the four
    boundaries. This vectorized candidate form avoids an iterative solver.
    """
    u, v, w = q-p, s-r, p-r
    dot = lambda a, b: jp.sum(a*b, axis=-1)
    aa, bb, cc = dot(u, u), dot(u, v), dot(v, v)
    dd, ee = dot(u, w), dot(v, w)
    det = aa*cc-bb*bb
    t = (bb*ee-cc*dd)/jp.maximum(det, 1e-12)
    z = (aa*ee-bb*dd)/jp.maximum(det, 1e-12)
    ts = jp.stack([jp.zeros_like(t), jp.ones_like(t),
                   jp.clip(-dd/jp.maximum(aa, 1e-12), 0, 1),
                   jp.clip((bb-dd)/jp.maximum(aa, 1e-12), 0, 1), t], -1)
    zs = jp.stack([jp.clip(ee/jp.maximum(cc, 1e-12), 0, 1),
                   jp.clip((ee+bb)/jp.maximum(cc, 1e-12), 0, 1),
                   jp.zeros_like(z), jp.ones_like(z), z], -1)
    distances = jp.sum((w[..., None, :]+ts[..., None]*u[..., None, :]
                        -zs[..., None]*v[..., None, :])**2, -1)
    valid = (det > 1e-12) & (t >= 0) & (t <= 1) & (z >= 0) & (z <= 1)
    distances = distances.at[..., 4].set(jp.where(valid, distances[..., 4], jp.inf))
    return jp.sqrt(jp.maximum(jp.min(distances, -1), 0.))


class CapsuleProxies:
    def __init__(self, model, mode="legacy"):
        capsules, pairs = {"legacy": (CAPSULES, PAIRS), "v2": (CAPSULES_V2, PAIRS_V2), "v3": (CAPSULES_V3, PAIRS_V3)}[mode]
        self.mode = mode
        self.capsules, self.pair_indices = capsules, pairs
        self.ids = np.array([model.body(c[0]).id for c in capsules])
        self.local = jp.array([[c[1], c[2]] for c in capsules])
        self.radii = jp.array([c[3] for c in capsules])
        self.pairs = jp.array(pairs)

    def clearances(self, data):
        rot = jp.asarray(data.xmat[self.ids]).reshape(-1, 3, 3)
        points = jp.asarray(data.xpos[self.ids])[:, None, :] + jp.einsum('bij,bkj->bki', rot, self.local)
        a, b = self.pairs.T
        return (segment_distance(points[a, 0], points[a, 1], points[b, 0], points[b, 1])
                - self.radii[a] - self.radii[b])

    def penalty(self, data):
        # Unit penalty per pair at 2 cm inside the safety margin. Summing keeps
        # a single deep intersection significant among all 21 pairs.
        deficit = jp.maximum(MARGIN-self.clearances(data), 0.)
        total = jp.sum((deficit/PENALTY_SCALE)**2)
        # v3 saturates: an unbounded penalty can exceed the tracking reward of a step,
        # and with no fall penalty that would pay the policy for falling early.
        return V3_CAP*(1-jp.exp(-total/V3_CAP)) if self.mode == "v3" else total
