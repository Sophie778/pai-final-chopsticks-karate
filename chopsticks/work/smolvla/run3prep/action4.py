"""10 Hz DART labels. The two unused rotation components are zero in the teacher."""
import numpy as np

T, H, STRIDE = 140, 20, 10
SCENES = range(51_000_000, 51_000_020)
FORMAT = "v4-chunk-relative-xyz-rvec-absolute-hand-20"


def targets(action):
    """Cumulative pose in world axes from this window's start. Fingers remain absolute."""
    out = action.copy()
    out[..., :6] = np.cumsum(action[..., :6], axis=-2, dtype=np.float64)
    return out


def increments(target):
    out = target.copy()
    out[..., :6] = np.diff(target[..., :6], axis=-2, prepend=0.)
    return out

# Concentrate some starts on the first four closed-loop decisions. Keep
# arbitrary offsets and the last inference at t=13 s in the training support.
STARTS = tuple(range(T-STRIDE+1)) + (0, 10, 20, 30)*20
