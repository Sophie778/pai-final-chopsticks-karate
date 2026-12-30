"""Offline v2 metric fixed in DECISIONS.md (2026-12-22), at 50 Hz.

Speed at frame i is the displacement from i-1 to i divided by dt, for both
reference and rollout. Frame zero has no incoming interval and is excluded.
Missing windows are reported as null, never as a successful stop.
"""
import numpy as np


def reference_stop(positions, dt=.02):
    speed = np.linalg.norm(np.diff(positions, axis=0), axis=1) / dt
    suffix = np.logical_and.accumulate((speed < .1)[::-1])[::-1]
    indices = np.flatnonzero(suffix)
    if not len(indices):
        raise ValueError('Reference has no final speed interval below 0.1 m/s')
    return int(indices[0] + 1)


def measure(phases, speeds, errors_mm, stop, full):
    phases, speeds, errors_mm = map(np.asarray, (phases, speeds, errors_mm))
    peak = (phases >= stop-15) & (phases < stop)
    braking = (phases >= stop) & (phases <= stop+5)
    hold = (phases >= stop+5) & (phases <= stop+30)
    def complete(mask, lo, hi):
        return np.array_equal(phases[mask], np.arange(lo, hi+1))
    vp = float(np.max(speeds[peak])) if complete(peak, stop-15, stop-1) else None
    slow = float(np.min(speeds[braking])) if complete(braking, stop, stop+5) else None
    shake = error = None
    if complete(hold, stop+5, stop+30):
        ix = np.flatnonzero(hold)[np.argmax(speeds[hold])]
        shake, error = float(speeds[ix]), float(errors_mm[ix])
    return dict(t_stop=stop*.02, v_peak=vp, stop_min_speed=slow,
                shake_max_speed=shake, shake_hand_error_mm=error,
                kime_v2=bool(full and vp is not None and slow is not None
                             and shake is not None and slow <= .1*vp and shake <= .2))
