"""Causal glue and independent trace scoring; this module never imports torch."""
import hashlib
import json
import os
from pathlib import Path
import re
import numpy as np

COLORS = ('red', 'green', 'white')
MODES = ('point', 'wrong', 'centroid', 'run3')
APPROACH = 70
RELEASE = 180  # capture's 3.0 + 0.60 seconds
END = 700


def instruction(color):
    return f'pick up the {color} bean and put it on the plate'


def color_from_text(text):
    found = re.fullmatch(r'pick up the (red|green|white) bean and put it on the plate', text)
    if found is None:
        raise ValueError('unsupported color instruction')
    return COLORS.index(found[1])


def tasks(stage, scenes=10):
    assert stage in ('dev', 'final') and 1 <= scenes <= (5 if stage == 'dev' else 10)
    base = 62160000 if stage == 'dev' else 62150000
    return [dict(i=3*j+c, seed=base+j, color=c, task=instruction(color))
            for j in range(scenes) for c, color in enumerate(COLORS)]


def timeline(mode, steps=END, blend_steps=0):
    a = 'controller' if mode == 'centroid' else 'SmolVLA-point' if mode in ('point','wrong') else 'SmolVLA-run3'
    spans = [(0, APPROACH, a, 'approach'), (APPROACH, RELEASE, 'controller', 'recenter-descend-grasp'),
             (RELEASE, RELEASE+blend_steps, 'mixed', 'carry-handover'),
             (RELEASE+blend_steps, END, 'SmolVLA-run3', 'carry-release')]
    return [dict(start_s=round(l*.02,8), end_s=round(min(r,steps)*.02,8), actor=actor, phase=phase)
            for l,r,actor,phase in spans if l < min(r,steps)]


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix('.pending')
    with tmp.open('w') as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    tmp.replace(path)


def save_trial(path, row, **arrays):
    path = Path(path)
    tmp = path.with_suffix('.pending')
    with tmp.open('wb') as f:
        np.savez_compressed(f, row=json.dumps(row, allow_nan=False), **arrays)
        f.flush(); os.fsync(f.fileno())
    tmp.replace(path)


def read_trial(path):
    with np.load(path, allow_pickle=False) as f:
        return json.loads(str(f['row'])), {k:f[k] for k in f.files if k != 'row'}


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def score(xyz, colors, wanted):
    """Only this side receives simulator bean truth. Same individual must lift and finish on plate."""
    xyz, colors = np.asarray(xyz), np.asarray(colors)
    assert xyz.ndim == 3 and np.isfinite(xyz).all()
    valid = colors == wanted
    lifted = (xyz[:,:,2] > .550).any(axis=0)
    on = (np.linalg.norm(xyz[:,:,:2]-[.038,0], axis=2) < .018) & (abs(xyz[:,:,2]-.50325) < .004)
    wrong = np.flatnonzero(on[:,~valid].any(axis=1))
    success = len(xyz) == END and not len(wrong) and bool((on[-1] & lifted & valid).any())
    outcome = ('success' if success else 'wrong_plate' if len(wrong) else 'wrong_lift'
               if (lifted & ~valid).any() else 'post_lift' if (lifted & valid).any() else 'no_lift')
    return dict(success=success, outcome=outcome, lifted=np.flatnonzero(lifted).tolist(),
                correct_lift=bool((lifted & valid).any()), final_on=np.flatnonzero(on[-1]).tolist(),
                wrong_first_step=int(wrong[0])+1 if len(wrong) else None)


def jumps(previous, action, prev_ctrl=None, ctrl=None):
    d = np.asarray(action)-previous
    row = dict(delta26=d.tolist(), xyz_increment_change_mm=float(np.linalg.norm(d[:3])*1000),
               rotation_increment_change_rad=float(np.linalg.norm(d[3:6])),
               max_finger_change_rad=float(abs(d[6:]).max()),
               translation_step_mm=float(np.linalg.norm(action[:3])*1000))
    if ctrl is not None:
        row['actuator_delta27'] = (np.asarray(ctrl)-prev_ctrl).tolist()
        row['max_arm_actuator_jump_rad'] = float(abs(np.asarray(ctrl)[:7]-prev_ctrl[:7]).max())
        row['max_finger_actuator_jump_rad'] = float(abs(np.asarray(ctrl)[7:]-prev_ctrl[7:]).max())
    return row


def substep_jumps(trace,step):
    trace = np.asarray(trace)
    if trace.ndim != 2 or len(trace)<2: return None
    dt = np.diff(trace[:,1])
    edges = np.flatnonzero((trace[1:,0] == step) & (trace[:-1,0] < step) & (dt>1e-10) & (dt<=.001))
    if not len(edges): return None
    j = int(edges[0])
    d = abs(trace[j+1,2:]-trace[j,2:])
    return dict(dt_s=float(dt[j]),arm_ctrl_rad=float(d[:7].max()),
                finger_ctrl_rad=float(d[7:27].max()),arm_ik_target_rad=float(d[27:].max()))


class Expansion:
    """eval5's 10 Hz chunk-relative xyz/rvec, absolute hand -> 50 Hz, including 4-row last block."""
    def __init__(self, hand):
        self.slope = np.zeros(26)
        self.history = np.zeros((3,26))
        self.hand = np.asarray(hand).copy()

    def expand(self, chunk, n):
        from action4 import increments
        from join import interpolate
        rows = increments(chunk[:n])
        hands = np.vstack((self.hand, rows[:,6:]))
        inc = np.column_stack((rows[:,:6], np.diff(hands,axis=0)))
        self.history = np.vstack((self.history,inc))[-3:]
        a,b,c = self.history
        estimate = (11*c-7*b+2*a)/6
        tol = np.maximum(1e-7,1e-3*np.max(abs(inc),axis=0))
        end = np.where((estimate*c > 0) & (abs(c)>tol),np.clip(estimate,-3*abs(c),3*abs(c)),0.)
        out = interpolate(rows,hands,inc,self.slope,end)
        self.slope,self.hand = end,hands[-1].copy()
        return out
