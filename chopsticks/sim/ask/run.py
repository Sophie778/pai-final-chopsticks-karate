"""End to end on new scenes: position read inside the model vs taken from outside (colour detection) vs none."""
import json, sys, time
from pathlib import Path
import evaluate as base  # must precede numpy: it sets up the two-thread limit
sys.path.insert(0, 'sim/first')
import numpy as np
from core import *
from nearest import NearestCapture
from bridge import BridgeCapture
from policy4 import CAMS
import new, codecpic, torch
from vision5 import detect, rule

OUT = base.OUT = Path('work/ask')
FORM = json.loads(Path('sim/final/form.json').read_text())  # chosen by test 19: a, b, c or d of sim/second/run.py
SHIFT = {'first': (1.4, 4.4)}
ARMS = {'inside': 'point', 'outside': 'point', 'none': 'point'}
CURRENT = dict(arm=None, reader=None)


class Blind(NearestCapture, BridgeCapture):
    """acquire() from NearestCapture, motion from BridgeCapture."""


def new_controller(e, xy, color, bridge=False):
    # The instructed colour stops here. The constant is a placeholder until acquire() picks the nearest bean.
    return Blind(np.array(xy), 2, e.home.copy(), e.home_yaw, e.start.copy(),
                 e.offset.copy(), e.closed.copy(), e.stroke.copy())


base.new_controller = new_controller


def approach_chunk(policy, obs, key):
    """Same four forms as sim/second/run.py."""
    form, new1, old3 = FORM['form'], ('first', 1.), ('old', 3.)
    assert form == 'd'
    if CURRENT['arm'] == 'none':  # the weights trained without any position input; gain 0 adds nothing
        obs = {**obs, **{c: codecpic.through(obs[c]) for c in CAMS}}
        policy.frames['run3'] = policy.frames['old']
        p, _ = new.plans(policy, obs, key, [('run3', 0.)])
        return p['run3', 0.].mean(0), None
    reader = CURRENT['reader']
    if CURRENT['arm'] == 'outside':  # colour detection in the overview picture, nearest bean of that colour to the hand
        found = detect(obs[CAMS[0]])
        j = rule(found, CURRENT['color'], CURRENT['origin'])
        xy = torch.tensor([[1000*found[j][1][0], 1000*found[j][1][1]]], dtype=torch.float32)
        CURRENT['found'] = found[j][0] == CURRENT['color']
        reader = lambda kv: xy
    if form == 'a':
        p, read = new.plans(policy, obs, key, [old3])
        return p[old3].mean(0), read
    obs = {**obs, **{c: codecpic.through(obs[c]) for c in CAMS}}
    s, read = new.plans(policy, obs, key, [new1], reader=reader, shift=SHIFT if form in 'cd' else None)
    if form != 'd':
        return s[new1].mean(0), read
    q, _ = new.plans(policy, obs, key, [old3], reader=reader)
    return (s[new1].mean(0)+q[old3].mean(0))/2, read


def stream(e, policy, text, kind, until, calls, seed, color):
    """20 rows (2 s) per plan: one plan covers the whole approach; the carry replans every 2 s (work/hold)."""
    exp = base.Expansion(e.hand_goal.copy())
    while e.steps < until:
        k = e.steps
        obs, key = base.observation(e, text), seed*1000+color*10000+k
        if kind == 'point' and CURRENT['arm'] != 'before':  # mean of 8 motions
            assert k == 0
            t0 = time.monotonic()
            CURRENT.update(color=color, origin=e.midpoint()[:2].copy())
            chunk, read = approach_chunk(policy, obs, key)
            info = dict(read_mm=read, seconds=time.monotonic()-t0)
        else:
            if kind == 'point':  # the version of 12-26: one motion, 3x, old weights, uncompressed picture
                new.use(policy, 'old')
            chunk, info = policy(obs, kind, key)
        calls.append(dict(step=k, kind=kind, text=text, **info, **base.guard()))
        yield from exp.expand(chunk, min(20, (until-k)//5))


base.stream = stream


def main(stage):
    folder = OUT/stage
    folder.mkdir(parents=True, exist_ok=True)
    config = json.loads(Path('work/e2e/frozen.json').read_text())
    for p, h in config['hashes'].items():
        assert sha(p) == h, p
    first, n = (62160002, 1) if stage == "dev" else (62310000, 20)
    tasks_ = [dict(i=3*j+c, seed=first+j, color=c, task=instruction(COLORS[c])) for j in range(n) for c in range(3)]
    from runtime import retire_numpy_worker
    retire_numpy_worker()
    from policy import Policy
    policy = Policy(); new.load(policy); CURRENT['reader'] = new.Reader5()
    policy.scale = policy.scale/3  # used only by 'before'; new.plans has its own scales
    rows = []
    for task in tasks_:
        for arm, mode in ARMS.items():
            path = folder/f"trial-{task['i']:02}-{arm}.npz"
            if path.exists():
                rows.append(read_trial(path)[0])
                continue
            CURRENT['arm'] = arm
            row, arrays = base.trial(task, mode, policy, config)
            seen = row['observations'][0].get('seen') if row['observations'] else None
            # What the chopsticks were nearest to when the controller took over (truth, scoring only).
            colors = np.array(row['colors'])
            d = np.linalg.norm(np.array(row['initial_xyz'])[:, :2]-arrays['tips'][APPROACH][:2]-[.00038, -.00020], axis=1)
            row.update(arm=arm, form=FORM, found=CURRENT.get('found') if arm == 'outside' else None, seen=seen, nearest_color=int(colors[d.argmin()]), nearest_mm=float(1000*d.min()))
            save_trial(path, row, **arrays)
            rows.append(row)
            print(task['i'], arm, row['success'], row['outcome'], 'near', row['nearest_color'], 'want', task['color'],
                  'seen', seen, round(row['wall_seconds']), flush=True)
    s = {}
    for arm in ARMS:
        r = [x for x in rows if x['arm'] == arm]
        s[arm] = dict(n=len(r), success=sum(x['success'] for x in r),
                      nearest_is_instructed=sum(x['nearest_color'] == x['color'] for x in r),
                      nearest_is_told=sum(x['nearest_color'] == (x['color']+(arm == 'wrong')) % 3 for x in r),
                      far=sum(x['nearest_mm'] >= 30 for x in r), unseen=sum(x['seen'] is None for x in r),
                      held_instructed=sum(x['correct_held_at_release'] for x in r),
                      smol_time=float(np.mean([x['smol_time_fraction'] for x in r])),
                      smol_distance=float(np.mean([x['smol_distance_fraction'] for x in r])))
    write_json(folder/'summary.json', s)
    print(json.dumps(s), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
