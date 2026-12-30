"""End to end with free wording on new scenes: refitted reader over all words, vs a hand-written program that knows the training sentences."""
import json, sys, time
from pathlib import Path
import evaluate as base  # must precede numpy: it sets up the two-thread limit
sys.path[:0] = ['sim/first', 'sim/flex']
import numpy as np
from core import *
from nearest import NearestCapture
from bridge import BridgeCapture
from policy4 import CAMS
import new, codecpic, torch
from vision5 import detect
import flexread
from texts2 import inventories  # adds the sentence folders
from commands import baseline, answer

OUT = base.OUT = Path('work/flex/run')
FORM = json.loads(Path('sim/final/form.json').read_text())  # chosen by test 19: a, b, c or d of sim/second/run.py
FIXED = instruction('red')  # the motion part was trained on three sentences only (work/flex/fixed.log)
READER = 'work/flex/out/flex/reader.pt'
SHIFT = {'first': (1.4, 4.4)}
ARMS = {'model': 'point', 'program': 'point'}
KINDS = ('newcolor', 'relation', 'negative')
SAID = {x['said']: x['text'] for x in json.loads(Path('work/flex/upload2/flex-rows.json').read_text())}  # rewritten colour words, frozen before training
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
    if CURRENT['arm'] == 'model':
        obs = {**obs, 'task': SAID[obs['task']]}
        n = torch.tensor([len(policy.model.model.vlm_with_expert.processor.tokenizer(obs['task'].rstrip()+'\n').input_ids)])
        def reader(kv):
            CURRENT['words'] = int(n)
            return flexread.choose(CURRENT['nets'], flexread.features(kv, n))
    else:  # colours and places from the picture, sentence by the hand-written patterns
        found = detect(obs[CAMS[0]])
        xy = torch.tensor(found[baseline(obs['task'], found, CURRENT['origin'], np.array([.038, 0]))][1][None]*1000, dtype=torch.float32)
        reader = lambda kv: xy
    obs = {**obs, **{c: codecpic.through(obs[c]) for c in CAMS}}
    _, read = new.plans(policy, obs, key, [], reader=reader)  # the request is read here
    place = torch.tensor([read], dtype=torch.float32)
    obs, reader = {**obs, 'task': FIXED}, lambda kv: place  # the motion gets one fixed sentence and the position
    s, _ = new.plans(policy, obs, key, [new1], reader=reader, shift=SHIFT if form in 'cd' else None)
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
            chunk, info = policy({**obs, 'task': FIXED}, kind, key)
        calls.append(dict(step=k, kind=kind, text=text, **info, **base.guard()))
        yield from exp.expand(chunk, min(20, (until-k)//5))


base.stream = stream


def nets():
    out = []
    for w in torch.load(READER, map_location='cpu', weights_only=True):
        m = flexread.Net().eval(); m.load_state_dict({k: v.float() for k, v in w.items()}); out.append(m)
    return out


def labelled(make):
    """The scorer sees 'right bean' or not, from the sentence and the true layout. Pictures are not changed."""
    def env(seed):
        e = make(seed); plain = e.reset
        def reset(**kw):
            kw['options'] = {'instruction': instruction(COLORS[0])}  # the simulator only accepts plain sentences; same scene for every sentence
            result = plain(**kw)
            t = CURRENT['task']; good = np.zeros(len(e.ids), bool); good[t['ok']] = True
            assert e.colors.tolist() == t['true_colors']
            e.colors = np.where(good, t['color'], (t['color']+1) % 3)
            return result
        e.reset = reset
        return e
    return env


def sentences(first, n, stage):
    """One unseen sentence of each kind per scene, drawn before any trial. Uses true layouts only to decide right answers."""
    from common import env_for
    inv, rng, rows = inventories()['dev' if stage == 'dev' else 'final'], np.random.default_rng(first), []
    pools = [[q for q in inv if q.kind == 'color' and (q.group == 'finalcolor' or stage == 'dev')],
             [q for q in inv if q.kind == 'relation'], [q for q in inv if q.kind == 'negative']]
    for j in range(n):
        e = env_for(first+j)
        try:
            e.reset(seed=first+j, options={'instruction': instruction(COLORS[0])})
            label = dict(colors=e.colors.tolist(), xy=e.data.xpos[e.ids][:, :2].tolist())
        finally:
            e.close()
        for k, pool in enumerate(pools):
            for i in rng.permutation(len(pool)):
                mask = answer(pool[i], label)
                if mask.any() and not mask.all(): break
            rows.append(dict(i=3*j+k, seed=first+j, color=k, kind=KINDS[k], task=pool[i].text, ok=np.flatnonzero(mask).tolist(), true_colors=label['colors']))
    return rows


def main(stage):
    folder = OUT/stage
    base.env_for, base.color_from_text = labelled(base.env_for), lambda text: CURRENT['task']['color']
    folder.mkdir(parents=True, exist_ok=True)
    config = json.loads(Path('work/e2e/frozen.json').read_text())
    for p, h in config['hashes'].items():
        assert sha(p) == h, p
    first, n = (62160000, 2) if stage == 'dev' else (62320000, 20)
    tasks_ = sentences(first, n, stage)
    from runtime import retire_numpy_worker
    retire_numpy_worker()
    from policy import Policy
    policy = Policy(); new.load(policy); CURRENT['nets'] = nets()
    policy.scale = policy.scale/3  # used only by 'before'; new.plans has its own scales
    rows = []
    for task in tasks_:
        for arm, mode in ARMS.items():
            path = folder/f"trial-{task['i']:02}-{arm}.npz"
            if path.exists():
                rows.append(read_trial(path)[0])
                continue
            CURRENT.update(arm=arm, task=task)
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
