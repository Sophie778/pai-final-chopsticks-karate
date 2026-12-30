"""Approach only on the moving robot: new first-frame weights, and pictures passed through the training mp4 settings."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, 'sim/reach')
import run as reach  # sets the two-thread limit before numpy
import numpy as np
from core import *
from common import env_for
from policy4 import CAMS
import new, codecpic
base = reach.base
OUT = base.OUT = reach.OUT = Path('work/first')
FIRST = 62280000
ARMS = {'a-old3-raw': ('raw', 'old', 3.), 'b-old3-mp4': ('mp4', 'old', 3.), 'c-new1-raw': ('raw', 'first', 1.),
        'd-new1-mp4': ('mp4', 'first', 1.), 'e-new1.5-mp4': ('mp4', 'first', 1.5)}


def main(n):
    config = json.loads(Path('work/e2e/frozen.json').read_text())
    for p, h in config['hashes'].items():
        assert sha(p) == h, p
    dest = OUT/'rows.jsonl'
    rows = [json.loads(l) for l in dest.read_text().splitlines()] if dest.exists() else []
    from runtime import retire_numpy_worker
    retire_numpy_worker()
    from policy import Policy
    policy = Policy(); new.load(policy)
    for i in range(len(rows), 3*n):
        c, t0 = i % 3, time.monotonic()
        task = dict(seed=FIRST+i//3, color=c, task=instruction(COLORS[c]))
        e = env_for(task['seed'])
        try:
            e.reset(seed=task['seed'], options={'instruction': task['task']})
            obs = base.observation(e, task['task'])
        finally:
            e.close()
        pics = dict(raw=obs, mp4={**obs, **{k: codecpic.through(obs[k]) for k in CAMS}})
        key, arms, read = task['seed']*1000+c*10000, {}, {}
        for pic, o in pics.items():
            want = [(w, g) for p, w, g in ARMS.values() if p == pic]
            got, read[pic] = new.plans(policy, o, key, want)
            for name, (p, w, g) in ARMS.items():
                if p == pic:
                    arms[name] = reach.approach(task, got[w, g].mean(0), policy, False)[1]
        row = dict(**task, read=read, arms=dict(sorted(arms.items())))
        rows.append(row)
        with dest.open('a') as f:
            f.write(json.dumps(row)+'\n')
        print(i, {k: (v['usable'], round(v['error_mm'])) for k, v in row['arms'].items()}, round(time.monotonic()-t0), 's', flush=True)
    s = {}
    for k in rows[0]['arms']:
        r = [x['arms'][k] for x in rows]
        s[k] = dict(n=len(r), usable=sum(x['usable'] for x in r), far=sum(x['nearest_mm'] >= 30 for x in r),
                    error=float(np.mean([x['error_mm'] for x in r])))
    s['centre'] = dict(usable=sum(x['arms']['a-old3-raw']['centre']['usable'] for x in rows))
    for pic in ('raw', 'mp4'):
        d = []
        for x in rows:
            a = x['arms']['a-old3-raw']; q = 1000*np.array(a['beans'])[:, :2]; col = np.array(a['colors'])
            z = np.linalg.norm(q-x['read'][pic], axis=1)
            d.append((z[col == x['color']].min(), col[z.argmin()] == x['color']))
        d = np.array(d, float); s['read-'+pic] = dict(right=int(d[:, 1].sum()), median_mm=float(np.median(d[:, 0])))
    write_json(OUT/'summary.json', s)
    print(json.dumps(s), flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]))
