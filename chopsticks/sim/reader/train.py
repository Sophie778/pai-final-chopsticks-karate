"""Refit the position reader on fresh scenes. 2200 train / 200 choose / 200 final check (once). Mean of 5 fits."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, 'sim/probe')
import numpy as np, torch
import readout
from torch import nn
OUT = Path('work/reader')
SHAPE = (3, 94, 640)


def load(n):
    rows = [json.loads(l) for l in (OUT/'scenes.jsonl').read_text().splitlines()][:n]
    assert len(rows) == n and [r['seed'] for r in rows] == list(range(63000000, 63000000+n))
    x = np.memmap(OUT/'features.f16', 'f2', 'r', shape=(n, *SHAPE))
    bad = [i for i in range(n) if not np.any(x[i, 2, -1]) or not np.any(x[i, 0, 0])]
    assert not bad, ('holes after a crash', bad)
    return rows, x


def beans(rows):
    """(row, 6, 2) positions of the instructed colour in mm; other colours at infinity. Any bean of the colour is right."""
    t = torch.full((3*len(rows), 6, 2), 1e6)
    for i, r in enumerate(rows):
        for j, (p, c) in enumerate(zip(r['xy'], r['colors'])):
            t[3*i+c, j] = torch.tensor(p)
    # a word whose colour is absent from the scene has no right answer
    return t, (t[:, :, 0] < 1e5).any(1)


def score(pred, rows):
    """Right = nearest bean of all has the instructed colour."""
    right, dist = [], []
    for i, r in enumerate(rows):
        q, c = np.array(r['xy']), np.array(r['colors'])
        for k in range(3):
            if (c == k).any():
                d = np.linalg.norm(q-pred[3*i+k], axis=1)
                right.append(bool(c[d.argmin()] == k)); dist.append(d[c == k].min())
    return int(np.sum(right)), len(right), float(np.median(dist)), float(np.mean(dist))


def fit(q, z, t, ok, center, scale, wd, seed, epochs, watch=None):
    torch.manual_seed(seed)
    m = readout.Attention(z.shape[-1])
    opt = torch.optim.AdamW(m.parameters(), lr=.003, weight_decay=wd)
    ids = torch.where(ok)[0]
    steps = epochs*(-(-len(ids)//96)); sched = torch.optim.lr_scheduler.OneCycleLR(opt, .003, total_steps=steps, pct_start=.1)
    for e in range(1, epochs+1):
        m.train()
        for b in ids[torch.randperm(len(ids))].split(96):
            d = ((m(q[b], z[b])*scale+center)[:, None]-t[b]).square().sum(2).min(1)[0]
            loss = (d/400).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return m.eval()


def main(n, dev, test, epochs=60, dry=False):
    torch.set_num_threads(2)
    rows, x = load(n+dev+test)
    old = torch.load('work/probe/run3.pt', weights_only=True, map_location='cpu')
    center, scale = old['center'], old['scale']
    t0 = time.monotonic()
    X = torch.from_numpy(np.array(x[:n+dev])).flatten(0, 1).float()
    t, ok = beans(rows[:n]); val = rows[n:n+dev]
    att = {}
    q, z = readout.inputs(X, 3*n, None, att); del X
    print('features ready', round(time.monotonic()-t0), 's', flush=True)
    res = []
    for wd in (.001, .03, .3):
        m = fit(q[:3*n], z[:3*n], t, ok, center, scale, wd, 0, epochs)
        with torch.no_grad():
            p = readout.evaluate(m, q[3*n:], z[3*n:])*scale+center
        res.append((wd, *score(p.numpy(), val))); print('choose', res[-1], round(time.monotonic()-t0), 's', flush=True)
    print('old reader, same 200', score(np.concatenate([r['read'] for r in val]), val))
    wd = max(res, key=lambda a: (a[1], -a[4]))[0]
    ms = [fit(q[:3*n], z[:3*n], t, ok, center, scale, wd, s, epochs) for s in range(1, 6)]
    with torch.no_grad():
        p = torch.stack([readout.evaluate(m, q[3*n:], z[3*n:]) for m in ms]).mean(0)*scale+center
    print('mean of 5 on choose', score(p.numpy(), val), 'wd', wd, flush=True)
    torch.save(dict(att=att, weights=[m.state_dict() for m in ms], center=center, scale=scale, wd=wd, n=n), OUT/('dry.pt' if dry else 'reader.pt'))
    if dry: return
    # final check, once
    final = rows[n+dev:]
    q, z = readout.inputs(torch.from_numpy(np.array(x[n+dev:])).flatten(0, 1).float(), None, None, att)
    with torch.no_grad():
        p = torch.stack([readout.evaluate(m, q, z) for m in ms]).mean(0)*scale+center
    s = dict(new=score(p.numpy(), final), old=score(np.concatenate([r['read'] for r in final]), final))
    (OUT/'final.json').write_text(json.dumps(s)); print('FINAL', s, flush=True)


if __name__ == '__main__':
    main(*map(int, sys.argv[1:4])) if len(sys.argv) == 4 else main(80, 20, 0, 5, True)
