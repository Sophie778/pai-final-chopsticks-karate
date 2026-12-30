"""Real SmolVLA on CPU: cached features give the same motion; losses, gradients and a few updates work."""
import json, resource, runpy, sys, tempfile, time
from pathlib import Path
ROOT = Path.cwd(); tmp = tempfile.mkdtemp(dir=ROOT/'work/start/tmp')
S = runpy.run_path(str(ROOT/'sim/start/kernel/start/run.py'))['SOURCES']
for k, v in S.items(): (Path(tmp)/k).write_text(v)
sys.path[:0] = [tmp, str(ROOT/'work/train_smoke/extra')]
import numpy as np, torch
torch.set_num_threads(2)
import policy4 as p, worker5 as w
from comparison import initial
from evaluate import read_run3
from rows import Rows, materialize
from point import setup, params, prefix, predict, pack, unpack, objective, noisy_z
ds = w.Dataset(ROOT/'work/smolvla/dataset-v5', 'v5')
model = p.load_cpu(ROOT/'work/train_smoke', read_run3(ROOT/'work/smolvla/run3/best.pt', ds)); setup(model, True)
norm = p.normalization(ds.stats, 'cpu'); mean, std = norm['action']
lab = json.loads(S['train-labels.json']); center, scale = torch.tensor(lab['center']), torch.tensor(lab['scale'])
sched = Rows(ds.train)(0); eps6 = [ep for ep, _, _ in sched][:6]
rows = materialize(ds, [(ep, 0, 0) for ep in eps6])
for a, b in zip(rows, initial(ds, eps6[0], range(3))):
    assert a[0]['task'] == b[0]['task'] and np.array_equal(a[1], b[1])
with torch.no_grad():
    full = [prefix(model, norm, rows[i:i+3]) for i in (0, 3)]
    bank = torch.cat([pack(*f) for f in full])
    z0 = torch.randn(3, 2); e = torch.randn(3, 20, 32)
    model.point.weight.normal_(0, .01)
    gap = float((predict(model, *full[1], e, z0)-predict(model, *unpack(bank, [3, 4, 5], 'cpu'), e, z0)).abs().max())
    model.point.weight.zero_()
print('cached vs direct motion, max difference (normalized)', gap, 'bytes per row', bank[0].nbytes, flush=True); assert gap < .02
z = (torch.tensor([lab['train'][str(ds.episodes[ep]['seed'])][ep % 3] for ep in eps6])-center)/scale
assert torch.equal(noisy_z(z*scale+center, center, scale, 0, False), ((z*scale+center)-center)/scale)
assert not torch.allclose(noisy_z(z*scale+center, center, scale, 0, True), z)
act = (torch.from_numpy(np.stack([a for _, a in rows]))-mean)/std
ps = [v for v in params(model).values()]; opt = torch.optim.AdamW([dict(params=ps[:-1], lr=1e-4), dict(params=ps[-1:], lr=.002)])
assert params(model).keys().__iter__() and list(params(model))[-1] == 'point.weight'
t0 = time.monotonic()
for k in range(8):
    opt.zero_grad(); flow, aux = objective(model, *unpack(bank, range(6), 'cpu'), act, z, 1); (flow+aux).backward()
    g = torch.nn.utils.clip_grad_norm_(ps, 1.); assert g.isfinite() and model.point.weight.grad.norm() > 0; opt.step()
    if k == 0: first = float(flow+aux)
    print(k, 'flow', round(float(flow), 4), 'aux', round(float(aux), 4), flush=True)
assert float(flow+aux) < first
print('OK', round((time.monotonic()-t0)/8, 1), 's per 6-row update, peak MB', resource.getrusage(0).ru_maxrss//1024)
