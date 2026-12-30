"""Paired codec check on three fixed training layouts, never validation layouts."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import policy4 as p
import cue
import worker5 as w
from comparison import initial
from point import prefix, predict


@torch.no_grad()
def probe(model, ds, center, scale, arm):
    specs = json.loads(Path('probe-layouts.json').read_text())
    labels = json.loads(Path('train-labels.json').read_text())['train']
    by_seed = {ds.episodes[i]['seed']:i for i in ds.train[::3]}
    assert len(specs) == 3 and len({r['seed'] for r in specs}) == 3
    device = next(model.parameters()).device
    norm = p.normalization(ds.stats, device)
    result = []
    # These extra forward passes must not change the next training random draw.
    devices = [device.index or 0] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        for spec in specs:
            seed = spec['seed']
            assert seed in by_seed and str(seed) in labels
            box,shifted = cue.MODES[json.loads(Path('arms.json').read_text())[arm]]
            rows = initial(ds, by_seed[seed], range(3))
            eps = torch.randn(1,20,32,generator=torch.Generator().manual_seed(seed))
            digest = hashlib.sha256(eps.numpy().tobytes()).hexdigest()
            eps = eps.expand(3,-1,-1).clone().to(device)
            xy = torch.tensor(labels[str(seed)],device=device)
            z = (xy-center.to(device))/scale.to(device)
            marks = [cue.draw(o[p.CAMS[0]],c) for (o,_),c in zip(rows,xy.cpu().numpy())] if box else None
            if shifted: eps = cue.source(eps,z,torch.ones(3,dtype=torch.bool,device=device))
            actions = predict(model,*prefix(model,norm,rows,marks),eps,None if box else z)
            mean,std = norm['action']
            last = (actions[:,-1]*std+mean).cpu().numpy()
            xy = w.destinations(spec,last)*1000
            assert xy.shape == (3,2) and np.isfinite(xy).all()
            result.append(dict(seed=seed,noise_sha256=digest,xy_mm=xy.tolist()))
    return result


def difference(before, after):
    assert len(before) == len(after) == 3
    rows = []
    for a,b in zip(before,after,strict=True):
        assert (a['seed'],a['noise_sha256']) == (b['seed'],b['noise_sha256'])
        delta = np.linalg.norm(np.asarray(a['xy_mm'])-np.asarray(b['xy_mm']),axis=-1)
        assert delta.shape == (3,) and np.isfinite(delta).all()
        rows.append(dict(seed=a['seed'],noise_sha256=a['noise_sha256'],
                         before_xy_mm=a['xy_mm'],reloaded_xy_mm=b['xy_mm'],difference_mm=delta.tolist()))
    maximum = max(max(r['difference_mm']) for r in rows)
    return dict(layouts=rows,max_mm=maximum,threshold_mm=.5,warning=bool(maximum>.5))
