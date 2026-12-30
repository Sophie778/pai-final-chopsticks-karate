"""Same initial-observation estimands and thresholds as work/point. No fitting."""
import hashlib
import json
from pathlib import Path
import os
import numpy as np
import torch
import policy4 as p
import worker5 as w
from comparison import initial
from action4 import targets
from point import params, prefix, subset, predict
from codec import decode
from evaluate import split_check, summary
from reader import Reader
from metrics import row
import plan
import cue
from contract import contract
from behavior import probe, difference

ORDER = [0,1,2,0]


def noise(seed):
    return torch.randn(1,20,32,generator=torch.Generator().manual_seed(int(seed))).cuda()


@torch.no_grad()
def zero_check(model,norm,ds):
    # Training layout only. The official path and the no-point cached path must agree.
    rows = initial(ds,ds.train[0],range(3))
    eps = noise(ds.episodes[ds.train[0]]['seed']).expand(3,-1,-1).clone()
    ref = model.predict_action_chunk(p.prepare(model,norm,[r for r,_ in rows]),noise=eps.clone())
    pad,kv = prefix(model,norm,rows)
    result = predict(model,pad,kv,eps,torch.zeros(3,2,device='cuda'))
    assert torch.allclose(ref,result,atol=1e-5,rtol=1e-5)
    return float((ref-result).abs().max())


@torch.no_grad()
def compare(model,ds,out,step):
    assert step>0 and json.loads((out/'final.json').read_text())['step']==step
    train,val = split_check(ds)
    labels = json.loads(Path('eval-labels.json').read_text())
    assert set(labels)==set(map(str,val)) and set(labels).isdisjoint(map(str,train))
    norm = p.normalization(ds.stats,'cuda')
    origin = {k:v.detach().cpu().clone() for k,v in params(model).items()}
    zero = zero_check(model,norm,ds)
    reader = Reader(Path('reader.pt'))
    groups = {}
    behavior = {}
    arms = json.loads(Path('arms.json').read_text())
    for arm in 'PC':
        box,shifted = cue.MODES[arms[arm]]
        names = [f'{arms[arm]}/{k}' for k in ('true','reader','wrong')]
        ck = torch.load(out/f'{arm}.pt',weights_only=True,mmap=True,map_location='cpu')
        assert ck['step']==step and ck['arm']==arm and ck['stats']==ds.stats
        assert ck['run']==contract(ds,Path('train-labels.json'))
        assert torch.equal(ck['basis'],cue.BASIS)
        weights = decode(ck['delta'],origin)
        for k,v in params(model).items():
            v.copy_(weights[k].to(v.device))
        center,scale = ck['center'].cuda(),ck['scale'].cuda()
        behavior[arm] = difference(ck['pre_save_probe'],probe(model,ds,ck['center'],ck['scale'],arm))
        plan.write(out/'codec-behavior.json',behavior)
        del weights,ck
        groups.update({name:[] for name in names})
        path = out/f'{arm}.jsonl'
        with path.open('x') as f:
            for i in ds.val[::3]:
                seed = ds.episodes[i]['seed']
                g = ds.geometry[str(seed)]
                rows = initial(ds,i,range(3))
                plain = prefix(model,norm,rows)
                eps = torch.cat([noise(seed).expand(3,-1,-1),noise(seed+1)])
                true = torch.tensor(labels[str(seed)],dtype=torch.float32,device='cuda')
                read = reader(plain[1]).cuda()
                wrong = true.roll(-1,0)
                mean,std = norm['action']
                for name,coords in zip(names,(true,read,wrong),strict=True):
                    z = ((coords-center)/scale)[ORDER]
                    pad,kv = plain
                    if box:
                        pad,kv = prefix(model,norm,rows,[cue.draw(o[p.CAMS[0]],c) for (o,_),c in
                                                        zip(rows,coords.cpu().numpy(),strict=True)])
                    x0 = cue.source(eps,z,torch.ones(4,dtype=torch.bool,device='cuda')) if shifted else eps.clone()
                    a = predict(model,*subset(pad,kv,ORDER),x0,None if box else z)
                    last = (a[:,-1]*std+mean).cpu().numpy()
                    record = row(seed,g,last,np.stack([y for _,y in rows]))
                    record['told_mm'] = coords.cpu().tolist()
                    if coords is wrong:
                        beans = np.asarray(g['xy'])*1000
                        slots = np.linalg.norm(wrong.cpu().numpy()[:,None]-beans,axis=2).argmin(1)
                        assert np.asarray(g['colors'])[slots].tolist()==[1,2,0]
                        near=np.array(record['near'])
                        record['given_hit']=(near==slots).tolist()
                        record['given_color']=(np.asarray(g['colors'])[near]==[1,2,0]).tolist()
                    groups[name].append(record)
                    f.write(json.dumps(dict(name=name,**record),allow_nan=False)+'\n')
                f.flush()
                os.fsync(f.fileno())
                print('measured',arm,len(groups[names[0]]),'of 50',flush=True)
    scores={}
    for name,rows in groups.items():
        assert len(rows)==50 and {r['seed'] for r in rows}==val
        s={k:float(v) if isinstance(v,np.generic) else v for k,v in summary(rows).items()}
        x=np.array([r['xy'][:3] for r in rows]).reshape(-1,2)
        t=np.array([r['teacher_xy'][:3] for r in rows]).reshape(-1,2)
        s['slope']=[float(np.polyfit(t[:,j],x[:,j],1)[0]) for j in (0,1)]
        s['within10']=int((np.linalg.norm(x-t,axis=1)<10).sum())
        if name.endswith('wrong'):
            s.update({k:int(np.sum([r[k] for r in rows])) for k in ('given_hit','given_color')})
        scores[name]=s
    plan.write(out/'summary.json',dict(step=step,scores=scores,zero_projection_max_abs=zero,
                    reader_sha=reader.digest,codec_behavior=behavior,partial_training=step<plan.STEPS,
                    measurement='FP32 reconstructed int8 run3 deltas'))
    lines = ['|作り/渡す位置|最近傍正答 /150|10mm以内 /150|平均誤差 mm|縮み x,y|','|---|---:|---:|---:|---|']
    for name,v in scores.items():
        lines.append(f"|{name}|{v['hits']}|{v['within10']}|{v['error']:.2f}|{v['slope'][0]:.2f}, {v['slope'][1]:.2f}|")
    (out/'summary.md').write_text('\n'.join(lines)+'\n')
    plan.write(out/'complete.json',dict(layouts=50,instructions=150,step=step))
