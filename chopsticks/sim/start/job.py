"""One worker per T4. No validation is read by either training worker."""
import json
import math
import shutil
from pathlib import Path
import sys
import time
import numpy as np
import torch
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
import plan
import cue
import policy4 as p
import worker5 as w
from rows import Rows, SEED, materialize
from point import setup, params, prefix, pack, unpack, objective, noisy_z
from codec import encode, size_bound, atomic_save
from contract import contract
from behavior import probe
from evaluate import read_run3, split_check, RUN3_SHA


def snapshot(model):
    return {k:v.detach().cpu().clone() for k,v in params(model).items()}


def training_only(ds,labels):
    train,val = split_check(ds)
    assert set(labels['train']) == set(map(str,train))
    assert set(labels['train']).isdisjoint(map(str,val))
    # Physically remove validation rows, labels and geometry before the sampler runs.
    ids = list(ds.train)
    ds.state,ds.action = ds.state[ids],ds.action[ids]
    ds.episodes = [ds.episodes[i] for i in ids]
    ds.train = list(range(2850))
    del ds.val,ds.geometry
    assert {ep['seed'] for ep in ds.episodes} == train
    return ds


def train(model,ds,cfg,out,arm,start):
    box,shifted = cue.MODES[json.loads(Path('arms.json').read_text())[arm]]
    labelpath = Path('train-labels.json')
    labels = json.loads(labelpath.read_text())
    run = contract(ds,labelpath)
    training_only(ds,labels)
    setup(model,True,not box)
    origin = snapshot(model)
    assert 2*size_bound(origin)+5_000_000 < plan.MAX_OUTPUT
    ps = params(model)
    groups = [dict(params=[v for k,v in ps.items() if k!='point.weight'],lr=1e-4)]
    if not box:
        groups.append(dict(params=[ps['point.weight']],lr=.002))
    opt = torch.optim.AdamW(groups,betas=tuple(model.config.optimizer_betas),
              eps=model.config.optimizer_eps,weight_decay=model.config.optimizer_weight_decay,fused=True)
    scaler = torch.amp.GradScaler('cuda',init_scale=128.)
    norm = p.normalization(ds.stats,'cuda')
    sampler = Rows(ds.train)
    center = torch.tensor(labels['center'],dtype=torch.float32)
    scale = torch.tensor(labels['scale'],dtype=torch.float32)
    assert bool((scale>0).all())
    seen = set()

    blur = arm == 'P'
    mean,std = norm['action']
    first = {ep:n for n,ep in enumerate(ds.train)}
    bank = None
    for g in range(0,len(ds.train),3):
        rows = materialize(ds,[(ds.train[g]+c,0,0) for c in range(3)])
        assert all(len(a) == 20 for _,a in rows)
        with torch.no_grad(), torch.autocast('cuda',dtype=torch.float16):
            part = pack(*prefix(model,norm,rows))
        if bank is None:
            bank = torch.empty((len(ds.train),*part.shape[1:]),dtype=torch.float16)
            answers = torch.empty((len(ds.train),20,26))
        assert part.isfinite().all()
        bank[g:g+3] = part
        answers[g:g+3] = torch.from_numpy(np.stack([a for _,a in rows]))
    where = torch.tensor([labels['train'][str(ds.episodes[ep]['seed'])][ep%3] for ep in ds.train],dtype=torch.float32)
    print(json.dumps(dict(arm=arm,cached=len(bank),bytes=bank.nbytes,elapsed=time.monotonic()-start)),flush=True)

    def update(step):
        schedule = sampler(step)
        ids = [first[ep] for ep,_,_ in schedule]
        z = noisy_z(where[ids],center,scale,step,blur).cuda()
        action = (answers[ids].cuda()-mean)/std
        factor = min(1.,(step+1)/30) if step<30 else .1+.45*(1+math.cos(math.pi*(step-30)/(plan.STEPS-30)))
        for g,lr in zip(opt.param_groups,(1e-4,.002)):
            g['lr'] = factor*lr
        pad,kv = unpack(bank,ids,'cuda')
        for attempt in range(7):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                flow,aux = objective(model,pad,kv,action,z,SEED+2*step)
                loss = flow+aux
            if not bool(loss.isfinite()):
                raise FloatingPointError('nonfinite loss')
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            grad = torch.nn.utils.clip_grad_norm_([v for v in ps.values() if v.requires_grad],
                                                 model.config.optimizer_grad_clip_norm)
            if bool(grad.isfinite()):
                if step == 0:
                    assert all(v.grad is not None for v in ps.values() if v.requires_grad)
                    if not box:
                        assert model.point.weight.grad.norm()>0
                scaler.step(opt)
                scaler.update()
                break
            scaler.update(new_scale=scaler.get_scale()/2)
        else:
            raise FloatingPointError('nonfinite gradient')
        seen.update(ds.episodes[ep]['seed'] for ep,_,_ in schedule)
        if step == 0 or (step+1)%100 == 0:
            print(json.dumps(dict(arm=arm,step=step+1,flow=float(flow),aux=float(aux),
                    lr=factor*1e-4,layouts=len(seen),elapsed=time.monotonic()-start)),flush=True)

    def persist(step, weights):
        begin = time.monotonic()
        delta,errors = encode(weights,origin)
        reference = probe(model,ds,center,scale,arm)
        payload = dict(basis=cue.BASIS,delta=delta,step=step,arm=arm,run=run,center=center,scale=scale,
                       error_max_by_tensor=errors,stats=ds.stats,pre_save_probe=reference)
        path = plan.checkpoint(out,arm,step)
        atomic_save(payload,path)
        if step in plan.EARLY:  # kept to tell overfitting from no effect
            shutil.copyfile(path,out/f'early-{arm}-{step}.pt')
        saved = torch.load(path,weights_only=True,mmap=True,map_location='cpu')
        assert saved['step'] == step and saved['delta'].keys() == delta.keys()
        assert all(torch.equal(v['q'],saved['delta'][k]['q']) and
                   torch.equal(v['scale'],saved['delta'][k]['scale']) for k,v in delta.items())
        plan.write(out/f'save-{arm}.json',dict(step=step,seconds=time.monotonic()-begin,
                          bytes=path.stat().st_size,max_abs_parameter_error=max(errors.values())))

    step,path = plan.loop(out,arm,start,update,lambda:snapshot(model),persist)
    assert path.is_file() and step > 0


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    mode,number = sys.argv[1:]
    cfg = json.loads(Path('paths.json').read_text())
    assert torch.cuda.device_count()==1 and 'T4' in torch.cuda.get_device_name(0)
    torch.manual_seed(SEED)
    ds = w.Dataset(Path(cfg['data']),'v5')
    ck = read_run3(Path(cfg['run3']),ds)
    model = p.load_model(Path(cfg['base']),'cuda')
    p.restore(model,ck)
    del ck
    if mode == 'compare':
        from measure import compare
        setup(model)
        compare(model,ds,Path(cfg['out']),int(number))
    else:
        assert mode in ('P','C')
        train(model,ds,cfg,Path(cfg['out']),mode,float(number))


if __name__=='__main__':
    main()
