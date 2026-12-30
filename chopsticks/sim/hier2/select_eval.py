"""One pass over initial observations. Detached scoring follows all predictions."""
import sys,os,resource
import numpy as np
import commands as cmd
from inputs import plate,geometry
from plan import read,write,path_for
from frames import tile,digest,label,detect,ChopsticksEnv,instruction

def capture(dest,plan):
    env=ChopsticksEnv()
    env.pixels=False
    try:
        for seed in plan['seeds']:
            env.reset(seed=seed,options={'instruction':instruction('red')})
            rgb=env.render()['overview']
            np.savez(dest/f'{seed}.npz',rgb=rgb,origin=env.midpoint()[:2])
            print('scene',seed,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,len(os.listdir('/proc/self/task')))
    finally:
        env.close()

def v1(vlm,im,texts,positions,origin):
    from prefix import extract
    from choose import match
    with np.load('work/hier/head.npz') as f:
        head=dict(f)
    result=[]
    for i in range(0,len(texts),24):
        batch=texts[i:i+24]
        a,b=extract(vlm,np.repeat(im[None],len(batch),axis=0),batch)
        result.extend(match(head,x,y,positions,origin) for x,y in zip(a,b))
    return result

def infer(dest,plan):
    from frozen import load,check,text,visual,torch
    from network import Selector
    name=plan['chosen']['name']
    head=torch.load(plan['head'],weights_only=True,map_location='cpu')
    assert head['record']==plan['chosen']
    model=Selector().eval()
    model.load_state_dict(head['state'])
    if plan['chosen']['mode']=='stack-causal':
        cmd.TRAIN[:]=cmd.TRAIN[:5]
        cmd.PATTERNS=list(cmd.grammar())
    queries=[cmd.Command(*q) for q in plan['queries']]
    texts=[q.text for q in queries]
    vlm=load('run3')
    tokens,keep=map(torch.from_numpy,text(vlm,texts+['']))
    print('language',tokens.shape,check())
    scenes=[]
    for seed in plan['seeds']:
        with np.load(dest/f'{seed}.npz') as f:
            rgb,origin=f['rgb'],f['origin']
        dets=detect(rgb)
        xy=[d[1] for d in dets]
        im=tile(rgb,dets[:8])
        usable=0<len(dets)<=8
        old=v1(vlm,im,texts,xy,origin) if usable else [-1]*len(texts)
        scenes.append((seed,rgb,origin,dets,im,old,usable))
        print('v1',seed,check())
    if name=='base':
        del vlm
        import gc
        gc.collect()
        vlm=load('base')
    images=visual(vlm,np.stack([s[4] for s in scenes]))
    records=[]
    for (seed,rgb,origin,dets,_,old,usable),im in zip(scenes,images):
        xy=[d[1] for d in dets]
        n=len(dets)
        if usable:
            dish=plate(rgb)
            pos=torch.tensor(geometry(xy,origin,dish),dtype=torch.float32)
            with torch.inference_mode():
                logits=model(torch.from_numpy(im[:n])[None],pos[None],torch.ones(1,n,dtype=torch.bool),tokens,keep)[0]
            assert torch.isfinite(logits).all()
            picks=logits.argmax(-1).tolist()
            rules=[cmd.baseline(t,dets,origin,dish) for t in texts]
        else:
            picks=[-1]*(len(texts)+1)
            rules=[-1]*len(texts)
        rows=[dict(j=j,v2=picks[j],empty=picks[-1],v1=old[j],rule=rules[j]) for j in range(len(texts))]
        records.append(dict(seed=seed,image=digest(rgb),origin=origin.tolist(),n=n,rows=rows,
                            scores=logits.tolist() if usable else []))
        print('v2',seed,check())
    write(dest/'predictions.json',records)

def score(dest,plan):
    rows=[]
    for scene in read(dest/'predictions.json'):
        seed=scene['seed']
        with np.load(dest/f'{seed}.npz') as f:
            lab=label(seed,f['origin'],detect(f['rgb']))
        for prediction in scene['rows']:
            q=cmd.Command(*plan['queries'][prediction['j']])
            good=cmd.answer(q,lab)
            slots=lab['slots']
            hits={k:bool(j>=0 and slots[j]>=0 and good[slots[j]]) for k,j in prediction.items() if k!='j'}
            rows.append(dict(seed=seed,group=q.group,kind=q.kind,j=prediction['j'],text=q.text,
                answers=np.flatnonzero(good).tolist(),slots=slots,hits=hits,
                chance=float(good.mean()),n=len(good),colors=lab['colors']))
    write(dest/'selection.json',rows)
    print('scored',len(rows),sum(bool(r['answers']) for r in rows))

if __name__=='__main__':
    dest=path_for(sys.argv[1])
    stage=sys.argv[2]
    with (dest/(stage+'.started')).open('x'):
        dict(capture=capture,infer=infer,score=score)[stage](dest,read(dest/'plan.json'))
