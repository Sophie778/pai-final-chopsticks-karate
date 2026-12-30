"""Prepare RGB candidate patches. Labels and benchmark truth are kept separate."""
import hashlib
import json
import os
from pathlib import Path
import av
import cv2
import mujoco as mj
import numpy as np
from eval5 import SCENES, ChopsticksEnv, instruction
from chopsticks_env import sample_layout
from vision5 import detect, COLORS, rule

OUT=Path('work/hier')
ROOT=Path('work/smolvla/dataset-v5')
MAX=8

def digest(rgb):
    return hashlib.sha256(rgb.tobytes()).hexdigest()

def tile(rgb,dets):
    # Each candidate occupies one 16 x 16 SigLIP patch, in x order.
    # Padding is uniform, independent of colour and task.
    a=np.full((64,64,3),115,np.uint8)
    for j,(_,_,uv,_) in enumerate(dets):
        y,x=divmod(j,4)
        patch=cv2.getRectSubPix(rgb,(12,10),tuple(uv))
        a[y*16:y*16+16,x*16:x*16+16]=cv2.resize(patch,(16,16))
    return a

def read(path,index):
    with av.open(str(ROOT/path)) as video:
        stream=video.streams.video[0]
        stream.thread_count=1
        video.seek(round(index/10/stream.time_base),stream=stream)
        for frame in video.decode(stream):
            if frame.time*10>=index-.01:
                assert abs(frame.time*10-index)<.01
                return frame.to_ndarray(format='rgb24')
    raise ValueError((path,index))

def saved():
    ds=json.loads((ROOT/'smolvla-v5.json').read_text())
    state=np.load(ROOT/'observation.state.npy',mmap_mode='r')
    # FK from the same 32 robot joints as observation.state.
    env=ChopsticksEnv()
    try:
        for split in ('train','validation'):
            for i in ds[split]:
                ep=ds['episodes'][i]
                env.data.qpos[:32]=state[i,0]
                mj.mj_fwdPosition(env.model,env.data)
                origin=env.midpoint()[:2]
                rgb=read(*ep['clips']['observation.images.overview'])
                yield split,ep['seed'],ep['task'],rgb,origin
    finally:
        env.close()

def live():
    env=ChopsticksEnv()
    env.pixels=False
    try:
        for seed in SCENES:
            env.reset(seed=seed)
            rgb=env.render()['overview']
            for color in COLORS:
                yield 'test',seed,instruction(color),rgb,env.midpoint()[:2]
    finally:
        env.close()

def label(seed,origin,dets):
    # Reproduce layout solely for training labels and detached scoring.
    rng=np.random.default_rng(seed)
    n=int(rng.integers(3,7))
    xy=sample_layout(rng,n)
    colors=rng.permutation(np.r_[np.arange(3),rng.integers(3,size=n-3)])
    from color_env import nearest
    targets=[nearest(xy,origin,colors==c) for c in range(3)]
    slots=[]
    for _,p,_,_ in dets:
        d=np.linalg.norm(xy-p,axis=1)
        slots.append(int(np.argmin(d)) if d.min()<.005 else -1)
    return dict(xy=xy.tolist(),colors=colors.tolist(),targets=targets,slots=slots)

def prepare(source,name):
    samples,labels,images=[],[],[]
    for split,seed,task,rgb,origin in source:
        dets=detect(rgb)
        assert 0<len(dets)<=MAX,(seed,dets)
        images.append(tile(rgb,dets))
        samples.append(dict(split=split,seed=seed,task=task,image=digest(rgb),
                            origin=origin.tolist(),positions=[p.tolist() for _,p,_,_ in dets],
                            rule=[rule(dets,c,origin) for c in range(3)]))
        labels.append(label(seed,origin,dets))
        if len(samples)%300==0:print(len(samples),len(os.listdir('/proc/self/task')))
    np.save(OUT/f'tmp/{name}.npy',images)
    for key,obj in [('samples',samples),('labels',labels)]:
        (OUT/f'{name}-{key}.json').write_text(json.dumps(obj))
    print(name,len(samples),sum(len(set(r['slots'])-{-1})<len(r['xy']) for r in labels),
          sum(-1 in r['slots'] for r in labels))

if __name__=='__main__':
    prepare(saved(),'v5')
    prepare(live(),'live')
