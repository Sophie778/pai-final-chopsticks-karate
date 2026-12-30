"""One linear map per modality. No detector colour or task parsing in the learned selector."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from frames import digest
from vision5 import detect

OUT=Path('work/hier')

def match(head,image,text,positions,origin):
    target=int(np.argmax(text@head['words']+head['words_bias']))
    scores=image[:len(positions)]@head['patches']+head['patches_bias']
    # Among predicted matches use the teacher's visible tie-break.
    ids=np.flatnonzero(scores.argmax(1)==target)
    d=np.linalg.norm(np.asarray(positions)-origin,axis=1)
    j=ids[np.argmin(d[ids])] if len(ids) else scores[:,target].argmax()
    return int(j)

@lru_cache(maxsize=1)
def load_cache():
    with np.load(OUT/'head.npz') as z:
        head=dict(z)
    with np.load(OUT/'cache.npz') as z:
        cache={(h,t):(im,q) for h,t,im,q in zip(z['hash'],z['task'],z['image'],z['text'],strict=True)}
    return head,cache

def lookup(rgb,task,origin):
    head,cache=load_cache()
    image,text=cache[digest(rgb),task]
    return match(head,image,text,[p for _,p,_,_ in detect(rgb)],origin)

class Online:
    """Compute a fresh VLM prefix for any initial overview and instruction."""
    def __init__(self):
        from prefix import load
        self.model=load()
        with np.load(OUT/'head.npz') as z:
            self.head=dict(z)

    def __call__(self,rgb,task,origin):
        from prefix import extract
        from frames import tile
        dets=detect(rgb)
        if not 0<len(dets)<=8:raise ValueError('no usable candidate set')
        image,text=extract(self.model.model.vlm_with_expert,tile(rgb,dets)[None],[task])
        return match(self.head,image[0],text[0],[p for _,p,_,_ in dets],origin)
