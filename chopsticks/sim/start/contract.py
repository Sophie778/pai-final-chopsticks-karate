"""Shared training identity. Importing this module never initializes torch threads."""
import hashlib
import json
from pathlib import Path
import plan
import cue
from rows import SEED, BATCH
from evaluate import RUN3_SHA


def contract(ds, labels):
    return dict(run3=RUN3_SHA,dataset=ds.identity,seed=SEED,steps=plan.STEPS,batch=BATCH,
                lr=[1e-4,.002],warmup=30,final_lr_ratio=.1,aux=1,
                rows='first frames only, 16 layouts x 3 words',noise=dict(probability=.75,sigma_mm=9),
                labels=hashlib.sha256(Path(labels).read_bytes()).hexdigest(),
                reader=hashlib.sha256(Path('reader.pt').read_bytes()).hexdigest(),
                arms=json.loads(Path('arms.json').read_text()),beta=cue.BETA,box=[cue.HALF,cue.WIDTH,*cue.INK],
                codec='rowwise-int8-run3-delta-v1')
