"""Freeze every sentence and the paired rollout schedule before opening any scene."""
import random,json,hashlib,sys
from pathlib import Path
import commands as cmd

OUT=Path('work/hier2')
def read(path):
    return json.loads(path.read_text())

def write(path,data):
    with path.open('x') as f:
        json.dump(data,f,indent=2,allow_nan=False)

def path_for(stage):
    assert stage in ('smoke','final')
    return OUT/stage

def main(stage):
    dest=path_for(stage)
    dest.mkdir(exist_ok=False)
    choices=[read(f)['chosen'] for f in sorted(OUT.glob('stack-*-validation.json'))]
    best=max(choices,key=lambda c:c['stats']['dev'][0])
    head=OUT/(best['mode']+'-'+best['name']+'.pt')
    if best['mode']!='stack-wide':
        cmd.TRAIN[:]=cmd.TRAIN[:5]
        cmd.train[:]=cmd.train[:110]
        cmd.PATTERNS=list(cmd.grammar())
    assert all(cmd.parse(q.text)==q[1:4] for q in cmd.train)
    assert all(not any(r.fullmatch(q.text) for r,*_ in cmd.PATTERNS) for q in cmd.test if q.group=='a')
    assert all(cmd.parse(q.text)==q[1:4] for q in cmd.test if q.group=='b')
    if stage=='smoke':
        seeds=[next(r['seed'] for r in read(Path('work/hier/v5-samples.json')) if r['split']=='validation')]
        queries=cmd.dev
    else:
        assert len(choices)==2
        seeds=list(range(53000000,53000020))
        queries=cmd.test
    rng=random.Random(20261222)
    kinds=['color','relation','negative']
    def order(k):
        ids=[j for j,q in enumerate(queries) if q.kind==k]
        rng.shuffle(ids)
        return ids
    rotation={k:order(k) for k in kinds}
    tasks=[]
    for i,seed in enumerate(seeds):
        for k in kinds:
            ids=rotation[k]
            j=ids[i%len(ids)]
            tasks.append(dict(seed=seed,j=j,kind=k,text=queries[j].text))
    paths=[head,Path('work/hier/head.npz'),Path('work/smolvla/run3/best.pt'),
           *sorted(Path('sim/hier2').glob('*.py')),*sorted(Path('sim/hier').glob('*.py'))]
    hashes={}
    for p in paths:
        with p.open('rb') as f:
            hashes[str(p)]=hashlib.file_digest(f,'sha256').hexdigest()
    write(dest/'plan.json',dict(stage=stage,chosen=best,head=str(head),hashes=hashes,
          seeds=seeds,train=cmd.train,validation=cmd.dev,queries=queries,
          rng=20261222,order=rotation,tasks=tasks))
    print(stage,head,len(tasks))

if __name__=='__main__':
    main(sys.argv[1])
