"""Fresh dynamics on every trial. Only the allowed-set mask changes in v5 scoring."""
import json,sys,resource,os
import numpy as np
from frames import digest,ChopsticksEnv,instruction
from eval5 import new_beans,record_beans
from visual import start
from plan import read,path_for

def build_cache(dest,plan):
    cache={}
    for s in read(dest/'predictions.json'):
        for r in s['rows']:
            for text,j in [(plan['queries'][r['j']][-1],r['v2']),('',r['empty'])]:
                key=(s['image'],tuple(s['origin']),text)
                assert cache.setdefault(key,j)==j
    return cache

def run(env,dest,index,task,mode,answers,cache):
    env.reset(seed=task['seed'],options={'instruction':instruction('red')})
    # ColorEnv.task_status uses matches as its sole per-bean scoring mask.
    env.matches=np.isin(np.arange(len(env.ids)),answers)
    assert env.matches.any()
    text=task['text'] if mode=='v2' else ''
    row=dict(**task,mode=mode,i=index,answers=answers,beans=new_beans(env))
    def select(rgb,unused,origin):
        return cache[digest(rgb),tuple(origin),text]
    if select(env.render()['overview'],None,env.midpoint()[:2])<0:
        return dict(**row,task=text,steps=0,success=False,reason='detection')
    policy=start(env,'instruction' if text else 'empty','red',row,select)
    row['task']=text
    poses=[]
    while True:
        if mode=='v2' and env.steps%5==0:
            poses.append(env.data.qpos.copy())
        _,_,term,trunc,info=env.step(policy(env))
        assert not any(w.number for w in env.data.warning) and np.isfinite(env.data.qpos).all()
        record_beans(row['beans'],env.data.xpos[env.ids],env.steps*env.dt)
        if term or trunc:
            reason=info['failure_reason'] or ('timeout' if trunc else '')
            row.update(steps=env.steps,success=bool(info['success']),
                       reason='wrong_bean' if reason=='wrong_color' else reason)
            break
    if poses and row['success']:
        np.save(dest/f'trace-{index}.npy',poses)
    return row

def main(dest,part,total):
    plan=read(dest/'plan.json')
    cache=build_cache(dest,plan)
    answers={(r['seed'],r['j']):r['answers'] for r in read(dest/'selection.json')}
    env=ChopsticksEnv()
    env.pixels=False
    try:
        with (dest/f'roll-{part}.jsonl').open('x') as f:
            for i,t in enumerate(plan['tasks']):
                if (i//3)%total!=part:
                    continue
                for mode in ('v2','empty'):
                    r=run(env,dest,i,t,mode,answers[t['seed'],t['j']],cache)
                    print(json.dumps(r,allow_nan=False),file=f,flush=True)
                    mem,n=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,len(os.listdir('/proc/self/task'))
                    print(i,mode,r['reason'] or 'ok',mem,n)
                    assert mem<900000 and n<=2
    finally:
        env.close()

if __name__=='__main__':
    main(path_for(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
