import json,glob,sys,numpy as np
for p in sorted(glob.glob(f'work/flex/run/{sys.argv[1]}/trial-*.npz')):
    z=np.load(p);r=json.loads(str(z['row']));q=1000*np.array(r['initial_xyz'])[:,:2];c=next(x for x in r['calls'] if x['read_mm']) ;rd=np.array(c['read_mm']);tip=1000*z['tips'][70][:2]+[.38,-.2]
    f=lambda v:int(np.linalg.norm(q-v,axis=1).argmin())
    print(p[-20:-4],r['success'],r['outcome'],'|',r['task'],'| ok',r['ok'],'read->',f(rd),round(float(np.linalg.norm(q[r['ok']]-rd,axis=1).min()),1),'tip->',f(tip),'tip-read',(tip-rd).round(1),'other gap',round(float(min(np.linalg.norm(q[a]-q[b]) for a in r['ok'] for b in range(len(q)) if b not in r['ok'])),1))
