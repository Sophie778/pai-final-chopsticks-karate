# count end-to-end results by kind: .venv/bin/python sim/flex/count.py final
import json,glob,sys,re,collections as C,numpy as np
T={}
for p in glob.glob(f'work/flex/run/{sys.argv[1]}/trial-*.npz'):
    r=json.loads(str(np.load(p)['row']));i,arm=re.search(r'trial-(\d+)-(\w+)\.npz',p).groups()
    t=r['task'];k=r.get('kind') or r.get('family')
    T.setdefault(int(i),{})[arm]=(r['success'],r['outcome'],t,len(r['ok']),len(r['initial_xyz']),k)
if '-v' in sys.argv: print(list(r))
def kind(t): return 'neg' if re.search('but |except|not |other than',t) and 'bean from' not in t else ('rel' if re.search('closest|end|most|nearest|sitting|near|far',t.replace('valentine','').replace('let us','')) else 'col')
K=C.defaultdict(list)
for i,d in sorted(T.items()): K[(d['model'][5] or kind(d['model'][2]))].append(d)
for k,v in list(K.items())+[('all',list(T.values()))]:
    s=lambda a:sum(d[a][0] for d in v)
    print(k,len(v),'model',s('model'),'program',s('program'),'both',sum(d['model'][0] and d['program'][0] for d in v),'random pick',round(sum(d['model'][3]/d['model'][4] for d in v),1),*(dict(C.Counter(d[a][1] for d in v)) for a in ('model','program')))
x=np.array([[d['model'][0],d['program'][0]] for d in T.values()],float);D=x[:,0]-x[:,1]
sc=np.array(sorted(T))//3  # three requests per scene
rng=np.random.default_rng(0);u=np.unique(sc);D=np.array([T[i]['model'][0]-T[i]['program'][0] for i in sorted(T)],float)
b=[sum(D[sc==s].sum() for s in rng.choice(u,len(u))) for _ in range(4000)];print('diff',D.sum(),np.percentile(b,[2.5,97.5]))
if '-v' in sys.argv:
    for i in sorted(T): print(i,T[i]['model'][5] or kind(T[i]['model'][2]),T[i]['model'][:3],T[i]['program'][:2])
