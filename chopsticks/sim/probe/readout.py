from pathlib import Path
import time, resource, gc, json
import numpy as np
import torch
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
from torch import nn
from truth import labels

out=Path('work/probe')
names=['base','run3','direct']
def log(*a):
    print(time.strftime('%T'),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,*a)

def rows(test,j,n):
    m=4 if test else 3
    path=out/('test.bin' if test else 'train.bin')
    data=np.memmap(path,dtype='float16',mode='c',shape=(n,2,m,94,640))
    return torch.from_numpy(data[:,min(j,1)]).float().flatten(0,1)

def pca(z,d):
    # Same projection at every position. Fit on training rows only.
    z=z.flatten(0,-2)
    eig,U=torch.linalg.eigh(z.T@z/len(z))
    return U[:,-d:]/eig[-d:].clamp_min(1e-10).sqrt()

def queries(x,n,params):
    q=x[:,78]  # colour token in the layer 0 KV cache
    if 'q' not in params:
        mean=q[:n].mean(0)
        params['q']=(mean,pca(q[:n]-mean,2))
    mean,A=params['q']
    return (q-mean)@A

def inputs(x,n,direct,params):
    q=queries(x,n,params)
    if direct is not None:
        z=direct
    else:
        tokens=[]
        for l in range(3):
            raw=x[:,l*26:(l+1)*26]
            if l not in params:
                mean=raw[:n].mean(0)
                h=raw[:n]-mean
                scale=h.square().mean((0,2),keepdim=True).sqrt().clamp_min(1e-6)
                params[l]=(mean,scale,pca(h/scale,64))
                del h
            mean,scale,A=params[l]
            tokens.append(((raw-mean)/scale)@A)
        z=torch.cat(tokens,2)
    t=z.size(1)
    idmat=torch.eye(t).expand(len(z),-1,-1)*t**.5
    return q,torch.cat([z,idmat],-1)

class Attention(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.query=nn.Linear(2,64)
        self.kv=nn.Linear(d,128,bias=False)
        self.read=nn.Linear(64,2)
    def forward(self,q,x):
        b,t,d=x.shape
        Q=self.query(q).view(b,4,1,16)
        K,V=self.kv(x).view(b,t,2,4,16).permute(2,0,3,1,4)
        A=torch.softmax(Q@K.transpose(-1,-2)/4,-1)
        return self.read((A@V).reshape(b,64))

def learn(q,z,y,n,wd,epochs):
    torch.manual_seed(271)
    model=Attention(z.size(-1))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=wd)
    for e in range(1,epochs+1):
        model.train()
        for ind in torch.randperm(n).split(96):
            loss=(model(q[ind],z[ind])-y[ind]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if e in (10,25,50,100,180) or e==epochs:
            yield e,model.eval()

@torch.no_grad()
def evaluate(model,q,z):
    return torch.cat([model(q[r:r+256],z[r:r+256]) for r in range(0,len(q),256)])

def ridge_x(x,n,direct,params):
    if direct is not None:
        return torch.cat([queries(x,n,params),direct.flatten(1)],1)
    # each of 94 positions gets one scalar, for fixed affine preprocessing
    if 'mu' not in params:
        mu=x[:n].mean(0)
        scale=torch.cat([(part-mu).square().mean(2) for part in x[:n].split(128)]).mean(0).sqrt()
        params.update(mu=mu,scale=scale.clamp_min(1e-6))
    return ((x-params['mu'])/params['scale'][:,None]).flatten(1)

def ridge(X,y,n,select):
    # Kernel rescaled so that the mean training diagonal is one.
    mu=X[:n].mean(0)
    X.sub_(mu)
    scale=X[:n].norm()/n**.5
    X.div_(scale)
    K=X@X[:n].T
    avg=y[:n].mean(0)
    for lam in select:
        if X.shape[1]<n:
            S=X[:n].T@X[:n]
            S.diagonal().add_(lam)
            W=torch.linalg.solve(S.double(),X[:n].double().T@(y[:n]-avg).double()).float()
            pred=X[n:]@W+avg
        else:
            S=K[:n].double()
            S.diagonal().add_(lam)
            alpha=torch.cholesky_solve((y[:n]-avg).double(),torch.linalg.cholesky(S)).float()
            pred=K[n:]@alpha+avg
            if n==len(X): W=X.T@alpha
        if n==len(X):
            yield lam,dict(weight=W/scale,bias=avg-mu@(W/scale))
        else:
            yield lam,pred

def prepare_y(y,idx,n,oracle):
    target=torch.tensor(y[idx],dtype=torch.float32)
    center=target[:n].mean((0,1))
    scale=target[:n].std((0,1))
    target=(target-center)/scale
    direct=target.repeat_interleave(3,dim=0) if oracle else None
    return target.flatten(0,1),center,scale,direct

def score(p,xy,c,y):
    pred=p.reshape(-1,3,2).numpy()
    d=np.linalg.norm(pred[:,:,None]-xy[:,None],axis=-1)
    nearest=np.take_along_axis(c,np.where(c[:,None]>=0,d,np.inf).argmin(2),1)
    return [float((nearest==np.arange(3)).mean()),float(np.linalg.norm(pred-y,axis=2).mean())]

def fit(j,seeds,xy,c,y):
    name=names[j]
    N=len(seeds)
    order=np.random.default_rng(20261223).permutation(N)
    x=rows(False,j,N).view(N,3,94,640)[order].flatten(0,1)
    if j==2: x=x[:,78:79].clone().expand(-1,94,-1)
    res={}
    for n in [N-100,N]:
        train=n*3
        target,center,scale,direct=prepare_y(y,order,n,j==2)
        if n<N:
            sub=order[n:]
            def assess(pred): return score(pred*scale+center,xy[sub],c[sub],y[sub])
        params={}
        X=ridge_x(x,train,direct,params)
        choices=[.0001,.001,.01,.1,1,10,100] if n<N else [res['lambda']]
        for lam,r in ridge(X,target,train,choices):
            if n<N:
                res.setdefault('ridge',[]).append([lam,*assess(r)])
            else:
                rparams=dict(**params,**r)
        del X
        if n<N:
            res['lambda']=min(res['ridge'],key=lambda a:(-a[1],a[2]))[0]
            log(name,'ridge',res)
        params={}
        q,z=inputs(x,train,direct,params)
        if n<N:
            for wd in [.001,.1]:
                for ep,model in learn(q,z,target,train,wd,180):
                    res.setdefault('attention',[]).append([wd,ep,*assess(evaluate(model,q[train:],z[train:]))])
            res['wd'],res['epochs']=min(res['attention'],key=lambda a:(-a[2],a[3]))[:2]
            log(name,'attention',res['attention'],res['wd'],res['epochs'])
        else:
            for ep,model in learn(q,z,target,train,res['wd'],res['epochs']): pass
            torch.save(dict(ridge=rparams,att=params,weights=model.state_dict(),center=center,scale=scale),out/(name+'.pt'))
            res['parameters']=sum(p.numel() for p in model.parameters())
            log(name,'final',ep,res['parameters'])
        del q,z
    return res

def infer(j,x,y):
    obj=torch.load(out/(names[j]+'.pt'),map_location='cpu',weights_only=True)
    scale,center=obj['scale'],obj['center']
    direct=((torch.tensor(y,dtype=torch.float32)-center)/scale).repeat_interleave(4,0) if j==2 else None
    r=obj['ridge']
    linear=ridge_x(x,None,direct,r)@r['weight']+r['bias']
    q,z=inputs(x,None,direct,obj['att'])
    model=Attention(z.size(-1))
    model.load_state_dict(obj['weights'])
    pred=evaluate(model.eval(),q,z)
    return [((p*scale+center).reshape(-1,4,2)).double().numpy() for p in (linear,pred)]

if __name__=='__main__':
    assert (out/'train.bin').stat().st_size==950*721920
    truth=labels(False)
    assert len(truth[0])==950
    stats={}
    for i,name in enumerate(names):
        stats[name]=fit(i,*truth)
        gc.collect()
    (out/'inner.json').write_text(json.dumps(stats,indent=2,allow_nan=False))
    log('complete')
