"""Frozen attention reader; FP16 rounding and CPU preprocessing match work/point."""
import hashlib
import torch
import readout


class Reader:
    def __init__(self,path):
        self.digest=hashlib.sha256(path.read_bytes()).hexdigest()
        obj=torch.load(path,map_location='cpu',weights_only=True)
        self.att=obj['att']
        assert set(self.att)=={'q',0,1,2}
        self.model=readout.Attention(3*64+26)
        self.model.load_state_dict(obj['weights'])
        self.model.eval().requires_grad_(False)
        self.center,self.scale=obj['center'],obj['scale']

    @torch.no_grad()
    def __call__(self,kv):
        tokens,colors=[],[]
        pos=[8*r+c for r in range(4,8) for c in range(6)]
        for j,l in enumerate(kv.layers):
            def get(sl):
                return torch.cat([v.transpose(1,2)[:,sl].flatten(2) for v in (l.keys,l.values)],2)
            colors.append(get([131]))
            if j in (1,5,15):
                tokens.extend([get(pos),get(slice(64,128)).mean(1,keepdim=True),
                               get(slice(128,140)).mean(1,keepdim=True)])
        x=torch.cat(tokens+colors,1).half().float().cpu()
        assert x.shape[1:]==(94,640)
        q,z=readout.inputs(x,None,None,self.att)
        return self.model(q,z)*self.scale+self.center
