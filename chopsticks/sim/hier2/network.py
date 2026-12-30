"""Two attention layers. Scores have shape [frame, sentence, candidate]."""
import torch
from torch import nn
import torch.nn.functional as F

class Selector(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('center',torch.zeros(960))
        self.register_buffer('mean',torch.zeros(768))
        self.register_buffer('scale',torch.ones(768))
        self.image=nn.Sequential(nn.Linear(768,32),nn.LayerNorm(32),nn.GELU())
        self.qkv=nn.Linear(32,3*32)
        self.out=nn.Sequential(nn.Linear(64,32),nn.GELU(),nn.Linear(32,24))
        self.query=nn.Linear(32,16)
        self.keys=nn.Linear(960,16)
        self.values=nn.Linear(960,16)
        self.proj=nn.Sequential(nn.Linear(256,64),nn.LayerNorm(64),nn.GELU(),nn.Linear(64,32))

    @staticmethod
    def unit(t):
        return F.normalize(t,dim=-1)*31

    @torch.no_grad()
    def setup(self,images,valid,tokens,keep):
        self.center.copy_(self.unit(tokens)[keep].mean(0))
        self.mean.copy_(images[valid].mean(0))
        self.scale.copy_(images[valid].std(0).clamp_min(.001))

    def forward(self,image,pos,valid,tokens,keep):
        # Compare each patch to the other visible patches, with a null key/value.
        h=self.image(((image-self.mean)/self.scale).clamp(-5,5))
        b,n,_=h.shape
        q,k,v=self.qkv(h).view(b,n,3,4,8).permute(2,0,3,1,4)
        mask=~valid[:,None,None,:] | torch.eye(n,dtype=torch.bool)
        att=(q@k.transpose(2,3)/8**.5).masked_fill(mask,-1e6)
        weights=F.pad(att,(0,1)).softmax(-1)[...,:-1]
        context=(weights@v).transpose(1,2).reshape(b,n,32)
        beans=self.out(torch.cat([h,context],-1))
        # Linear cross-attention. Each of four heads mixes four token
        # distributions according to a query from the contextualized bean.
        features=torch.cat([beans,4*pos],-1)
        query=self.query(features).view(b,n,4,4).softmax(-1)
        words=F.dropout((self.unit(tokens)-self.center).clamp(-5,5),.12,self.training)
        alpha=self.keys(words).masked_fill(~keep[:,:,None],-1e6).softmax(1)
        kv=alpha.transpose(1,2)@self.values(words)
        text=self.proj(kv.flatten(1))
        # Candidate-conditioned scalar attention readout plus bilinear residual.
        scores=features@text.T + query.flatten(2)@kv.mean(-1).T
        scores=scores.transpose(1,2)
        return scores.masked_fill(~valid[:,None,:],-1e6)
