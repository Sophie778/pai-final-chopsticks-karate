"""Frozen run3 prefix, trainable action expert and bias-free position projection."""
from contextlib import contextmanager
import torch
from transformers import DynamicCache
from lerobot.policies.common.flow_matching import euler_integrate, FlowConvention, make_flow_matching_inputs
from lerobot.policies.common.vla_utils import make_att_2d_masks
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK as MASK, OBS_LANGUAGE_TOKENS as IDS
import policy4 as p
import numpy as np
import cue


def params(model):
    return {k:v for k,v in model.named_parameters() if k.startswith(
        ('model.vlm_with_expert.lm_expert.','model.action_','point.'))}


def setup(model, train=False, point=True):
    model.requires_grad_(False).eval()
    model.point = torch.nn.Linear(2,model.model.action_time_mlp_out.out_features,bias=False,
                                  device=next(model.parameters()).device)
    with torch.no_grad():
        model.point.weight.zero_()
    for k,v in params(model).items():
        v.requires_grad_(train and (point or k != 'point.weight'))
    assert sum(v.numel() for v in params(model).values()) == 99850752


@contextmanager
def add_point(model,z):
    if z is None:
        yield
        return
    delta = model.point(z)[:,None,:]
    handle = model.model.action_time_mlp_out.register_forward_hook(lambda m,args,out:out+delta)
    try:
        yield
    finally:
        handle.remove()


@torch.no_grad()
def prefix(model,norm,rows,marks=None):
    """marks: one boxed first frame per row, or None. None rows see exactly the original two images."""
    core = model.model
    x = p.prepare(model,norm,[obs for obs,_ in rows])
    imgs,imasks = model.prepare_images(x)
    if marks is not None:
        assert len(marks) == len(rows)
        blank = np.zeros((224,224,3),np.uint8)
        pics = torch.from_numpy(np.stack([blank if m is None else m for m in marks])).permute(0,3,1,2).to(imgs[0].device)
        extra,_ = model.prepare_images({p.CAMS[0]:pics})
        imgs = [*imgs,*extra]
        imasks = [*imasks,torch.tensor([m is not None for m in marks],device=imgs[0].device)]
    em,pad,att = core.embed_prefix(imgs,imasks,x[IDS],x[MASK],state=model.prepare_state(x))
    _,kv = core.vlm_with_expert.forward(attention_mask=make_att_2d_masks(pad,att),
              position_ids=pad.cumsum(1)-1,inputs_embeds=[em,None],use_cache=True)
    assert pad.shape == (len(rows),177 if marks is None else 241)
    assert x[MASK].sum(1).tolist() == [12]*len(rows)
    return pad,kv


def subset(pad,cache,ids):
    ids = torch.as_tensor(ids,device=pad.device)
    kv = DynamicCache()
    for j,l in enumerate(cache.layers):
        kv.update(l.keys.index_select(0,ids),l.values.index_select(0,ids),j)
    return pad[ids],kv


@torch.no_grad()
def predict(model,pad,kv,eps,z):
    with add_point(model,z):
        a = euler_integrate(lambda x,t:model.model.denoise_step(pad,kv,x,t),eps,
                            model.config.num_steps)
    assert a.shape == (len(eps),20,32) and a.isfinite().all()
    return a[:,:,:26].float()


VALID = [*range(140),176]


@torch.no_grad()
def pack(pad,kv):
    """Frozen prefix of whole layouts -> CPU half tensor (row, layer, key/value, head, token, dim)."""
    assert pad[:,VALID].all() and int(pad.sum()) == 141*len(pad)
    return torch.stack([torch.stack([l.keys[:,:,VALID],l.values[:,:,VALID]],1) for l in kv.layers],1).half().cpu()


def unpack(bank,rows,device):
    a = bank.index_select(0,torch.as_tensor(rows)).to(device).float()
    kv = DynamicCache()
    for j in range(a.shape[1]):
        kv.update(a[:,j,0],a[:,j,1],j)
    return torch.ones((len(rows),141),dtype=torch.bool,device=device),kv


def copy(kv):
    out = DynamicCache()
    for j,l in enumerate(kv.layers):
        out.update(l.keys,l.values,j)
    return out


def objective(model,pad,kv,action,z,seed):
    """Whole layouts in threes (red, green, white). Same losses as before, on first frames only."""
    core = model.model
    b = len(action)
    torch.manual_seed(seed)
    t = core.sample_time(b,action.device)
    x,u,_ = make_flow_matching_inputs(torch.nn.functional.pad(action,(0,6)),core.sample_noise((b,20,32),action.device),t,
                                      convention=FlowConvention.NOISE_AT_ONE)
    with add_point(model,z):
        v = core.denoise_step(pad,copy(kv),x,t)
    flow = (v[:,:,:26].float()-u[:,:,:26]).square().mean()
    shared = core.sample_noise((b//3,20,32),action.device).repeat_interleave(3,0)
    with add_point(model,z):
        velocity = core.denoise_step(pad,copy(kv),shared,action.new_ones(b))
    residual = ((shared[:,-1]-velocity[:,-1].float())[:,[0,1,5]]-action[:,-1,[0,1,5]]).reshape(-1,3,3)
    aux = (residual-residual.roll(-1,1)).square().mean()
    return flow,aux


def noisy_z(xy,center,scale,step,blur):
    gen = torch.Generator().manual_seed(91300000+step)
    # 25% clean / 75% noisy on approach. Independent axes, sigma=9 mm.
    noisy = (torch.rand(len(xy),generator=gen) < .75) & blur
    coords = xy.cpu()+9*torch.randn(xy.shape,generator=gen)*noisy[:,None]
    z = (coords-center.cpu())/scale.cpu()
    return z
