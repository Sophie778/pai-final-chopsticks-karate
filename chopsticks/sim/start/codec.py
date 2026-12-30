"""Row-scaled int8 run3 deltas. Both arms are evaluated after this same codec."""
import torch


def atomic_save(payload, path):
    import os
    temp = path.with_suffix('.tmp')
    try:
        with temp.open('wb') as stream:
            torch.save(payload,stream)
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(path)
        fd = os.open(path.parent,os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        temp.unlink(missing_ok=True)


def encode(weights, origin):
    out, errors = {}, {}
    for key,value in weights.items():
        delta = value.float().cpu() - origin[key].float().cpu()
        flat = delta.reshape(delta.shape[0] if delta.ndim > 1 else 1,-1)
        scale = flat.abs().amax(1,keepdim=True).clamp_min(1e-30)/127
        q = (flat/scale).round().clamp(-127,127).to(torch.int8)
        errors[key] = float((flat-q.float()*scale).abs().max())
        out[key] = dict(q=q,scale=scale,shape=list(delta.shape))
    return out,errors


def decode(delta, origin):
    assert delta.keys() == origin.keys()
    return {k:origin[k].float().cpu()+(v['q'].float()*v['scale']).reshape(v['shape'])
            for k,v in delta.items()}


def size_bound(weights):
    return sum(t.numel()+4*(t.shape[0] if t.ndim>1 else 1) for t in weights.values())+2_000_000
