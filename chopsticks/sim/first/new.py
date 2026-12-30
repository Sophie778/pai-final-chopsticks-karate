"""Approach weights trained on first frames only (test 17, arm C), and 8-draw mean plans for old and new weights."""
import torch
from pathlib import Path
FILE = Path('work/start/out/point-comparison/C.pt')
DRAWS = 8


def load(policy):
    ck = torch.load(FILE, map_location='cpu', weights_only=True, mmap=True)
    assert ck['step'] == 5000 and ck['arm'] == 'C'
    # each weight set was trained with its own centre and scale
    policy.frames = dict(old=(policy.center, policy.scale), first=(ck['center'].clone(), ck['scale'].clone()))
    new = {}
    for k, v in ck['delta'].items():
        d = (v['q'].float()*v['scale']).reshape(v['shape'])
        new[k] = d if k == 'point.weight' else policy.run3[k].float()+d
    assert new.keys() == policy.point.keys(), (len(new), len(policy.point))
    policy.old, policy.first = policy.point, new


def use(policy, which):
    """policy.point is what select('point') installs."""
    policy.point, policy.mode = getattr(policy, which), None
    policy.select('point')


def features(kv):
    """The 94 rows Policy.read uses."""
    tokens, colors = [], []
    pos = [8*r+c for r in range(4, 8) for c in range(6)]
    for j, l in enumerate(kv.layers):
        def get(sl):
            return torch.cat([v.transpose(1, 2)[:, sl].flatten(2) for v in (l.keys, l.values)], 2)
        colors.append(get([131]))
        if j in (1, 5, 15):
            tokens.extend([get(pos), get(slice(64, 128)).mean(1, keepdim=True), get(slice(128, 140)).mean(1, keepdim=True)])
    return torch.cat(tokens+colors, 1).half()


class Reader5:
    """Mean of the five refitted position readers (sim/reader/train.py), on the same 94 feature rows."""
    def __init__(self, path='work/reader/reader.pt'):
        import readout
        o = torch.load(path, map_location='cpu', weights_only=True)
        self.inputs, self.att, self.center, self.scale = readout.inputs, o['att'], o['center'], o['scale']
        self.nets = []
        for w in o['weights']:
            m = readout.Attention(3*64+26).eval(); m.load_state_dict(w); self.nets.append(m)

    def __call__(self, kv):
        q, z = self.inputs(features(kv).float(), None, None, self.att)
        return torch.stack([m(q, z) for m in self.nets]).mean(0)*self.scale+self.center


def plans(policy, obs, seed, arms, eps=None, reader=None, shift=None):
    """arms: (which weights, gain). shift: mm added to the read position, per weights.
    One frozen prefix; returns the 8 motions of each arm, and the read position."""
    from policy import prepare, make_att_2d_masks, euler_integrate, IDS, MASK
    from transformers import DynamicCache
    with torch.inference_mode():
        torch.manual_seed(seed)
        model, core = policy.model, policy.model.model
        model.reset()
        x = prepare(model, policy.norm, [obs])
        images, imasks = model.prepare_images(x)
        em, pad, att = core.embed_prefix(images, imasks, x[IDS], x[MASK], state=model.prepare_state(x))
        _, kv = core.vlm_with_expert.forward(attention_mask=make_att_2d_masks(pad, att), position_ids=pad.cumsum(1)-1,
                                             inputs_embeds=[em, None], use_cache=True)
        read = (reader or policy.read)(kv)
        if eps is None:
            eps = torch.cat([core.sample_noise((1, 20, 32), 'cpu') for _ in range(DRAWS)])
        n = len(eps)
        ids, wide = torch.zeros(n, dtype=torch.long), DynamicCache()
        for j, l in enumerate(kv.layers):
            wide.update(l.keys.index_select(0, ids), l.values.index_select(0, ids), j)
        many = (pad[ids], wide)
        mean, std = policy.norm['action']
        out = {}
        for which, g in arms:
            use(policy, which)
            centre, scale = policy.frames[which]
            delta = model.point(g*(read+torch.tensor((shift or {}).get(which, (0., 0.)))-centre)/scale)[:, None, :]
            h = core.action_time_mlp_out.register_forward_hook(lambda m, a, o: o+delta)
            try:
                c = euler_integrate(lambda a, t: core.denoise_step(*many, a, t), eps, core.config.num_steps)[:, :, :26]
            finally:
                h.remove()
            c = (c.float()*std+mean).numpy()
            assert c.shape == (n, 20, 26)
            out[which, g] = c
        return out, read[0].tolist()
