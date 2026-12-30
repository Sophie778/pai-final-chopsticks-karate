"""New random scenes (seeds 63000000-, never used for scoring): frozen SmolVLA features of the first picture x 3 words."""
import json, sys, time
from pathlib import Path
sys.path[:0] = ['sim/reach', 'sim/first']
import run as reach  # sets the two-thread limit before numpy
import numpy as np
from core import *
import common
from common import env_for
from policy4 import CAMS
import codecpic
from new import features
base = reach.base
OUT = base.OUT = Path('work/reader')
FIRST, SHAPE = 63000000, (3, 94, 640)
SIZE = int(np.prod(SHAPE))*2


def main(n):
    from runtime import retire_numpy_worker
    retire_numpy_worker()
    from policy import Policy, prepare, make_att_2d_masks, IDS, MASK
    import torch
    policy = Policy()
    model, core = policy.model, policy.model.model
    # The three rows share the pictures: run the picture encoder once.
    whole = core.vlm_with_expert.embed_image
    core.vlm_with_expert.embed_image = lambda im: whole(im[:1]).expand(len(im), -1, -1)
    index, data = OUT/'scenes.jsonl', OUT/'features.f16'
    done = [json.loads(l) for l in index.read_text().splitlines()] if index.exists() else []
    data.touch()
    with data.open('r+b') as f:
        f.truncate(len(done)*SIZE)
    envs = {}
    for i in range(len(done), n):
        t0, seed = time.monotonic(), FIRST+i
        k = int(np.random.default_rng(seed).integers(3, 7))  # bean count, as env_for
        if k not in envs:
            envs[k] = env_for(seed)
        e = envs[k]
        e.reset(seed=seed, options={'instruction': instruction(COLORS[0])})
        obs = base.observation(e, '')
        xyz, col = e.data.xpos[e.ids].copy(), e.colors.copy()
        for c in CAMS:
            obs[c] = codecpic.through(obs[c])
        t1 = time.monotonic()
        with torch.inference_mode():
            x = prepare(model, policy.norm, [dict(obs, task=instruction(c)) for c in COLORS])
            images, imasks = model.prepare_images(x)
            em, pad, att = core.embed_prefix(images, imasks, x[IDS], x[MASK], state=model.prepare_state(x))
            _, kv = core.vlm_with_expert.forward(attention_mask=make_att_2d_masks(pad, att), position_ids=pad.cumsum(1)-1,
                                                 inputs_embeds=[em, None], use_cache=True)
            h = features(kv); read = policy.read(kv)
        assert tuple(h.shape) == SHAPE and h.isfinite().all()
        with data.open('ab') as f:
            f.write(h.numpy().tobytes())
        with index.open('a') as f:
            f.write(json.dumps(dict(seed=seed, xy=(1000*xyz[:, :2]).tolist(), colors=col.tolist(), read=read.tolist()))+'\n')
        if i < 12 or i % 100 == 0:
            print(i, k, 'scene', round(t1-t0, 2), 'model', round(time.monotonic()-t1, 2), '', flush=True)
    for e in envs.values():
        e.close()


def same():
    """Reused vs fresh simulator give identical pictures and beans."""
    e = None
    for s in range(FIRST, FIRST+40):
        k = int(np.random.default_rng(s).integers(3, 7))
        if k != 4: continue
        if e is None: e = env_for(s)
        g = env_for(s); t = []
        for v in (e, g):
            v.reset(seed=s, options={'instruction': instruction(COLORS[0])})
            t.append((base.observation(v, ''), v.data.xpos[v.ids].copy(), v.colors.copy()))
        a, b = t
        print(s, all(np.array_equal(a[0][q], b[0][q]) for q in a[0]), np.array_equal(a[1], b[1]), np.array_equal(a[2], b[2]), flush=True)
        g.close()


if __name__ == '__main__':
    same() if sys.argv[1] == 'same' else main(int(sys.argv[1]))
