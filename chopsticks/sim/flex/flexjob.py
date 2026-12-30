"""Kaggle: extract features on both GPUs, then train 3 readers. Test sentences and scenes are scored once at the end."""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(2)
import flexread as f
CAMS = ("observation.images.overview", "observation.images.wrist"); STATE = "observation.state"
RUN3 = "2991b61b4576b1d6b22578d9df01034fd504d7d8c22b4f8a41969dc45d8bc506"
ROWLEN = 24+1+f.LANG


def scenes(cfg, ids):
    """Yield (scene, pics, state) for the wanted scenes in order."""
    files = sorted(Path(cfg['scenes']).glob('scenes-*.npz')); want = set(ids); n = 0
    for path in files:
        z = np.load(path); meta = json.loads(str(z['meta']))
        if any(n+j in want for j in range(len(meta))):
            pics = z['pics']
            for j, m in enumerate(meta):
                if n+j in want: yield n+j, pics[j], np.array(m['state'], np.float32)
        n += len(meta)


def one_white(cfg): return Path(cfg['scenes'])/'white.pt'


def extract(cfg, part, start):
    import policy4 as p
    from lerobot.policies.common.vla_utils import make_att_2d_masks
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK as MASK, OBS_LANGUAGE_TOKENS as IDS
    path = Path(cfg['run3'])
    with path.open('rb') as g: assert hashlib.file_digest(g, 'sha256').hexdigest() == RUN3
    ck = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
    model = p.load_model(Path(cfg['base']), 'cuda'); p.restore(model, ck); model.requires_grad_(False).eval()
    norm = p.normalization(ck['stats'], 'cuda'); core = model.model
    rows = json.loads(Path(cfg['rows']).read_text()); by = {}
    for i, r in enumerate(rows): by.setdefault(r['scene'], []).append(i)
    ids = sorted(by)[part::2]
    net = f.Net().cuda(); net.load_state_dict(torch.load(one_white(cfg), map_location='cuda', weights_only=True), strict=False)
    out = np.lib.format.open_memmap(Path(cfg['scratch'])/f'part{part}.npy', 'w+', 'f2', (sum(len(by[i]) for i in ids), ROWLEN, 3*f.K))
    order, n = [], 0
    whole = core.vlm_with_expert.embed_image
    for k, (i, pics, state) in enumerate(scenes(cfg, ids)):
        obs = {CAMS[0]: pics[0], CAMS[1]: pics[1], STATE: state}
        idx = by[i]
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            x = p.prepare(model, norm, [dict(obs, task=rows[j]['text']) for j in idx])
            core.vlm_with_expert.embed_image = lambda im: whole(im[:1]).expand(len(im), -1, -1)
            images, masks = model.prepare_images(x)
            em, pad, att = core.embed_prefix(images, masks, x[IDS], x[MASK], state=model.prepare_state(x))
            _, kv = core.vlm_with_expert.forward(attention_mask=make_att_2d_masks(pad, att), position_ids=pad.cumsum(1)-1,
                                                 inputs_embeds=[em, None], use_cache=True)
            length = x[MASK].sum(1); assert int(length.max()) <= f.LANG, int(length.max())
            h = f.features(kv, length)
        with torch.no_grad(): h = net.pre(h).half()
        assert h.isfinite().all() and h.shape[1:] == (ROWLEN, 3*f.K)
        out[n:n+len(idx)] = h.cpu().numpy(); n += len(idx); order += idx
        if k % 250 == 0: print('extract', part, k, len(ids), round(time.monotonic()-start), 's', flush=True)
    assert n == len(out); out.flush()
    Path(cfg['scratch'], f'part{part}.json').write_text(json.dumps(order))


def train(cfg, start):
    rows = json.loads(Path(cfg['rows']).read_text()); metas = []
    for path in sorted(Path(cfg['scenes']).glob('scenes-*.npz')): metas += json.loads(str(np.load(path)['meta']))
    out = Path(cfg['out'])
    X = torch.empty((len(rows), ROWLEN, 3*f.K), dtype=torch.float16, device='cuda')
    for part in (0, 1):
        a = np.load(Path(cfg['scratch'])/f'part{part}.npy', mmap_mode='r'); order = torch.tensor(json.loads(Path(cfg['scratch'], f'part{part}.json').read_text()))
        for s in range(0, len(a), 1000): X[order[s:s+1000].cuda()] = torch.from_numpy(np.array(a[s:s+1000])).cuda()
    T = torch.full((len(rows), 6, 2), 1e6)
    for i, r in enumerate(rows):
        for j in r['ok']: T[i, j] = torch.tensor(metas[r['scene']]['xy'][j])
    T = T.cuda(); ids = {s: torch.tensor([i for i, r in enumerate(rows) if r['split'] == s]).cuda() for s in ('train', 'dev', 'final')}
    good = torch.cat([torch.tensor(metas[r['scene']]['xy']) for r in rows[:4000]])
    center, spread = good.mean(0), good.std(0)

    def score(pred, which):
        res = []
        for i, q in zip(ids[which].tolist(), pred.cpu().numpy(), strict=True):
            d = np.linalg.norm(np.array(metas[rows[i]['scene']]['xy'])-q, axis=1)
            res.append((rows[i]['group'], rows[i]['kind'], bool(int(d.argmin()) in rows[i]['ok']), float(d[rows[i]['ok']].min())))
        return res

    def predict(nets, which):
        for n in nets: n.eval()
        with torch.no_grad(): return torch.cat([f.choose(nets, X[b]) for b in ids[which].split(512)])

    nets, epochs = [], 24
    for seed in (1, 2, 3):
        torch.manual_seed(seed)
        net = f.Net(drop=.2).cuda(); net.load_state_dict(torch.load(one_white(cfg), map_location='cuda', weights_only=True), strict=False)
        net.center.copy_(center); net.spread.copy_(spread)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=.05); per = -(-len(ids['train'])//256)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=epochs*per, pct_start=.1)
        best = (-1, None)
        for e in range(1, epochs+1):
            net.train(); total = 0.
            for b in ids['train'][torch.randperm(len(ids['train']), device='cuda')].split(256):
                value = f.loss(*net(X[b]), T[b]); opt.zero_grad(); value.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sched.step(); total += float(value.detach())*len(b)
            if e % 4 == 0:
                hit = np.mean([r[2] for r in score(predict([net], 'dev'), 'dev')])
                print('seed', seed, 'epoch', e, 'loss', round(total/len(ids['train']), 3), 'dev', round(float(hit), 4), round(time.monotonic()-start), 's', flush=True)
                if hit >= best[0]: best = (hit, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
            if time.monotonic()-start > 3000: break
        net.load_state_dict(best[1]); nets.append(net)
        torch.save([{k: v.half() if v.is_floating_point() else v for k, v in n.state_dict().items()} for n in nets], out/'reader.pt')
        if time.monotonic()-start > 3000: break
    result = dict(seeds=len(nets))
    for which in ('dev', 'final'):
        res = score(predict(nets, which), which); table = {}
        for g, k, h, d in res: table.setdefault(f'{g}/{k}', []).append(h)
        result[which] = dict(right=sum(r[2] for r in res), n=len(res), median_mm=float(np.median([r[3] for r in res])), groups={k: [sum(v), len(v)] for k, v in sorted(table.items())})
        (out/f'{which}.json').write_text(json.dumps([[i, *r] for i, r in zip(ids[which].tolist(), res)]))
    (out/'summary.json').write_text(json.dumps(result, indent=1)); print(json.dumps(result), flush=True)
    # reference rows for the check on the local machine
    k = ids['final'][:6]; torch.save(dict(rows=k.cpu(), x=X[k].cpu(), pred=predict(nets, 'final')[:6].cpu()), out/'reference.pt')


if __name__ == '__main__':
    mode, start = sys.argv[1], float(sys.argv[2]); cfg = json.loads(Path('paths.json').read_text())
    train(cfg, start) if mode == 'train' else extract(cfg, int(mode[-1]), start)
