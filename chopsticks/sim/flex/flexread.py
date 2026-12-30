"""Position reader for free wording: features from the frozen SmolVLA prefix, and a small transformer over them."""
import torch
from torch import nn
POS = [8*r+c for r in range(4, 8) for c in range(6)]
LAYERS = (1, 5, 15)
WORDS = (0, 5, 15)  # layer 0 holds the plain word
LANG = 36  # longest sentence, checked
K = 64


def features(kv, n):
    """n: number of language tokens per row (128..128+n). Returns (row, 24+1+LANG, 1920) half; empty language slots are 0."""
    def get(l, sl):
        return torch.cat([v.transpose(1, 2)[:, sl].flatten(2) for v in (l.keys, l.values)], 2)
    deep = [kv.layers[j] for j in LAYERS]
    vis = torch.cat([get(l, POS) for l in deep], 2)
    wrist = torch.cat([get(l, slice(64, 128)).mean(1, keepdim=True) for l in deep], 2)
    lang = torch.cat([get(kv.layers[j], slice(128, 128+LANG)) for j in WORDS], 2).clone()
    lang[torch.arange(LANG, device=lang.device)[None] >= n[:, None]] = 0
    return torch.cat([vis, wrist, lang], 1).half()


class Net(nn.Module):
    """Each of the 24 table tokens proposes one position (mm) and a score. Inputs are whitened, so small differences count."""
    def __init__(self, d=256, drop=.1):
        super().__init__()
        self.register_buffer('vmean', torch.zeros(25, 1920)); self.register_buffer('lmean', torch.zeros(1, 1920))
        self.register_buffer('white', torch.zeros(2, 3, 640, K))
        self.register_buffer('center', torch.zeros(2)); self.register_buffer('spread', torch.ones(2))
        self.proj = nn.ModuleList([nn.Linear(3*K, d) for _ in range(2)])
        self.where = nn.Parameter(.5*torch.randn(1, 24+1+LANG, d)/d**.5*4)
        self.body = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2*d, drop, batch_first=True, norm_first=True), 3, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3))
        self.ask, self.key = nn.Linear(3*K, d), nn.Linear(3*K, d)  # direct match between the words and each table token
        self.anchor = nn.Parameter(torch.randn(24, 2)*.5)

    def fit_scale(self, x):
        """Means and whitening from training rows only."""
        x = x.float(); v, l = x[:, :25], x[:, 25:].flatten(0, 1); l = l[l.abs().sum(1) > 0]
        self.vmean.copy_(v.mean(0)); self.lmean.copy_(l.mean(0, keepdim=True))
        for g, z in enumerate(((v-self.vmean)[:, :24].flatten(0, 1), l-self.lmean)):
            for j in range(3):
                h = z[:, 640*j:640*(j+1)].double(); e, U = torch.linalg.eigh(h.T@h/len(h))
                self.white[g, j] = (U[:, -K:]/e[-K:].clamp_min(1e-8).sqrt()).float()

    def pre(self, x):
        """Whitened inputs (row, 25+LANG, 3K); empty language slots stay exactly 0."""
        x = x.float(); empty = x.abs().sum(2) == 0; raw = []
        for g, z in enumerate((x[:, :25]-self.vmean, x[:, 25:]-self.lmean)):
            raw.append(torch.cat([z[:, :, 640*j:640*(j+1)]@self.white[g, j] for j in range(3)], 2).clamp(-8, 8))
        return torch.cat(raw, 1).masked_fill(empty[:, :, None], 0)

    def forward(self, x):
        z = x.float() if x.shape[2] == 3*K else self.pre(x)
        empty = z.abs().sum(2) == 0; raw = z[:, :25], z[:, 25:]
        h = self.body(torch.cat([self.proj[g](raw[g]) for g in (0, 1)], 1)+self.where, src_key_padding_mask=empty)
        out = self.head(h[:, :24])
        keep = (~empty[:, 25:])[:, :, None].float(); words = (raw[1]*keep).sum(1)/keep.sum(1)
        score = out[:, :, 2]+(self.key(raw[0][:, :24])*self.ask(words)[:, None]).sum(2)/self.where.shape[2]**.5
        return (self.anchor+out[:, :, :2])*self.spread+self.center, score.log_softmax(1)


def loss(pred, logp, target, sigma=4.):
    """target (row, 6, 2) mm, wrong beans at 1e6: any right bean counts."""
    d = (pred[:, :, None]-target[:, None]).square().sum(3).min(2)[0]
    near = -d.clamp_max(1e8)/(2*sigma**2)
    return -torch.logsumexp(logp+near, 1).mean()


def choose(nets, x, sigma=4.):
    """Of all proposals, the one with the largest summed mixture density."""
    p, l = zip(*[n(x) for n in nets]); p, l = torch.cat(p, 1), torch.cat(l, 1)
    d = (p[:, :, None]-p[:, None]).square().sum(3)
    score = torch.logsumexp(l[:, None]-d/(2*sigma**2), 2)
    return p[torch.arange(len(p), device=p.device), score.argmax(1)]
