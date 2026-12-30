"""After the fact: per-sentence results, and a stronger text-only opponent that learns word cues from the same 577 training sentences."""
import json, sys, re, glob, collections as C
import numpy as np
sys.path.insert(0, 'sim/flex')
import texts2
inv = texts2.inventories()
from commands import parse, satisfy
W = lambda t: re.findall('[a-z]+', t)
feat = lambda t: set(W(t)) | {a+' '+b for a, b in zip(W(t), W(t)[1:])}
op = lambda q: q.relation or q.kind
cls = sorted({op(q) for q in inv['train']}); voc = {w: i for i, w in enumerate(sorted({w for q in inv['train'] for w in feat(q.text)}))}
X = np.zeros((len(inv['train']), len(voc)+1)); Y = np.eye(len(cls))[[cls.index(op(q)) for q in inv['train']]]
for i, q in enumerate(inv['train']): X[i, [voc[w] for w in feat(q.text)]] = 1
X[:, -1] = 1; B = np.zeros((X.shape[1], len(cls)))
for _ in range(3000):
    P = np.exp(X@B-(X@B).max(1, keepdims=True)); P /= P.sum(1, keepdims=True); w = 1/Y.sum(0)[Y.argmax(1)]; B -= 3*(X.T@((P-Y)*w[:, None])/len(cls)+1e-4*B)
def learned(t):
    x = np.zeros(len(voc)+1); x[-1] = 1; x[[voc[w] for w in feat(t) if w in voc]] = 1; o = cls[int((x@B).argmax())]
    c = next((('red', 'green', 'white').index(w) for w in W(t) if w in ('red', 'green', 'white')), -1)
    return ('relation' if o in ('near', 'far', 'left', 'right', 'front', 'back') else o), c, (o if o not in ('color', 'negative', 'count') else '')
def pick(p, m, ok):
    kind, c, rel = p; col = np.array(m['colors']); xy = np.array(m['xy'])/1000
    if c < 0 and kind != 'count':
        s = np.ones(len(col), bool)
        if kind == 'relation': s = satisfy('relation', 0, rel, np.zeros(len(col), int), xy, [.038, 0])
    else: s = satisfy(kind, c, rel, col, xy, [.038, 0])
    i = np.flatnonzero(s) if s.any() else np.arange(len(xy)); return int(i[np.linalg.norm(xy[i]-[-.0048, .0015], axis=1).argmin()]) in ok
print('train sentences understood', np.mean([learned(q.text)[0] == q.kind and learned(q.text)[2] == q.relation for q in inv['train']]).round(3))
rows = json.load(open('work/flex/upload2/flex-rows.json')); M = []
for p in sorted(glob.glob('work/flex/upload/scenes-*.npz')): M += json.loads(str(np.load(p)['meta']))
S = C.defaultdict(lambda: [0, 0, 0, 0, 0]); info = {}
for i, g, k, h, d in json.load(open('work/flex/out/flex/final.json')):
    r = rows[i]; m = M[r['scene']]; s = S[r['said']]; info[r['said']] = (g, k)
    for j, v in enumerate((h, pick(parse(r['said']), m, r['ok']), pick(learned(r['said']), m, r['ok']), pick(learned(r['text']), m, r['ok']), 1)): s[j] += v
names = ('model', 'patterns', 'learned words', 'learned + colour rewrite')
for key in (lambda t: info[t], lambda t: ('all', info[t][1])):
    G = C.defaultdict(list)
    for t in S: G[key(t)].append(S[t])
    for k, v in sorted(G.items()):
        v = np.array(v); print(k, 'n', v[:, 4].sum(), {n: (int(v[:, j].sum()), round(v[:, j].sum()/v[:, 4].sum(), 3), 'sentences>=85%', int((v[:, j]/v[:, 4] >= .85).sum()), '/', len(v)) for j, n in enumerate(names)})
