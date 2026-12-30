"""Sentences. train/dev reuse the 12-22 inventories; TEST is new wording written on 12-29 before any training."""
import sys
from pathlib import Path
if not (Path(__file__).parent/'commands.py').exists():
    sys.path[:0] = ['sim/hier', 'sim/hier2', 'sim/hier3', 'sim/hier31']

NEW = [
 (('red', 'green', 'white'), 'i would like the {} bean', 'anything will do as long as it is not {}',
  'fetch the bean whose color has no twin',
  'fetch the {} bean with the least distance to the plate', 'fetch the {} bean that is the longest way from the plate',
  'fetch the {} bean on the left end', 'fetch the {} bean on the right end',
  'fetch the {} bean on the front end', 'fetch the {} bean on the back end'),
 (('lipstick-colored', 'cactus-colored', 'polar-bear-colored'), 'could you hand over the {} bean', 'hand over something other than the {} beans',
  'hand over the bean that shares its color with no other',
  'hand over the {} bean right next to the dish', 'hand over the {} bean that is most remote from the dish',
  'hand over the {} bean on the left edge', 'hand over the {} bean on the right edge',
  'hand over the {} bean on the front edge', 'hand over the {} bean on the back edge')]


def inventories():
    from commands import Command, REL
    from data31 import sentences, devset
    test = []
    for w, (names, pos, neg, num, *forms) in enumerate(NEW):
        g = ('plain', 'newcolor')[w]
        test.append(Command(g, 'count', -1, '', num))
        for c, name in enumerate(names):
            test.append(Command(g, 'color', c, '', pos.format(name)))
            test.append(Command(g, 'negative', c, '', neg.format(name)))
            test += [Command(g, 'relation', c, r, f.format(name)) for r, f in zip(REL, forms, strict=True)]
    train = sentences('spatial', True)
    dev = devset()
    held = {q.text for q in dev}
    train = [q for q in train if q.text not in held]
    a = {q.text for q in train}
    assert not a & {q.text for q in test} and not a & {q.text for q in dev}
    assert not any(k in q.text for q in train+dev for k in ('lipstick', 'cactus', 'polar'))
    return dict(train=train, dev=dev, test=test)


def schedule(metas, sizes, seed=20261229):
    """8 sentences per scene: 2 colour, 3 relation, 2 negative, 1 count (only when some bean satisfies it)."""
    import numpy as np
    from commands import answer
    inv = inventories(); rng = np.random.default_rng(seed); rows = []
    split = ['train']*sizes[0]+['dev']*sizes[1]+['test']*sizes[2]
    for i, (m, s) in enumerate(zip(metas, split, strict=True)):
        label = dict(colors=m['colors'], xy=[[x/1000, y/1000] for x, y in m['xy']])
        kinds = {k: [q for q in inv[s] if q.kind == k] for k in ('color', 'relation', 'negative', 'count')}
        for k, n in (('color', 2), ('relation', 3), ('negative', 2), ('count', 1)):
            order = rng.permutation(len(kinds[k])); got = 0
            for j in order:
                q = kinds[k][j]; mask = answer(q, label)
                if mask.any() and not mask.all():
                    rows.append(dict(scene=i, split=s, group=q.group, kind=k, color=int(q.color), relation=q.relation, text=q.text, ok=[int(v) for v in np.flatnonzero(mask)]))
                    got += 1
                if got == n: break
    return rows


if __name__ == '__main__':
    inv = inventories()
    print({k: len(v) for k, v in inv.items()})
    import json, numpy as np
    from commands import parse, answer
    z = np.load(sorted(Path('work/flex/upload').glob('*.npz'))[0]); metas = json.loads(str(z['meta']))
    rows = schedule(metas, (0, 0, len(metas)))
    from collections import Counter
    hit, n = Counter(), Counter()
    from commands import satisfy
    for r in rows:
        m = metas[r['scene']]; xy = np.array(m['xy'])/1000
        s = satisfy(*parse(r['text']), m['colors'], xy, [.038, 0]); ids = np.flatnonzero(s) if s.any() else np.arange(len(xy))
        j = int(ids[np.linalg.norm(xy[ids]-[-.0048, .0015], axis=1).argmin()])
        n[r['group'], r['kind']] += 1; hit[r['group'], r['kind']] += j in r['ok']
    print({k: f'{hit[k]}/{n[k]}' for k in n})
