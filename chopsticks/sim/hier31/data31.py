from pathlib import Path
from collections import Counter
import pickle
import numpy as np
from corpus import training, validation, Command, words, DEV, HELD, TMP, COLORS
from plan import read, write

OUT = Path('work/hier31')
BASE = Path('work/hier3/head.pkl')
CACHE = TMP/'extended.npz'
EXTRA = OUT/'tmp/extra.npz'
FORBIDDEN = {'tomato','grass','snow','ruby','jade','pearl'}
COUNT = [
    'choose the lone bean of its color',
    'select the only one of its color',
    'get a bean whose color appears a single time',
    'pick the single bean of its color',
    'take a bean with no other beans of its color',
    'choose a bean whose color belongs to just one bean',
]
VARIANTS = ('base','one','both','spatial')

def sentences(version, final):
    rows = training(final)
    if version != 'base':
        for q in rows.copy():
            if not q.text.startswith('choose one that is '):
                continue
            name = q.text.split()[-1]
            rows.append(Command('train','color',q.color,'',f'choose one of the {name} beans'))
        if version in ('both','spatial'):
            rows += [Command('train','count',-1,'',s) for s in COUNT]
        if version == 'spatial':
            banned = HELD if final else HELD | DEV
            for c, name in enumerate(COLORS):
                for r, adj in [('near','closest to the plate'),('far','farthest from the plate'),
                               ('front','nearest the front'),('back','nearest the rear'),
                               ('left','on the far left'),('right','on the far right')]:
                    if (c,r) not in banned:
                        rows.append(Command('train','relation',c,r,
                                            f'of the {name} beans choose the one {adj}'))
    assert len({q.text for q in rows}) == len(rows)
    assert not any(FORBIDDEN.intersection(words(q.text)) for q in rows)
    assert not any((q.color,q.relation) in HELD for q in rows)
    return rows

def devset():
    qs = validation()
    for c, name in enumerate(COLORS):
        for template in ('please lift one of the {} beans','bring me any of the {} beans'):
            qs.append(Command('extra','color',c,'',template.format(name)))
        for r, adj in [('near','nearest the plate'),('far','most distant from the dish'),
                       ('front','closest to the front'),('back','closest to the rear'),
                       ('left','furthest left'),('right','furthest right')]:
            if (c,r) not in HELD | DEV:
                qs.append(Command('extra','relation',c,r,f'of the {name} beans bring me the one {adj}'))
    for s in ['please lift the lone bean of its color','bring me the only bean of its color',
              'please lift a bean whose color occurs a single time']:
        qs.append(Command('extra','count',-1,'',s))
    assert len(qs)==113 and not any((q.color,q.relation) in HELD for q in qs)
    return qs

def embeddings():
    with np.load(CACHE) as f, np.load(EXTRA) as g:
        return {**f, **g}

def inventory(rows):
    result = {}
    for target in ('all','one','of','beans','one of'):
        use = [q for q in rows if target=='all' or f' {target} ' in ' '+' '.join(words(q.text))+' ']
        result[target] = Counter(q.kind for q in use)
    return result

if __name__=='__main__':
    from frozen import load
    from embed import features
    from select_eval import capture
    dev = OUT/'dev'
    dev.mkdir()
    seeds = list(range(55000000,55000020))
    write(dev/'seeds.json',seeds)
    capture(dev,dict(seeds=seeds))
    with np.load(CACHE) as f:
        missing = sorted({w for q in sentences('spatial',True)+devset() for w in words(q.text)}-set(f))
    print('new words',missing)
    with EXTRA.open('xb') as f:
        np.savez(f,**features(load('base'),missing,[7,8,15]))
