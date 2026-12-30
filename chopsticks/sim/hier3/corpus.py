"""Build separate inventories. Only training templates supply supervision."""
from pathlib import Path
import re
import commands as c
from commands import Command, REL, COLORS

ROOT=Path('work/hier3')
TMP=ROOT/'tmp'
HELD=c.HELD | {(0,'back'),(1,'left'),(2,'near')}
DEV={(0,'left'),(1,'back'),(2,'right')}
assert not HELD & DEV and len(HELD)==6
# Extra color names, always crossed with the same relation inventory.
NAMES=[
    ('cherry','leaf','chalk'),('strawberry','mint','cloud'),
    ('crimson','olive','cream'),('blood','forest','cotton'),('raspberry','spinach','rice'),
    ('cranberry','broccoli','marshmallow'),('firetruck','frog','paper'),
    ('cardinal','cucumber','sugar'),('lobster','cabbage','salt'),
    ('brick','moss','porcelain'),('ketchup','lettuce','coconut'),
    ('poppy','shamrock','dove'),('radish','pea','yogurt'),
    ('chili','basil','flour'),('beet','fern','swan'),('burgundy','leek','garlic')
]
def words(text):
    return re.findall('[a-z]+',text.lower())

def expand(group,templates,pairs):
    for names,pos,neg,num,*forms in templates:
        if group!='b':
            yield Command(group,'count',-1,'',num)
        for i,name in enumerate(names):
            if group!='b':
                yield Command(group,'color',i,'',pos.format(name))
                yield Command(group,'negative',i,'',neg.format(name))
            for r,f in zip(REL,forms,strict=True):
                if ((i,r) in pairs)==(group=='b'):
                    yield Command(group,'relation',i,r,f.format(name))

def training(final=False,balanced=True,wide=True):
    banned=HELD if final else HELD|DEV
    rows=list(c.TRAIN[:5])
    if wide:
        for i,names in enumerate(NAMES):
            row=c.TRAIN[i%5]
            rows.append((tuple(w+'-colored' for w in names),*row[1:]))
    train=list(expand('train',rows,banned))
    if balanced:
        for row in rows[:5]:
            for r,t in zip(REL,row[4:],strict=True):
                train.append(Command('train','relation',-1,r,' '.join(t.format('').split())))
        for names,*_ in rows:
            for i,name in enumerate(names):
                for t in ('choose one that is {}','take any {} bean','pick a {} bean'):
                    train.append(Command('train','color',i,'',t.format(name)))
    train=list(dict.fromkeys(train))
    assert not any((q.color,q.relation) in banned for q in train)
    assert not any(set(words(q.text)) & {'tomato','grass','snow','ruby','jade','pearl'} for q in train)
    return train

def validation():
    dev=list(expand('a',c.DEV,HELD|DEV))+list(expand('b',c.TRAIN[:1],DEV))
    for i,names in enumerate([('fire','lawn','marble'),('ruby','jade','pearl'),('apple','parsley','vanilla'),('wine','clover','pillow')]):
        row=(tuple(w+'-colored' for w in names),*c.DEV[i%2][1:])
        dev.extend(q for q in expand('a',[row],HELD|DEV) if q.color>=0)
    assert not any((q.color,q.relation) in HELD for q in dev)
    return dev

def evaluation():
    return list(expand('a',c.TEST,HELD))+list(expand('b',c.TRAIN[:1],HELD))
