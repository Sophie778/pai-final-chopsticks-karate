"""English inventories, set-valued semantics, and training-grammar baseline."""
from typing import NamedTuple
import re
import numpy as np
from vision5 import COLORS,rule

REL=('near','far','left','right','front','back')
HELD={(0,'right'),(1,'far'),(2,'back')}
KINDS=('color','relation','negative','count')
class Command(NamedTuple):
    group:str
    kind:str
    color:int
    relation:str
    text:str

# Each row gives three colour names, a positive, a negative, a count,
# and six spatial forms in REL order.
TRAIN=[
(COLORS,'pick up the {} bean and put it on the plate','pick up a bean that is not {}',
 'pick up a bean whose color occurs only once',
 'pick up the {} bean closest to the plate','pick up the {} bean farthest from the plate',
 'pick up the leftmost {} bean','pick up the rightmost {} bean',
 'pick up the frontmost {} bean','pick up the rearmost {} bean'),
(COLORS,'select a {} bean','select any bean except a {} one',
 'select a bean of a unique color',
 'select the {} bean nearest to the plate','select the {} bean furthest from the plate',
 'select the {} bean farthest to the left','select the {} bean farthest to the right',
 'select the {} bean nearest the front','select the {} bean nearest the back'),
(COLORS,'take a {} one','take any non-{} bean',
 'take the only bean of its color',
 'take the closest {} one to the dish','take the most distant {} one from the dish',
 'take the {} bean on the far left','take the {} bean on the far right',
 'take the {} one furthest forward','take the {} one furthest back'),
(('scarlet','emerald','ivory'),'choose a {} bean','choose a bean other than a {} bean',
 'choose a bean with no other bean of the same color',
 'choose the {} bean with the shortest distance to the plate','choose the {} bean with the longest distance to the plate',
 'choose the leftmost {} one','choose the rightmost {} one',
 'choose the {} bean at the very front','choose the {} bean at the very back'),
(('rose-colored','lime-colored','milk-colored'),'get a {} bean','get a bean that is not {}',
 'get a bean of a color that appears just once',
 'get the {} bean nearest the plate','get the {} bean farthest from the dish',
 'get the {} bean furthest left','get the {} bean furthest right',
 'get the frontmost {} bean','get the backmost {} bean')]
EXTRA=[
(('cherry-colored','leaf-colored','chalk-colored'),'find a {} bean','find a bean that is not {}',
 'find a bean whose color is not repeated',
 'find the {} bean closest to the plate','find the {} bean furthest from the plate',
 'find the leftmost {} bean','find the rightmost {} bean',
 'find the {} bean furthest forward','find the {} bean furthest back'),
(('crimson','green','white'),'move a {} bean','move any bean except a {} bean',
 'move a bean whose color is unique',
 'move the {} one closest to the plate','move the {} one farthest from the plate',
 'move the {} bean furthest to the left','move the {} bean furthest to the right',
 'move the {} bean at the very front','move the {} bean at the very back'),
(('red','green','white'),'pick a {} bean','pick one that is not {}',
 'pick a bean whose color appears only once',
 'among the {} beans, pick the closest one to the plate','among the {} beans, pick the farthest one from the plate',
 'among the {} beans, pick the one furthest left','among the {} beans, pick the one furthest right',
 'among the {} beans, pick the one nearest the front','among the {} beans, pick the one nearest the back'),
(('blood-red','forest-green','pure white'),'please choose a {} bean','please choose any bean other than a {} one',
 'please choose a bean of a color found only once',
 'please choose the {} bean nearest the dish','please choose the {} bean furthest from the dish',
 'please choose the {} bean on the far left','please choose the {} bean on the far right',
 'please choose the frontmost {} bean','please choose the rearmost {} bean'),
(('strawberry-colored','mint-colored','cloud-colored'),'locate a {} bean','locate any bean except a {} one',
 'locate the only bean of its color',
 'locate the {} bean nearest the plate','locate the {} bean farthest from the plate',
 'locate the {} bean furthest to the left','locate the {} bean furthest to the right',
 'locate the {} bean closest to the front','locate the {} bean closest to the back')]
TRAIN+=EXTRA
DEV=[
(COLORS,'please lift a {} bean','please lift one that is not {}',
 'please lift a bean with a color seen only once',
 'please lift the {} bean closest to the dish','please lift the {} bean furthest away from the dish',
 'please lift the {} bean on the extreme left','please lift the {} bean on the extreme right',
 'please lift the {} bean closest to the front','please lift the {} bean closest to the back'),
(('ruby','jade','pearl'),'bring me a {} bean','bring me any bean except a {} one',
 'bring me a bean with a unique color',
 'bring me the {} bean closest to the plate','bring me the {} bean farthest from the plate',
 'bring me the leftmost {} bean','bring me the rightmost {} bean',
 'bring me the frontmost {} bean','bring me the rearmost {} bean')]
TEST=[
(COLORS,'grab one of the {} beans','grab a bean which is not {}',
 'grab a bean of a color represented by a single bean',
 'of the {} beans, grab the one nearest the dish','of the {} beans, grab the one farthest from the dish',
 'grab the {} bean that is farthest left','grab the {} bean that is farthest right',
 'grab the {} bean that is furthest to the front','grab the {} bean that is furthest to the rear'),
(('tomato-colored','grass-colored','snow-colored'),'lift a {} bean','lift any bean other than a {} one',
 'lift a bean that is the only one of its color',
 'lift the {} bean closest to the dish','lift the {} bean most distant from the plate',
 'lift the {} bean on the extreme left','lift the {} bean on the extreme right',
 'lift the {} bean at the front of the group',
 'lift the {} bean at the back of the group')]

def expand(group,rows):
    for colors,pos,neg,num,*relations in rows:
        if group!='b':
            yield Command(group,'count',-1,'',num)
        for c,name in enumerate(colors):
            if group!='b':
                yield Command(group,'color',c,'',pos.format(name))
                yield Command(group,'negative',c,'',neg.format(name))
            for rel,template in zip(REL,relations,strict=True):
                if ((c,rel) in HELD)==(group=='b'):
                    yield Command(group,'relation',c,rel,template.format(name))

train=list(expand('train',TRAIN))
dev=list(expand('dev',DEV))
test=list(expand('a',TEST))+list(expand('b',TRAIN[:1]))
assert len({q.text for q in train+dev+test})==len(train+dev+test)

def satisfy(kind,c,rel,colors,xy,dish):
    colors=np.asarray(colors)
    if kind=='negative':
        return colors!=c
    if kind=='count':
        return np.bincount(colors)[colors]==1
    mask=colors==c
    if kind=='relation' and mask.any():
        x,y=xy.T
        distance=np.linalg.norm(xy-dish,axis=1)
        value=dict(near=distance,far=-distance,left=x,right=-x,front=y,back=-y)[rel]
        mask &= value==value[mask].min()
    return mask

def answer(q,label):
    return satisfy(q.kind,q.color,q.relation,label['colors'],np.asarray(label['xy']),[.038,0])

def grammar():
    for names,pos,neg,num,*forms in TRAIN:
        for kind,rel,template in [('color','',pos),('negative','',neg),('count','',num)]+[
                ('relation',r,t) for r,t in zip(REL,forms,strict=True)]:
            pattern=re.escape(template).replace(re.escape('{}'),'('+'|'.join(map(re.escape,names))+')')
            yield re.compile(pattern),kind,rel,names

PATTERNS=list(grammar())
def parse(text):
    for regex,kind,rel,names in PATTERNS:
        m=regex.fullmatch(text)
        if m:
            return kind,names.index(m[1]) if m.groups() else -1,rel
    m=re.search(r'\b(red|green|white)\b',text)
    return ('color',COLORS.index(m[1]),'') if m else ('color',-1,'')

def baseline(text,dets,origin,dish):
    xy=np.array([d[1] for d in dets])
    matches=satisfy(*parse(text),[d[0] for d in dets],xy,dish)
    ids=np.flatnonzero(matches) if matches.any() else np.arange(len(xy))
    return int(ids[np.linalg.norm(xy[ids]-origin,axis=1).argmin()])
