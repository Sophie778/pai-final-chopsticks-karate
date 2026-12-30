"""Second round (12-29). Training sentences only use red/green/white, with many more forms. FINAL is new and written before training."""
import texts
C3 = ('red', 'green', 'white')
# positive, negative, count, near, far, left, right, front, back
FORMS = [
 ('pass me the {} bean', 'pass me a bean, just not a {} one', 'pass me the bean that is alone in its color', 'pass me the {} bean by the plate', 'pass me the {} bean far away from the plate', 'pass me the {} bean at the left', 'pass me the {} bean at the right', 'pass me the {} bean at the front', 'pass me the {} bean at the back'),
 ('put a {} bean on the plate', 'put a bean on the plate but avoid {}', 'put the bean with a one of a kind color on the plate', 'put the {} bean that is nearest to the plate on it', 'put the {} bean that is farthest from the plate on it', 'put the left-hand {} bean on the plate', 'put the right-hand {} bean on the plate', 'put the {} bean in front on the plate', 'put the {} bean in the rear on the plate'),
 ('i want a {} bean', 'i do not want a {} bean, take another one', 'i want the bean without a same-colored partner', 'i want the {} bean which is closest to the plate', 'i want the {} bean which is farthest from the plate', 'i want the {} bean which is most to the left', 'i want the {} bean which is most to the right', 'i want the {} bean which is most to the front', 'i want the {} bean which is most to the back'),
 ('go for the {} bean', 'go for anything except {}', 'go for the bean whose color is seen on no other bean', 'go for the {} bean with the smallest gap to the plate', 'go for the {} bean with the largest gap to the plate', 'go for the far left {} bean', 'go for the far right {} bean', 'go for the foremost {} bean', 'go for the hindmost {} bean'),
 ('{} bean, please', 'no {} beans, please', 'the uniquely colored bean, please', 'the {} bean closest to the plate, please', 'the {} bean farthest from the plate, please', 'the leftmost {} bean, please', 'the rightmost {} bean, please', 'the frontmost {} bean, please', 'the rearmost {} bean, please'),
 ('the bean to pick is {}', 'the bean to pick must not be {}', 'the bean to pick is the only one with its color', 'the bean to pick is {} and closest to the plate', 'the bean to pick is {} and farthest from the plate', 'the bean to pick is {} and leftmost', 'the bean to pick is {} and rightmost', 'the bean to pick is {} and frontmost', 'the bean to pick is {} and rearmost'),
 ('collect one {} bean', 'collect one bean, leaving the {} ones alone', 'collect the bean that has a color of its own', 'collect the {} bean lying near the dish', 'collect the {} bean lying far from the dish', 'collect the {} bean lying to the left of the others', 'collect the {} bean lying to the right of the others', 'collect the {} bean lying in front of the others', 'collect the {} bean lying behind the others'),
 ('use the chopsticks on a {} bean', 'use the chopsticks on a bean that is any color but {}', 'use the chopsticks on the bean with an unshared color', 'use the chopsticks on the {} bean the shortest way from the dish', 'use the chopsticks on the {} bean the longest way from the dish', 'use the chopsticks on the {} bean on the left side', 'use the chopsticks on the {} bean on the right side', 'use the chopsticks on the {} bean on the front side', 'use the chopsticks on the {} bean on the back side'),
 ('we need the {} bean', 'we need a bean of another color than {}', 'we need the odd one out in color', 'we need the {} bean beside the plate', 'we need the {} bean farthest off from the plate', 'we need the {} bean at the left end', 'we need the {} bean at the right end', 'we need the {} bean at the front end', 'we need the {} bean at the back end'),
 ('grip a {} bean', 'grip a bean while skipping {} ones', 'grip the bean that no other bean matches in color', 'grip the {} bean at the smallest distance from the plate', 'grip the {} bean at the greatest distance from the plate', 'grip the {} bean closest to the left edge', 'grip the {} bean closest to the right edge', 'grip the {} bean closest to the front edge', 'grip the {} bean closest to the back edge'),
 ('any {} bean is fine', 'any bean is fine except the {} ones', 'the single bean of its color is fine', 'the nearest {} bean to the plate is fine', 'the farthest {} bean from the plate is fine', 'the {} bean on the very left is fine', 'the {} bean on the very right is fine', 'the {} bean on the very front is fine', 'the {} bean on the very back is fine'),
 ('move one of the {} beans to the plate', 'move one of the beans that are not {} to the plate', 'move the bean with a color nobody else has to the plate', 'move the {} bean that has the least way to go to the plate', 'move the {} bean that has the most way to go to the plate', 'move the {} bean furthest left to the plate', 'move the {} bean furthest right to the plate', 'move the {} bean furthest forward to the plate', 'move the {} bean furthest back to the plate'),
]
FINAL = [
 (C3, 'my choice is the {} bean', 'my choice is everything but {}, pick one', 'my choice is the bean that stands alone by color',
  'my choice is the {} bean with the shortest trip to the plate', 'my choice is the {} bean with the longest trip to the plate', 'my choice is the {} bean sitting leftmost', 'my choice is the {} bean sitting rightmost', 'my choice is the {} bean sitting closest to the front', 'my choice is the {} bean sitting closest to the back'),
 (('ladybug-colored', 'pickle-colored', 'igloo-colored'), 'serve the {} bean', 'serve a bean, but keep away from {}', 'serve the bean of which there is one color copy only',
  'serve the {} bean that is closest by the plate', 'serve the {} bean that is farthest out from the plate', 'serve the {} bean from the left end', 'serve the {} bean from the right end', 'serve the {} bean from the front end', 'serve the {} bean from the back end'),
 (('valentine-colored', 'seaweed-colored', 'toothpaste-colored'), 'let us have the {} bean', 'let us have one that is anything but {}', 'let us have the bean with no color mate',
  'let us have the {} bean nearest to the dish', 'let us have the {} bean farthest from the dish', 'let us have the {} bean furthest on the left', 'let us have the {} bean furthest on the right', 'let us have the {} bean furthest in front', 'let us have the {} bean furthest in the rear')]


def expand(group, rows):
    from commands import Command, REL
    out = []
    for names, pos, neg, num, *forms in rows:
        out.append(Command(group, 'count', -1, '', num))
        for c, n in enumerate(names):
            out += [Command(group, 'color', c, '', pos.format(n)), Command(group, 'negative', c, '', neg.format(n))]
            out += [Command(group, 'relation', c, r, f.format(n)) for r, f in zip(REL, forms, strict=True)]
    return out


def inventories():
    old = texts.inventories(); import commands as cmd, re
    plain = lambda q: q.color < 0 or set(re.findall('[a-z]+', q.text)) & set(C3)
    train = [q for q in old['train'] if plain(q) and not (q.color < 0 and q.kind == 'relation')]
    train += expand('train', [(C3, *r[1:]) for r in cmd.TRAIN]) + expand('train', [(C3, *r) for r in FORMS])
    dev = expand('dev', [(C3, *r[1:]) for r in cmd.DEV+cmd.TEST+texts.NEW])
    final = expand('final', FINAL[:1])+expand('finalcolor', FINAL[1:])
    held = {q.text for q in dev+final}; train = list({q.text: q for q in train if q.text not in held}.values()); dev = list({q.text: q for q in dev}.values())
    assert not {q.text for q in final} & {q.text for q in train+dev}
    return dict(train=train, dev=dev, final=final)


if __name__ == '__main__':
    inv = inventories(); print({k: len(v) for k, v in inv.items()}); from collections import Counter; print(Counter(q.kind for q in inv['train']))
