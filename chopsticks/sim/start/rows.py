"""Fixed schedule, without reading images, labels, validation, or performance."""
import numpy as np

SEED = 20261224

REGULAR = tuple(range(21, 131)) + (30,)*20


STEPS, BATCH = 5000, 48


class Rows:
    def __init__(self, train):
        self.train = tuple(train)
        assert len(train) == 2850 and len(set(train)) == 2850
        self.groups = tuple(train[::3])
        assert all(tuple(train[3*j:3*j+3]) == (i,i+1,i+2)
                   for j,i in enumerate(self.groups))
        self.orders = {}

    def cycle(self, role, number, size):
        epoch, j = divmod(number, size)
        key = role, epoch
        if key not in self.orders:
            self.orders[key] = np.random.default_rng([SEED,role,epoch]).permutation(size)
        return int(self.orders[key][j])

    def __call__(self, step):
        """16 whole layouts at the first frame: the same scene with all three colour words."""
        assert 0 <= step < STEPS
        scenes = [self.cycle(0, 16*step+j, 950) for j in range(16)]
        out = [(self.groups[scene]+c, 0, 0) for scene in scenes for c in range(3)]
        assert len(out) == BATCH
        return out


def split(meta):
    train, val = meta['train'], meta['validation']
    episodes = meta['episodes']
    a = {episodes[i]['seed'] for i in train}
    b = {episodes[i]['seed'] for i in val}
    assert (len(a),len(b)) == (950,50) and a.isdisjoint(b)
    assert set(train).isdisjoint(val) and sorted(train+val) == list(range(3000))
    assert set(meta['validation_geometry']) == set(map(str,b))
    return a,b


def materialize(ds,schedule):
    from action4 import targets
    canonical={}
    result=[]
    for ep,t,role in schedule:
        if role==0:
            base=ep-ep%3
            if base not in canonical:
                canonical[base]=ds.read(base,0)[0]
            obs=canonical[base]
            assert np.array_equal(obs['observation.state'],ds.state[ep,0])
            result.append((dict(obs,task=ds.episodes[ep]['task']),targets(ds.action[ep,:20])))
        else:
            result.append(ds.read(ep,t))
    return result
