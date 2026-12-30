"""Join 50 fps scenes without re-encoding. usage: join50.py [SCENE ...]"""
import sys, av
from pathlib import Path
from fractions import Fraction
D = Path('work/movie/s50')
ORDER = sys.argv[1:] or 'opening words same system flex result failures limits'.split()
out, base = None, Fraction(0)
with av.open(str(D/'short50.mp4'), 'w') as o:
    for n in ORDER:
        with av.open(str(D/f'{n}.mp4')) as f:
            v = f.streams.video[0]
            if out is None: out = o.add_stream_from_template(v)
            for p in f.demux(v):
                if p.dts is None: continue
                off = int(base/v.time_base); p.pts += off; p.dts += off; p.stream = out; o.mux(p)
            base += Fraction(v.frames, 50)
with av.open(str(D/'short50.mp4')) as f:
    t = [x.time for x in f.decode(video=0)]
g = max(b-a for a, b in zip(t, t[1:])); print(len(t), 'frames', float(base), 's, largest gap', round(g, 4)); assert g < .025 and len(t) == base*50
