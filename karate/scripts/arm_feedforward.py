"""Correct the arm commands without learning: run, measure how far the arm joints lag behind the reference, add that ahead of time, repeat.

arm_feedforward.py oizuki|gedan OUT.npz [--iterations 6] [--seeds 0]
The correction that gave the smallest hand speed after the stop is written into the reference (target_offset).
"""
import argparse
from kata import Kata, REF, np
from scipy.ndimage import gaussian_filter1d
ARMS = list(range(15, 29))
p = argparse.ArgumentParser(); p.add_argument('move', choices=('oizuki', 'gedan')); p.add_argument('out'); p.add_argument('--reference', default=REF)
p.add_argument('--iterations', type=int, default=6); p.add_argument('--gain', type=float, default=.6); p.add_argument('--lag', type=int, default=3); p.add_argument('--seeds', type=int, nargs='+', default=[0]); a = p.parse_args()
k = Kata(a.reference); n = len(k.q); i = np.arange(n); j = int(a.move == 'oizuki')
window = np.clip(np.minimum((i-195)/4, (250-i)/12) if j else np.minimum((i-66)/4, (140-i)/24), 0, 1)[:, None]
offset = np.asarray(k.e.target_offset).copy(); best = (9., offset.copy())
for it in range(a.iterations):
    k.e.target_offset = offset; hold, errors = [], []
    for s in a.seeds:
        r = k.run(s, until=None if j else 140); q = r['qpos']; hold.append(r['kime'][j]['shake_max_speed'] or 9.); e = np.zeros((n, 29)); e[:len(q)] = k.q[:len(q), 7:]-q[:, 7:]; errors.append(e)
        print(it, 'seed', s, '転倒' if r['fallen'] else '転倒なし', 'キメ', bool(r['kime'][j]['kime_v2']), '止まった後の手の速さ', round(float(hold[-1]), 3), 'm/s', flush=True)
    if np.mean(hold) < best[0]: best = (np.mean(hold), offset.copy())
    step = gaussian_filter1d(np.mean(errors, 0)[np.minimum(i+a.lag, n-1)], 1., axis=0)*window; offset = offset.copy(); offset[:, ARMS] += a.gain*step[:, ARMS]
f = dict(np.load(a.reference)); f['target_offset'] = best[1].astype(f['target_offset'].dtype); np.savez_compressed(a.out, **f); print('一番小さい速さ', round(float(best[0]), 3), 'm/s →', a.out)
