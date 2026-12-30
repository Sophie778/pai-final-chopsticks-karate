"""Run the two learned policies on the two-move reference (CPU, every collision between body parts enabled).

kata.py demo [SEED]            one run and a video, results/demo.mp4
kata.py test [N] [START]       N runs (seed START..START+N-1, START 0): falls, and whether the hand stops after each technique (kime)
kata.py form [N]               N runs scored against the 23 conditions taken from the written manuals
kata.py push FORCE FRAME       the torso is pushed for 0.1 s from 4 directions x 5 seeds
"""
import os; os.environ['JAX_PLATFORMS'] = 'cpu'; os.environ.setdefault('MUJOCO_GL', 'egl')
import inspect, json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; os.chdir(ROOT); sys.path[:0] = ['scripts/compare', 'scripts']
from cpu_env import CpuEnv, load_policy, HeianEnv, np
from kime_metric import measure
REF, SCENE = 'reference/move12.npz', 'data/unitree_g1/scene.xml'
SEAM, STOPS = 124, (84, 213)                     # frame where the second policy takes over; frames where each technique ends


class Kata:
    def __init__(self, reference=REF, first='weights/gedan.npz', second='weights/oizuki.npz'):
        for f in (first, second):
            if not Path(f).exists(): sys.exit(f'{f} がありません。学習した重みが必要です（README を見てください）')
        c = json.loads(Path('weights/config.json').read_text()); c.update(reference=reference, scene=SCENE)
        self.e = CpuEnv(full_collision=True, **{k: v for k, v in c.items() if k in inspect.signature(HeianEnv).parameters})
        size = {k: tuple(v) for k, v in c.items() if k.endswith('hidden_layer_sizes')}
        self.first, self.second = (load_policy(f, self.e.training, **size) for f in (first, second))
        self.q = np.load(reference)['qpos']; self.pos = np.asarray(self.e.training.pos)

    def run(self, seed, push=None, until=None):
        """push = (force N, angle deg, first frame): horizontal force on the torso for 5 frames (0.1 s)."""
        e = self.e; o = e.reset(seed); q = [self.q[0].copy()]; phase = []; speed = [[], []]; error = [[], []]; old = e.d.xpos[e.ids[:2]].copy(); torso = e.m.body('torso_link').id
        while not e.done and (until is None or e.phase < until):
            e.d.xfrc_applied[torso, :] = 0
            if push and push[2] <= e.phase < push[2]+5: e.d.xfrc_applied[torso, :2] = push[0]*np.cos(np.radians(push[1])), push[0]*np.sin(np.radians(push[1]))
            o = e.step((self.first if e.phase < SEAM else self.second)(o, seed, e.phase)); hand = e.d.xpos[e.ids[:2]].copy(); phase.append(e.phase)
            for j in (0, 1): speed[j].append(np.linalg.norm(hand[j]-old[j])/.02); error[j].append(1000*np.linalg.norm(hand[j]-self.pos[e.phase, j]))
            old = hand; q.append(e.d.qpos.copy())
        e.d.xfrc_applied[torso, :] = 0
        kime = [measure(phase, speed[0], error[0], STOPS[0], phase[-1] >= SEAM), measure(phase, speed[1], error[1], STOPS[1], not e.fallen)]
        return dict(qpos=np.array(q), fallen=bool(e.fallen), kime=kime)


def video(q, out, width=1280, height=720):
    import imageio.v2 as imageio, mujoco
    from fist_scene import model_with_fists
    m = model_with_fists(SCENE); m.vis.global_.offwidth, m.vis.global_.offheight = width, height; d = mujoco.MjData(m); r = mujoco.Renderer(m, height, width)
    c = mujoco.MjvCamera(); c.lookat[:] = [*(q[0, :2]+q[-1, :2])/2, .6]; c.distance, c.elevation, c.azimuth = 3., -8, 205
    with imageio.get_writer(out, fps=50, quality=8) as w:
        for x in q: d.qpos[:] = x; mujoco.mj_forward(m, d); r.update_scene(d, c); w.append_data(r.render())


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ('demo', 'test', 'form', 'push'): sys.exit(__doc__)
    do, a = sys.argv[1], sys.argv[2:]; Path('results').mkdir(exist_ok=True); k = Kata()
    if do == 'demo':
        s = int(a[0]) if a else 1; r = k.run(s); video(r['qpos'], 'results/demo.mp4'); print('seed', s, '転倒' if r['fallen'] else '転倒なし', 'キメ', [bool(x['kime_v2']) for x in r['kime']], '→ results/demo.mp4')
    elif do in ('test', 'form'):
        n = int(a[0]) if a else 20; b = int(a[1]) if len(a) > 1 else 0; R = []
        for s in range(b, b+n):
            r = k.run(s); R.append(r); np.savez(f'results/run_{s}.npz', qpos=r['qpos']); print('seed', s, '転倒' if r['fallen'] else '転倒なし', 'キメ', [bool(x['kime_v2']) for x in r['kime']], flush=True)
        print(f"{n}回：転倒 {sum(r['fallen'] for r in R)}、下段払いのキメ {sum(bool(r['kime'][0]['kime_v2']) for r in R)}、追い突きのキメ {sum(bool(r['kime'][1]['kime_v2']) for r in R)}")
        if do == 'form': subprocess.run([sys.executable, 'scripts/check_form.py', REF, *(f'results/run_{s}.npz' for s in range(n))], check=True)
    else:
        f, frame = float(a[0]), int(a[1]); ok = {g: sum(not k.run(s, (f, g, frame))['fallen'] for s in range(100, 105)) for g in (0, 90, 180, 270)}; print(f'{f:.0f} N、{frame}コマ目：最後まで立っていた回数 {sum(ok.values())}/20', ok)


if __name__ == '__main__': main()
