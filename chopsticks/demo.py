"""No trained weights needed: the hand-designed teacher (the source of the demonstrations) picks the instructed bean.
usage: bash run.sh demo [red|green|white] [layout number]   ->  results/demo.mp4
This is NOT the SmolVLA result of the report."""
import sys
from pathlib import Path
from common import prepare_cv, env_for
prepare_cv()
import av, mujoco as mj
from core import COLORS, instruction

color, seed = (sys.argv[1:2] or ['red'])[0], 62160000+int((sys.argv[2:3] or ['0'])[0])
assert color in COLORS, COLORS
e = env_for(seed)
e.reset(seed=seed, options={'instruction': instruction(color)})
view = mj.Renderer(e.model, height=480, width=640)
cam = mj.MjvCamera(); cam.type = mj.mjtCamera.mjCAMERA_FREE
cam.lookat[:] = [.01, 0., .555]; cam.distance, cam.azimuth, cam.elevation = .40, 125, -24
Path('results').mkdir(exist_ok=True)
with av.open('results/demo.mp4', 'w') as f:
    s = f.add_stream('libx264', rate=25); s.width, s.height, s.pix_fmt, s.thread_count = 640, 480, 'yuv420p', 1
    s.options = {'threads': '1', 'x264-params': 'lookahead-threads=1:sync-lookahead=0'}
    done = False
    while not done:
        _, _, term, trunc, info = e.step(e.teacher(None)); done = term or trunc
        if e.steps % 2 == 0:
            view.update_scene(e.data, camera=cam)
            for p in s.encode(av.VideoFrame.from_ndarray(view.render(), format='rgb24')): f.mux(p)
    for p in s.encode(): f.mux(p)
print('instruction:', instruction(color), '| seed', seed, '| on the plate:', bool(info['success']), '| results/demo.mp4')
