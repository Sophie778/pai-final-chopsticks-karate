import ctypes
import os
from pathlib import Path
import resource
import sys
import time

OUT = Path('work/run5')
BASE = 62100000
N = 100
KINDS = ('color', 'relation', 'negative')


def guard(limit=850000):
    threads = len(os.listdir('/proc/self/task'))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert threads <= 2 and rss < limit, (threads, rss)
    return threads, rss


def space():
    size = sum(p.stat().st_blocks * 512 for root in (OUT, Path('sim/run5'))
               for p in root.rglob('*') if p.is_file() and p.exists())
    if size > 910_000_000:
        raise RuntimeError(('disk', size))
    return size


def prepare_cv():
    # Retire OpenCV's unused BLAS pool before NumPy loads its own.
    lib = next(Path(sys.prefix).glob('lib/python*/site-packages/opencv_python_headless.libs/libopenblas*.so'))
    blas = ctypes.CDLL(str(lib))
    blas.blas_thread_shutdown_()
    import cv2
    cv2.setNumThreads(1)
    guard()


def env_for(seed):
    import numpy as np
    from serial_env import serial_compiler
    from view5 import ChopsticksEnv
    assert seed >= BASE
    with serial_compiler():
        env = ChopsticksEnv(count=int(np.random.default_rng(seed).integers(3, 7)))
    env.pixels = False
    env.observe = lambda: {}  # no privileged observations in step/reset
    env.reachable = lambda: True  # v2 has its own fixed yaw
    return env


def frame(env, name):
    import mujoco as mj
    if env._renderer is None:
        env._renderer = mj.Renderer(env.model, height=224, width=224)
    env._renderer.update_scene(env.data, camera=name)
    return env._renderer.render()


def read_plan():
    import json
    rows = json.loads((OUT/'plan.json').read_text())
    for p in sorted(OUT.glob('reserve-*/plan.json')):
        rows.extend(json.loads(p.read_text()))
    assert all(r['seed']==BASE+i for i,r in enumerate(rows))
    return rows


def selection_batch():
    if len(sys.argv)==1:
        return OUT, BASE, N+12
    assert len(sys.argv)==2
    begin = int(sys.argv[1])
    assert begin>=N+12
    return OUT/f'reserve-{begin:06}', BASE+begin, 20
