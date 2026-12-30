"""Collect states before each consecutive group of five 20 ms commands."""

import os
import time
import numpy as np
from chopsticks_env import ChopsticksEnv, COLORS as COLORS


def instruction(color):
    return f"pick up the {color} bean and put it on the plate"


def create(seed, color):
    env = ChopsticksEnv(count=int(np.random.default_rng(seed).integers(3, 7)))
    env.pixels = False
    env.reset(seed=seed, options={"instruction": instruction(color)})
    return env


def aggregate(commands):
    return np.concatenate([commands[:, :6].sum(axis=0), commands[-1, 6:]])


def run(seed, color, record=False):
    start = time.process_time()
    env = create(seed, color)
    initial = env.teacher_state()
    frames = []
    trace = []
    commands = []
    for k in range(env.max_steps):
        if record and k % 5 == 0:
            frames.append(env.data.qpos.copy())
        action = env.teacher(None)
        commands.append(action)
        _, _, term, trunc, info = env.step(action)
        if env.steps % 50 == 0:
            trace.append(env.data.xpos[env.ids[env.target]].tolist())
        if term or trunc:
            break
    ok = info["success"]
    warnings = [int(w.number) for w in env.data.warning]
    if any(warnings) or not np.isfinite(env.data.qpos).all():
        raise ArithmeticError((seed, warnings))
    row = dict(
        seed=seed,
        color=color,
        success=ok,
        reason=info["failure_reason"],
        initial=initial.tolist(),
        final=env.teacher_state().tolist(),
        trace=trace,
        steps=env.steps,
        ik=env.initial_ik_score,
        cpu_s=time.process_time() - start,
        affinity=sorted(os.sched_getaffinity(0)),
        nice=os.nice(0),
        warnings=warnings,
    )
    return row, env, frames, np.stack(commands)
