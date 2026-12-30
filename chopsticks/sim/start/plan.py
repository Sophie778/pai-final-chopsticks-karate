"""Absolute deadlines. Only update numbers, never scores, choose a snapshot."""
import json
import time
from contextlib import contextmanager
from rows import STEPS, BATCH

LIMIT, CLEANUP = 7200, 120
TRAIN_END, SAVE_END, EVAL_END = 5880, 6000, 7080
EVERY = 500
EARLY = (1500, 3000)
MAX_OUTPUT = 900_000_000  # 2 final + 4 early files of about 100 MB


@contextmanager
def checkpoint_lock(out):
    import fcntl
    with (out/'.checkpoint-lock').open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream,fcntl.LOCK_UN)


def write(path, value):
    import os
    temp = path.with_suffix('.tmp')
    with temp.open('w') as f:
        json.dump(value,f,allow_nan=False,indent=2)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def checkpoint(out, arm, step):
    return out/f'checkpoint-{arm}-{step}.pt'


def common(out):
    sets = [{int(p.stem.split('-')[-1]) for p in out.glob(f'ready-{a}-*.json')
             if checkpoint(out,a,int(p.stem.split('-')[-1])).is_file()}
            for a in 'PC']
    return max(sets[0]&sets[1],default=0)


def prune(out, arm, keep):
    # Selection and rotation share a lock: final.json cannot name a file that
    # was deleted between finding the common step and publishing the decision.
    with checkpoint_lock(out):
        final = out/'final.json'
        if final.exists():
            keep = min(keep,json.loads(final.read_text())['step'])
        for path in out.glob(f'checkpoint-{arm}-*.pt'):
            step = int(path.stem.split('-')[-1])
            if step < keep:
                (out/f'ready-{arm}-{step}.json').unlink(missing_ok=True)
                path.unlink(missing_ok=True)


def loop(out, arm, start, update, snapshot, persist, clock=time.monotonic, sleep=time.sleep):
    """Publish readiness only after an atomic, reloaded checkpoint is on disk."""
    peer = 'C' if arm == 'P' else 'P'
    step = 0
    def active():
        return clock() < start+TRAIN_END and not (out/'stop').exists()
    while step < STEPS and active():
        update(step)
        step += 1
        if step%EVERY == 0 or step == STEPS:
            persist(step,snapshot())
            assert checkpoint(out,arm,step).is_file()
            write(out/f'ready-{arm}-{step}.json',dict(step=step))
            while active() and not (out/f'ready-{peer}-{step}.json').exists():
                sleep(.1)
            prune(out,arm,common(out))
    write(out/f'stopped-{arm}.json',dict(updates=step))
    while not (out/'final.json').exists() and clock() < start+SAVE_END:
        sleep(.1)
    if not (out/'final.json').exists():
        raise TimeoutError('supervisor did not finalize')
    chosen = json.loads((out/'final.json').read_text())['step']
    path = checkpoint(out,arm,chosen)
    if chosen == 0 or not path.is_file():
        raise RuntimeError('no shared persisted barrier; comparison unavailable')
    return chosen,path


def supervise(children, out, start, clock=time.monotonic, sleep=time.sleep):
    finalized = False
    while True:
        codes = {a:p.poll() for a,p in children.items()}
        if any(c is not None and c != 0 for c in codes.values()) or clock() >= start+TRAIN_END:
            (out/'stop').touch(exist_ok=True)
        stopped = all((out/f'stopped-{a}.json').exists() for a in children)
        if not finalized and (stopped or clock() >= start+TRAIN_END+10 or
                              any(c is not None and c != 0 for c in codes.values())):
            with checkpoint_lock(out):
                write(out/'final.json',dict(step=common(out),planned=STEPS,
                                           rule='largest shared persisted barrier, no scores'))
            finalized = True
        if all(c is not None for c in codes.values()):
            return codes
        if clock() >= start+SAVE_END:
            for child in children.values():
                if child.poll() is None:
                    child.kill()
            return {a:p.wait(timeout=5) for a,p in children.items()}
        sleep(.1)
