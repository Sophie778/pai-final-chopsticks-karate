"""Kaggle entry point. Host watchdog owns the whole process group."""
import time
START=time.monotonic()
import base64
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile


def external_reader(root, scratch, spec):
    import hashlib
    import shutil
    matches = list(root.rglob(spec['filename']))
    if len(matches) != 1:
        raise ValueError(f"expected exactly one {spec['filename']}, found {len(matches)}")
    source = matches[0]
    if hashlib.sha256(source.read_bytes()).hexdigest() != spec['sha256']:
        raise ValueError('reader input checksum mismatch')
    shutil.copyfile(source,Path(scratch)/'reader.pt')


def kill_group(pid):
    try:
        os.killpg(pid,signal.SIGKILL)
    except ProcessLookupError:
        pass


def watchdog(argv,cwd,start,limit,cleanup):
    child=None
    def emergency(*_):
        if child is not None:
            kill_group(child.pid)
        os._exit(124)
    signal.signal(signal.SIGALRM,emergency)
    signal.signal(signal.SIGTERM,emergency)
    signal.setitimer(signal.ITIMER_REAL,max(.001,start+limit-10-time.monotonic()))
    try:
        child=subprocess.Popen(argv,cwd=cwd,start_new_session=True)
        try:
            status=child.wait(timeout=max(0,start+limit-cleanup-time.monotonic()))
        finally:
            kill_group(child.pid)
        if status:
            raise subprocess.CalledProcessError(status,argv)
    finally:
        # The outer alarm remains armed during scratch cleanup/interpreter exit.
        if child is not None:
            kill_group(child.pid)


def main():
    if not Path('/kaggle/input').is_dir() or not Path('/kaggle/working').is_dir() or not __debug__:
        raise RuntimeError('Kaggle-only entry, assertions required; GPU approval is external')
    def before_watchdog(*_):
        os._exit(124)
    signal.signal(signal.SIGALRM,before_watchdog)
    signal.setitimer(signal.ITIMER_REAL,max(.001,START+7190-time.monotonic()))
    # Scratch survives an emergency kill without entering retained kernel outputs.
    scratch_root=Path('/kaggle/temp')
    scratch_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch_root,prefix='.point-') as scratch:
        for name,text in SOURCES.items():
            (Path(scratch)/name).write_text(text)
        for name,text in BLOBS.items():
            (Path(scratch)/name).write_bytes(base64.b85decode(text))
        import json
        external_reader(Path('/kaggle/input'),scratch,json.loads(SOURCES['reader-input.json']))
        watchdog([sys.executable,'-B','control.py',str(START)],scratch,START,7200,120)
    print('completed in',time.monotonic()-START,'seconds',flush=True)
