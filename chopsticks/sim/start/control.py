"""Future Kaggle-only setup; this module is never executed by local preparation."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import plan
from threads import child_env
from bootstrap import inputs, install, download, stage, offline_env, command


def main(start):
    cwd=Path.cwd()
    env=child_env(offline_env(cwd))
    out=Path('/kaggle/working/point-comparison')
    out.mkdir()
    paths=inputs(Path('/kaggle/input'),out)
    # Packaged local labels and reader are identity-checked before any setup.
    for name,digest in json.loads(Path('assets.json').read_text()).items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
    install(env,start+plan.TRAIN_END)
    download(cwd,env,start+plan.TRAIN_END)
    stage(Path(paths['data']),cwd/'data')
    paths.update(base=str(cwd),data=str(cwd/'data'))
    Path('paths.json').write_text(json.dumps(paths))
    setup_seconds=time.monotonic()-start
    print('setup seconds',setup_seconds,flush=True)
    if time.monotonic()>=start+plan.TRAIN_END:
        raise TimeoutError('setup exhausted training budget')
    devices=env.get('CUDA_VISIBLE_DEVICES','0,1').split(',')
    assert len(devices)==len(set(devices))==2 and all(devices)
    workers={a:subprocess.Popen(command(a,start),env=dict(env,CUDA_VISIBLE_DEVICES=d))
             for a,d in zip('PC',devices,strict=True)}
    codes=plan.supervise(workers,out,start)
    workers_seconds=time.monotonic()-start-setup_seconds
    final=json.loads((out/'final.json').read_text())
    plan.write(out/'selection.json',dict(returncodes=codes,**final,elapsed=time.monotonic()-start))
    if final['step'] <= 0:
        raise RuntimeError('no common disk checkpoint; comparison unavailable')
    for a in 'PC':
        plan.checkpoint(out,a,final['step']).replace(out/f'{a}.pt')
    for path in out.glob('checkpoint-*.pt'):
        path.unlink()
    for path in out.glob('*.tmp'):
        path.unlink()
    plan.write(out/'recovery.json',dict(partial=final['step']<plan.STEPS,
               worker_failure=any(c!=0 for c in codes.values()),returncodes=codes))
    # Preserve the reader with the final deltas. The large setup tree is scratch.
    import shutil
    shutil.copyfile('reader.pt',out/'reader.pt')
    shutil.copyfile('train-labels.json',out/'train-labels.json')
    shutil.copyfile('eval-labels.json',out/'eval-labels.json')
    measure_start=time.monotonic()
    subprocess.run(command('compare',final['step']),env=dict(env,CUDA_VISIBLE_DEVICES=devices[0]),
                   check=True,timeout=max(0,start+plan.EVAL_END-time.monotonic()))
    assert sum(f.stat().st_size for f in out.rglob('*') if f.is_file())<plan.MAX_OUTPUT
    plan.write(out/'timing.json',dict(total=time.monotonic()-start,selection=final,
               setup_controller_seconds=setup_seconds,workers_load_train_save_seconds=workers_seconds,
               measurement_seconds=time.monotonic()-measure_start,
               budgets=dict(train_end=plan.TRAIN_END,save_end=plan.SAVE_END,
                            eval_end=plan.EVAL_END,hard_end=plan.LIMIT)))


if __name__=='__main__':
    main(float(sys.argv[1]))
