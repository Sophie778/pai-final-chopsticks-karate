"""Run the real controller and __main__ job command with tiny CPU stand-ins."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/'work/start/fix'
TAG = sys.argv[1]


def case(bundle, name, fail='', drift=''):
    with tempfile.TemporaryDirectory(dir=OUT/'tmp',prefix='entry-') as tmp:
        folder = Path(tmp)
        for filename,source in bundle['SOURCES'].items():
            (folder/filename).write_text(source)
        (folder/'reader.pt').write_bytes((OUT/'upload/point-reader.pt').read_bytes())
        shutil.copyfile(ROOT/'work/smolvla/dataset-v5/smolvla-v5.json',folder/'fixture.json')
        shutil.copyfile(HERE/'testdata/fake_policy.py',folder/'policy4.py')
        shutil.copyfile(HERE/'testdata/fake_runtime.py',folder/'fake_runtime.py')
        functions = runpy.run_path(str(ROOT/'sim/ab_gpu/build.py'))['functions']
        (folder/'real_point.py').write_text('import torch\n'+functions(HERE/'point.py','noisy_z'))
        (folder/'deps').symlink_to(ROOT/'.venv/lib/python3.13/site-packages',target_is_directory=True)
        bootstrap = (folder/'bootstrap.py').read_text()
        bootstrap += '\nPYTHON='+repr(sys.executable)+'''\n
def install(env,end):
    assert env['OMP_NUM_THREADS'] == '2'
def download(cwd,env,end):
    pass
def stage(src,dst):
    dst.mkdir()
def inputs(root,out):
    return dict(data=str(root),run3='unused-fake',out=str(out))
'''
        (folder/'bootstrap.py').write_text(bootstrap)
        controller = bundle['SOURCES']['control.py']
        controller = controller.replace("'/kaggle/working/point-comparison'",repr(str(folder/'result')))
        controller = controller.replace("'/kaggle/input'",repr(str(folder)))
        (folder/'control.py').write_text(controller)
        env = dict(os.environ,FAKE_FAIL=fail,FAKE_DRIFT=drift,CUDA_VISIBLE_DEVICES='fake-P,fake-C')
        start = time.monotonic()
        logpath = OUT/f'entry-{TAG}-{name}.log'
        with logpath.open('w') as log:
            # Production controller as __main__, then unchanged bootstrap.command:
            # python -I -S -B -u -c ... run_module('job', run_name='__main__').
            subprocess.run([sys.executable,'-B','-u','control.py',str(start)],cwd=folder,
                           env=env,check=True,stdout=log,stderr=subprocess.STDOUT,timeout=210)
        text = logpath.read_text().replace(str(ROOT),'<workspace>').replace(str(Path.home()),'<user>')
        logpath.write_text(text)
        result = folder/'result'
        final = json.loads((result/'final.json').read_text())
        assert final['step'] == (50 if fail else 100)
        assert json.loads((result/'complete.json').read_text())['layouts'] == 50
        summary = json.loads((result/'summary.json').read_text())
        assert set(summary['scores']) == {f'{m}/{k}' for m in json.loads(bundle['SOURCES']['arms.json']).values() for k in ('true','reader','wrong')}
        assert len(list(result.glob('early-*-50.pt'))) == 2
        assert not list(result.glob('checkpoint-*.pt')) and not list(result.glob('*.tmp'))
        for arm in 'PC':
            assert (result/f'{arm}.pt').is_file()
            assert len(summary['codec_behavior'][arm]['layouts']) == 3
            assert summary['codec_behavior'][arm]['warning'] == bool(drift)
        table = (result/'summary.md').read_text()
        environments = [json.loads((folder/f'env-{mode}.json').read_text()) for mode in ('P','C','compare')]
        assert all(set(e.values()) == {'2'} for e in environments)
        evidence = dict(status='PASS',step=final['step'],worker_failure=bool(fail),
                        injected_drift_mm=1 if drift else 0,seconds=time.monotonic()-start,
                        codec_behavior=summary['codec_behavior'],environments=environments,
                        controller_main=True,job_run_module_main=True,real_model_loaded=False,
                        gpu_initialized=False,summary_sha256=hashlib.sha256(table.encode()).hexdigest())
        (OUT/f'entry-{TAG}-{name}.json').write_text(json.dumps(evidence,indent=2)+'\n')
        print(name,'PASS',final['step'],round(evidence['seconds'],2),'seconds',flush=True)
        return evidence


def main():
    bundle = runpy.run_path(str(HERE/'kernel'/TAG/'run.py'))
    results = {name:case(bundle,name,fail,drift) for name,fail,drift in
               [('normal','',''),('failure-P','P',''),('failure-C-drift','C','1')]}
    (OUT/f'entry-checks-{TAG}.json').write_text(json.dumps(dict(status='PASS',cases=list(results)),indent=2)+'\n')


if __name__ == '__main__':
    main()
