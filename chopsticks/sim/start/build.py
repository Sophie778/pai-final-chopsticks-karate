"""Build from local approved sources and assets. No network or subprocesses."""
import base64
import hashlib
import json
from pathlib import Path
import runpy

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
ASSETS=ROOT/'work/point_gpu'
OUT=ROOT/'work/start/fix'
OLD=runpy.run_path(str(ROOT/'sim/ab_gpu/build.py'))
functions=OLD['functions']


import sys
TAG=sys.argv[1]
ARMS=dict(start=dict(P='start+blur',C='start'))[TAG]


def build():
    (HERE/'kernel'/TAG).mkdir(parents=True,exist_ok=True)
    sources=OLD['core']()
    # Old comparison imports sample/auxiliary, but only initial/distances are used here.
    sources['evaluate.py']=(ROOT/'sim/ab_gpu/evaluate.py').read_text()
    sources['metrics.py']='import numpy as np\nimport worker5 as w\nfrom comparison import distances\n'+functions(ROOT/'sim/point/engine.py','row')
    sources['readout.py']='import torch\nfrom torch import nn\n'+functions(ROOT/'sim/probe/readout.py','queries inputs Attention').replace('@',' @ ')
    old=ROOT/'sim/ab_gpu/control.py'
    bootstrap='import hashlib,json,os,subprocess,sys,time,shutil\nfrom pathlib import Path\n'
    bootstrap+='PYTHON="/usr/bin/python3.12"\nBASE_REV="5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"\nPROC_REV="4cde9d208e19519c36917aa170fffc7e381aa0ad"\nMANIFEST="fe568b5d64507fab74fee491a22c79cc6d877a5b14f7c111c248335b6c7fe02f"\n'
    bootstrap+=functions(old,'one inputs download stage offline_env install command')
    sources['bootstrap.py']=bootstrap
    for name in ('rows','plan','codec','point','reader','job','measure','control','contract','threads','behavior','cue'):
        sources[name+'.py']=(HERE/(name+'.py')).read_text()
    sources['requirements.txt']=(ROOT/'sim/ab_gpu/requirements.txt').read_text()
    oldbundle=runpy.run_path(str(ROOT/'sim/ab_gpu/kernel/run.py'))['SOURCES']
    sources['config-hashes.json']=oldbundle['config-hashes.json']
    for name in ('train-labels.json','eval-labels.json'):
        sources[name]=(ASSETS/name).read_text()
    sources['probe-layouts.json']=(HERE/'probe-layouts.json').read_text()
    reader=(ROOT/'work/probe/run3.pt').read_bytes()
    digest=hashlib.sha256(reader).hexdigest()
    sources['reader-input.json']=json.dumps(dict(filename='point-reader.pt',sha256=digest))
    blobs={}
    sources['arms.json']=json.dumps(ARMS)
    sources['assets.json']=json.dumps({name:hashlib.sha256(data).hexdigest() for name,data in
                           [(n,sources[n].encode()) for n in ('train-labels.json','eval-labels.json','probe-layouts.json')]+[('reader.pt',reader)]})
    for name,code in sources.items():
        if name.endswith('.py'):
            compile(code,name,'exec')
    script=(HERE/'launch.py').read_text()+'\nSOURCES = '+repr(sources)+'\n'
    script+='BLOBS = '+repr({n:base64.b85encode(b).decode() for n,b in blobs.items()})
    script+='\nif __name__=="__main__":\n    main()\n'
    compile(script,'run.py','exec')
    assert len(script.encode()) <= 900_000, 'run.py exceeds 900 KB'
    (HERE/'kernel'/TAG/'run.py').write_text(script)
    meta=json.loads((ROOT/'sim/ab_gpu/kernel/kernel-metadata.json').read_text())
    owner=meta['id'].split('/')[0]
    meta['dataset_sources']=meta['dataset_sources']+[owner+'/chopsticks-point-reader']
    meta.update(id=owner+'/chopsticks-smolvla-approach',title='chopsticks-smolvla-approach')
    (HERE/'kernel'/TAG/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    (HERE/'requirements.txt').write_text(sources['requirements.txt'])
    (OUT/'upload').mkdir(parents=True,exist_ok=True)
    (OUT/'upload/point-reader.pt').write_bytes(reader)
    (OUT/'bundle.json').write_text(json.dumps(dict(files={n:hashlib.sha256(v.encode()).hexdigest()
                 for n,v in sources.items()},reader_sha=digest,reader_input='point-reader.pt',
                 run_sha=hashlib.sha256(script.encode()).hexdigest()),indent=2))
    print('built locally',len(script.encode()),'bytes; no external calls')


if __name__=='__main__':
    build()
