import json
from pathlib import Path
import numpy as np

def labels(test):
    import pyarrow as pa
    import pyarrow.parquet as pq
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    meta=json.loads(Path('work/smolvla/dataset-v5/smolvla-v5.json').read_text())
    ids=meta['validation' if test else 'train']
    triples=[]
    for idx in range(10):
        path=Path('work/demo5')/f'shard-{idx:02d}'
        log=list(map(json.loads,(path/'episodes.jsonl').read_text().splitlines()))
        src,=list((path/'dataset/data').rglob('*.parquet'))
        data=pq.ParquetFile(src).read(columns=['episode_index','frame_index','observation.teacher_state'],use_threads=False)
        first=np.where(data['frame_index'].to_numpy()==0)[0]
        assert np.array_equal(data['episode_index'].to_numpy()[first],np.arange(300))
        arr=data['observation.teacher_state'].combine_chunks().values.to_numpy().reshape(-1,25)
        for i in ids[::3]:
            if i//300!=idx: continue
            j=i%300
            seed=meta['episodes'][i]['seed']
            rows=arr[first[j:j+3]]
            assert np.all(rows[:,:24]==rows[0,:24])
            beans=rows[0,:24].reshape(6,4)
            c=beans[:,3].astype(int)
            xy=beans[:,:2].astype(float)*1000
            target=rows[:,24].astype(int)
            for h in range(3):
                r=log[j+h]
                assert r['seed']==seed and r['target']==target[h] and c[target[h]]==h
                assert r['rgb']==log[j]['rgb'] and r['scene']==log[j]['scene']
                assert r['color']==['red','green','white'][h]
                assert r['split']==('validation' if test else 'train')
            if test:
                g=meta['validation_geometry'][str(seed)]
                assert c[c>=0].tolist()==g['colors']
                np.testing.assert_allclose(xy[c>=0],np.array(g['xy'])*1000,atol=1e-5)
            triples.append((seed,xy,c,xy[target]))
    seeds,xy,c,y=map(np.stack,zip(*triples))
    assert seeds.tolist()==[meta['episodes'][i]['seed'] for i in ids[::3]]
    return seeds,xy,c,y
