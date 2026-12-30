"""Frozen run3 VLM. Each row consists solely of candidate RGB patches and text."""
import json, resource, os, time, sys, hashlib
from pathlib import Path
import numpy as np
import torch
import policy4

OUT=Path('work/hier')
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

def status():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,len(os.listdir('/proc/self/task'))

def load():
    ck=torch.load('work/smolvla/run3/best.pt',map_location='cpu',weights_only=True,mmap=True)
    assert ck['step']==29000
    assert ck['run']['dataset']==hashlib.sha256(Path('work/smolvla/dataset-v5/smolvla-v5.json').read_bytes()).hexdigest()
    return policy4.load_cpu(Path('work/train_smoke'),ck).eval()

@torch.inference_mode()
def extract(vlm,images,text):
    model=vlm.get_vlm_model()
    # Keep spatial features before pixel shuffle. Merge for the joint prefix.
    rgb=torch.from_numpy(images).permute(0,3,1,2).float()/127.5-1.
    tokens=model.vision_model(pixel_values=rgb).last_hidden_state
    visual=model.connector(tokens)
    assert visual.shape[1]==1 and tokens.shape[1]==16
    encoded=vlm.processor.tokenizer([t.rstrip()+'\n' for t in text],padding=True,return_tensors='pt')
    words=vlm.embed_language_tokens(encoded.input_ids)
    # Same bidirectional RGB/text prefix scaling as SmolVLA. No state or action tokens.
    emb=torch.cat([visual,words],1)*words.shape[-1]**.5
    keep=torch.nn.functional.pad(encoded.attention_mask.bool(),(1,0),value=True)
    hidden=vlm(attention_mask=keep[:,:,None]&keep[:,None,:],
               position_ids=keep.long().cumsum(1)-1,inputs_embeds=[emb,None],use_cache=True)[0][0]
    # The fourth word in the task template, or the newline for a blank task.
    q=hidden[torch.arange(len(text)),encoded.attention_mask.sum(1).clamp(max=4)]
    return tokens[:,:8].numpy().copy(),q.numpy().copy()

def main(smoke=False):
    model=load()
    print('loaded',status())
    vlm=model.model.vlm_with_expert
    for name in ['v5','live']:
        images=np.load(OUT/f'tmp/{name}.npy')
        rows=json.loads((OUT/f'{name}-samples.json').read_text())
        ids=list(range(len(rows)))
        if name=='live':
            ids=ids[::3]
        pairs=[(i,rows[i]['task']) for i in range(len(rows))]
        pairs.extend((i,'') for i in ids if rows[i]['split']!='train')
        directory=OUT/f'tmp/{name}-features'
        directory.mkdir(exist_ok=True)
        start=time.monotonic()
        for k in range(0,len(pairs),32):
            path=directory/f'{k}.npz'
            if not smoke and path.exists():continue
            batch=pairs[k:k+32]
            a,b=extract(vlm,images[[i for i,t in batch]],[t for i,t in batch])
            assert np.isfinite(a).all() and np.isfinite(b).all()
            print(name,k,len(batch),round(time.monotonic()-start,2),status())
            assert status()[1]<=2 and status()[0]<2800000
            if smoke:
                if k>=32:return
                continue
            tmp=directory/'writing.npz'
            np.savez(tmp,image=a,text=b,index=[i for i,t in batch],empty=[not t for i,t in batch])
            tmp.replace(path)

if __name__=='__main__':
    main('--smoke' in sys.argv)
