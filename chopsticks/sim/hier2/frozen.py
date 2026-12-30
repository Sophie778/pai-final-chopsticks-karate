"""Frozen visual patches and text-only 16-layer prefix, cached independently."""
from pathlib import Path
import numpy as np
import torch
import prefix

OUT=Path('work/hier2')
TMP=OUT/'tmp'

def load(name):
    policy=prefix.load()
    if name=='base':
        from safetensors import safe_open
        with safe_open('work/train_smoke/base/model.safetensors',framework='pt') as f:
            for k,p in policy.named_parameters():
                if k.startswith('model.vlm_with_expert.vlm.') and p.requires_grad:
                    assert '.vision_model.' in k
                    p.data.copy_(f.get_tensor(k))
                    print(k,end=' ')
        print()
    elif name!='run3':
        raise ValueError(name)
    policy.requires_grad_(False)
    return policy.model.vlm_with_expert

def check():
    mem,n=prefix.status()
    assert n<=2 and mem<3000000
    return mem,n

@torch.inference_mode()
def visual(vlm,images):
    x=torch.from_numpy(images).permute(0,3,1,2).float()/127.5-1
    return vlm.get_vlm_model().vision_model(pixel_values=x).last_hidden_state[:,:8].numpy().copy()

@torch.inference_mode()
def text(vlm,sentences,mode='causal'):
    tok=vlm.processor.tokenizer([s.rstrip()+'\n' for s in sentences],padding=True,return_tensors='pt')
    if mode in ('causal','wide'):
        model=vlm.get_vlm_model().text_model
        h=model(input_ids=tok.input_ids,attention_mask=tok.attention_mask,use_cache=False).last_hidden_state
        return h.numpy(),tok.attention_mask.bool().numpy()
    emb=vlm.embed_language_tokens(tok.input_ids)
    keep=tok.attention_mask.bool()
    hidden=vlm(attention_mask=keep[:,:,None]&keep[:,None,:],
        position_ids=keep.long().cumsum(1)-1,inputs_embeds=[emb*emb.size(-1)**.5,None],
        use_cache=True)[0][0]
    return hidden.numpy(),keep.numpy()

if __name__=='__main__':
    vlm=load('base')
    print('base',check())
    images=np.load('work/hier/tmp/v5.npy')
    out=[]
    for i in range(0,len(images),48):
        out.append(visual(vlm,images[i:i+48]))
        print(i,check())
    np.save(TMP/'base.npy',np.concatenate(out))
