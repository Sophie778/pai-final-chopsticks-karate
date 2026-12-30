"""Base SmolVLM vision transformer, CPU NumPy for full 4x4 patch grids.
See local transformers/models/smolvlm/modeling_smolvlm.py and hier2/frozen.py.
"""
import json
import numpy as np
from common import OUT, guard


def forward(f, tiles):
    meta = json.loads(f.read(int.from_bytes(f.read(8),'little')))
    start = f.tell()
    root = 'model.vlm_with_expert.vlm.model.vision_model.'
    def weight(name):
        spec = meta[root+name]
        assert spec['dtype']=='BF16'
        a,b = spec['data_offsets']
        f.seek(start+a)
        raw = np.frombuffer(f.read(b-a),dtype='<u2').astype('<u4')
        return (raw << 16).view('<f4').reshape(spec['shape'])

    def linear(x,name):
        return x @ weight(name+'.weight').reshape(-1,x.shape[-1]).T + weight(name+'.bias')

    def norm(x,name):
        u = x-x.mean(-1,keepdims=True)
        u /= np.sqrt((u*u).mean(-1,keepdims=True)+1e-6)
        return u*weight(name+'.weight')+weight(name+'.bias')

    n = len(tiles)
    patches = tiles.reshape(n,4,16,4,16,3).transpose(0,1,3,5,2,4).reshape(n*16,768)
    x = linear(patches.astype(np.float32)/127.5-1,'embeddings.patch_embedding')
    idx = (np.arange(4)[:,None]*32+np.arange(4))*8
    x.reshape(n,16,768)[:] += weight('embeddings.position_embedding.weight')[idx.ravel()]
    for i in range(12):
        p = f'encoder.layers.{i}.'
        y = norm(x,p+'layer_norm1')
        q,k,v = [linear(y,p+'self_attn.'+a+'_proj').reshape(n,16,12,64).transpose(0,2,1,3)
                 for a in ('q','k','v')]
        scores = (q @ k.swapaxes(-1,-2)) / 8
        prob = np.exp(scores-scores.max(-1,keepdims=True))
        prob /= prob.sum(-1,keepdims=True)
        x += linear((prob@v).transpose(0,2,1,3).reshape(n*16,768),p+'self_attn.out_proj')
        z = linear(norm(x,p+'layer_norm2'),p+'mlp.fc1')
        gelu = .5*z*(1+np.tanh(np.float32(np.sqrt(2/np.pi))*z*(1+.044715*z*z)))
        x += linear(gelu,p+'mlp.fc2')
        print(i,guard())
    return norm(x,'post_layernorm').reshape(n,16,768)[:,:8]


from common import selection_batch
OUT, _, _ = selection_batch()
with open('work/train_smoke/base/model.safetensors','rb') as f, np.load(OUT/'tiles.npz') as data:
    vis = forward(f,data['tiles'])
    assert np.isfinite(vis).all()
    with (OUT/'vision.npy').open('xb') as out:
        np.save(out,vis)
