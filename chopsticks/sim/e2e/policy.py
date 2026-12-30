"""One CPU SmolVLA, mmap action-weight swapping, probe/testset reader unchanged."""
import time
import numpy as np
import torch
torch.set_num_threads(2)
import readout
from runtime import retire_torch_auxiliary_worker
retire_torch_auxiliary_worker()
torch.ones(512,512).sum()
from policy4 import load_cpu, normalization, prepare, CAMS, STATE
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK as MASK, OBS_LANGUAGE_TOKENS as IDS
from lerobot.policies.common.vla_utils import make_att_2d_masks
from lerobot.policies.common.flow_matching import euler_integrate
from core import sha


class Policy:
    def __init__(self):
        ck = torch.load('work/smolvla/run3/best.pt',map_location='cpu',weights_only=True,mmap=True)
        assert ck['kind'] == 'v5' and ck['run']['dataset'] == sha('work/smolvla/dataset-v5/smolvla-v5.json')
        self.model = load_cpu('work/train_smoke',ck).requires_grad_(False).eval()
        self.norm = normalization(ck['stats'],'cpu')
        self.run3 = ck['weights']
        obj = torch.load('work/point/weights-point.pt',map_location='cpu',weights_only=True,mmap=True)
        assert obj['run3'] == sha('work/smolvla/run3/best.pt')
        assert obj['reader'] == sha('work/probe/run3.pt')
        self.point = obj['weights']
        self.center,self.scale = obj['center'],obj['scale']
        self.model.point = torch.nn.Linear(2,720,bias=False).requires_grad_(False)
        assert self.point['point.weight'].shape == self.model.point.weight.shape
        reader = torch.load('work/probe/run3.pt',map_location='cpu',weights_only=True)
        self.reader = readout.Attention(3*64+26).eval()
        self.reader.load_state_dict(reader['weights'])
        self.att,self.rcenter,self.rscale = reader['att'],reader['center'],reader['scale']
        self.mode = None
        self.select('run3')

    def select(self,mode):
        if self.mode == mode: return
        for name,value in (self.point if mode == 'point' else self.run3).items():
            self.model.get_parameter(name).data = value
        self.mode = mode

    def read(self,kv):
        # Exact sim/point/testset.py Reader: 94 feature rows, fp16 rounding,
        # layers 1/5/15 spatial/image/language and all 16 colour-token rows.
        tokens,colors = [],[]
        pos = [8*r+c for r in range(4,8) for c in range(6)]
        for j,l in enumerate(kv.layers):
            def get(sl):
                return torch.cat([v.transpose(1,2)[:,sl].flatten(2) for v in (l.keys,l.values)],2)
            colors.append(get([131]))
            if j in (1,5,15):
                tokens.extend([get(pos),get(slice(64,128)).mean(1,keepdim=True),get(slice(128,140)).mean(1,keepdim=True)])
        features = torch.cat(tokens+colors,1).half().float()
        assert features.shape[1:] == (94,640)
        q,z = readout.inputs(features,None,None,self.att)
        return self.reader(q,z)*self.rscale+self.rcenter

    @torch.inference_mode()
    def __call__(self,obs,mode,seed):
        self.select(mode)
        torch.manual_seed(seed)
        begin = time.monotonic()
        model,core = self.model,self.model.model
        model.reset()
        x = prepare(model,self.norm,[obs])
        if mode == 'run3':
            chunk = model.predict_action_chunk(x)[0,:,:26]
            info = dict(read_mm=None)
        else:
            assert x[MASK].sum(1).tolist() == [12]
            images,imasks = model.prepare_images(x)
            em,pad,att = core.embed_prefix(images,imasks,x[IDS],x[MASK],state=model.prepare_state(x))
            assert pad.shape == (1,177) and pad[:,:140].all() and pad[:,176].all()
            _,kv = core.vlm_with_expert.forward(attention_mask=make_att_2d_masks(pad,att),
                position_ids=pad.cumsum(1)-1, inputs_embeds=[em,None],use_cache=True)
            read = self.read(kv)
            z = (read-self.center)/self.scale
            delta = model.point(z)[:,None,:]
            handle = core.action_time_mlp_out.register_forward_hook(lambda m,args,out:out+delta)
            try:
                eps = core.sample_noise((1,20,32),'cpu')
                chunk = euler_integrate(lambda a,t:core.denoise_step(pad,kv,a,t),eps,core.config.num_steps)[0,:,:26]
            finally:
                handle.remove()
            info = dict(read_mm=read[0].tolist(), normalized_point=z[0].tolist())
        mean,std = self.norm['action']
        result = (chunk.float()*std+mean).numpy()
        assert result.shape == (20,26) and np.isfinite(result).all()
        info.update(seconds=time.monotonic()-begin)
        return result,info
