"""Frozen absolute58 codec. Raw physical units at the public API boundary."""
import torch
from codebook.split_model import SplitTokenizer
from codebook.representation import representation, transform
from codebook.normalization import encode as norm_encode, decode as norm_decode

class Joint58Codec:
    def __init__(self,path,device='cuda'):
        from pathlib import Path
        from safetensors.torch import load_file
        from codebook.common import ROOT
        import json, numpy as np
        from codebook.normalization import load_stats
        from codebook.common import sha
        if str(path).endswith('.safetensors'):
            arch=json.loads((ROOT/'architecture.json').read_text())
            p=dict(architecture=arch,representation=representation(arch['action_mode']),
                   model=load_file(str(path)),normalization=load_stats(ROOT/'normalization/normalization.json'),
                   normalization_sha256=sha(ROOT/'normalization/normalization.json'))
        else:
            p=torch.load(path,map_location='cpu',weights_only=True)
        self.mode=p['architecture'].get('action_mode', 'absolute')
        if self.mode!='relative_wrist_t0':raise ValueError('Expected relative wrists and absolute joints')
        if p.get('representation')!=representation(self.mode) or p['architecture'].get('codec_type')!='temporal_grouped_wrist_finger4_v1':raise ValueError('Not a temporal grouped four-part checkpoint')
        if p['architecture'].get('normalization_version')!='stepwise_wrist_v1':raise ValueError('Not a stepwise checkpoint')
        self.latents=32//p['architecture']['compression_ratio']
        self.device=torch.device(device)
        if self.device.type=='cuda' and self.device.index is None:self.device=torch.device('cuda',torch.cuda.current_device())
        self.normalization_sha256=p['normalization_sha256']
        self.model=SplitTokenizer(p['architecture']).to(device).eval().requires_grad_(False)
        state = p['model']
        if str(path).endswith('.safetensors'):
            # The released tokenizer holds parameters and learned centroids.
            # Recreate deterministic positional caches and mark codebooks ready.
            expected = self.model.state_dict()
            published = {k for k, _ in self.model.named_parameters()}
            published.update(k for k in expected if k.endswith('.embed'))
            if set(state) != published:
                raise ValueError('Unexpected codec tensors', set(state) ^ published)
            for key in set(expected) - published:
                if key.endswith('.initted'):
                    expected[key].fill_(True)
                elif not key.endswith(('.inv_freq', '.sin_cached', '.cos_cached', '.cluster_size', '.embed_avg')):
                    raise ValueError('Unrecognized codec buffer: ' + key)
            expected.update(state)
            state = expected
        self.model.load_state_dict(state,strict=True)
        self.norm={k:torch.as_tensor(v,device=device).float() for k,v in p['normalization'].items()}

    def _state(self,state):
        state=torch.as_tensor(state,device=self.device).float()
        if state.ndim!=2 or state.shape[1]!=58 or not torch.isfinite(state).all():raise ValueError('Invalid state58')
        return norm_encode(state,self.norm,'state')

    @torch.no_grad()
    def encode(self,action,state,hand_mask=None):
        action=torch.as_tensor(action,device=self.device).float();a=self._state(state)
        if action.shape!=(len(a),32,58):raise ValueError('Invalid absolute58 shape')
        if hand_mask is None:m=torch.ones((len(a),32,2),device=self.device,dtype=torch.bool)
        else:m=torch.as_tensor(hand_mask,device=self.device).bool()
        if m.shape!=(len(a),32,2) or not m.any(-1).all():raise ValueError('Invalid hand mask')
        cm=m.repeat_interleave(29,-1)
        if not torch.isfinite(action[cm]).all():raise ValueError('Invalid active action')
        raw_state=torch.as_tensor(state,device=self.device).float()
        target=transform(action,raw_state,self.mode)
        x=norm_encode(target,self.norm,'action').masked_fill(~cm,0)
        types=torch.zeros(len(a),device=self.device,dtype=torch.long)
        return self.model.encode(x,a,cm)

    @torch.no_grad()
    def decode(self,indices,state):
        ids=torch.as_tensor(indices,device=self.device).long();a=self._state(state)
        if ids.shape!=(len(a),self.latents,16) or (ids<0).any() or (ids>=2048).any():raise ValueError('Invalid RVQ codes')
        types=torch.zeros(len(a),device=self.device,dtype=torch.long)
        y=self.model.decode(ids,a)
        target=norm_decode(y,self.norm)
        return transform(target,torch.as_tensor(state,device=self.device).float(),self.mode,inverse=True)

    @torch.no_grad()
    def decode_keypoints(self,indices,anchor):
        from paidex_pretrain.data.joint58_frame import observation_anchor,decode_absolute
        anchor=torch.as_tensor(anchor,device=self.device).float()
        raw=anchor.cpu().numpy();state=observation_anchor(raw)
        action=self.decode(indices,state)
        xyz=decode_absolute(raw,action.cpu().numpy())
        return torch.as_tensor(xyz,device=self.device,dtype=torch.float32)
