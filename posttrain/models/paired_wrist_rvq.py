"""64 causal rounds / 128 codes: all wrists first, then all fingers.

Each round predicts L/R independently from one shared hidden state. The next
round consumes the sum of both code embeddings / sqrt(2). This keeps native
Qwen hybrid recurrent/causal attention; no same-round teacher-label leakage.
Codec storage remains [B,8,16]: LW4, LF4, RW4, RF4.
"""
import math
from functools import lru_cache
import torch
import torch.nn.functional as F
from .joint58_rvq import Joint58RVQ

class PairedWristRVQ(Joint58RVQ):
    parallel_pairs=True
    def __init__(self,config,backbone):
        self.config=dict(config);self.levels=16;self.latents=8
        self.num_tokens=64  # VLM sequence length, NOT number of output codes.
        self.num_code_tokens=128;self.size=int(config.get('codebook_size',2048));self.base=int(config['base_vocab_size'])
        self.start=self.base+16*self.size;self.codec=None
        self.state_token=self.start+1 if config.get('vlm_state_token') else None
        if config.get('generation_order')!='all_wrists_then_all_fingers':raise ValueError('Explicit wrist-first schedule required')
        with torch.random.fork_rng(devices=[]):backbone.resize_token_embeddings(self.start+1+int(self.state_token is not None),mean_resizing=False)
    def _get_codec(self,device):
        if self.codec is None and not all(self.config.get(k) for k in ('codec_source','checkpoint','checkpoint_sha256','normalization_sha256')):
            raise RuntimeError('New 16-codebook codec has not been bound; training remains disabled')
        return super()._get_codec(device)
    @staticmethod
    @lru_cache(maxsize=32)
    def schedule(device):
        # [round, hand, (time, flattened part/level)]
        return torch.tensor([[[t,p*4+l],[t,(p+2)*4+l]] for p in [0,1] for t in range(8) for l in range(4)],device=device)
    def to_tokens(self,indices):
        if indices.shape[1:]!=(8,16) or (indices<0).any() or (indices>=self.size).any():raise ValueError('Codec indices must be [B,8,16]')
        s=self.schedule(indices.device)
        return indices[:,s[...,0],s[...,1]]+self.base+s[...,1]*self.size
    def from_tokens(self,tokens):
        if tokens.shape[1:]!=(64,2):raise ValueError('Expected [B,64,2] paired generation codes')
        s=self.schedule(tokens.device);idx=tokens-self.base-s[...,1]*self.size
        if (idx<0).any() or (idx>=self.size).any():raise ValueError('Wrong part/level token IDs')
        out=tokens.new_empty((len(tokens),8,16));out[:,s[...,0],s[...,1]]=idx;return out
    def canonical_tokens(self,tokens):
        idx=self.from_tokens(tokens);return (idx+self.base+torch.arange(16,device=idx.device)*self.size).reshape(-1,128)
    def append(self,inputs,previous_codes):
        if previous_codes.ndim!=3 or previous_codes.shape[-1]!=2 or previous_codes.shape[1]>63:raise ValueError('Expected 0..63 complete prior pairs')
        ids=inputs['input_ids'];suffix=torch.cat([ids.new_full((len(ids),1),self.start),previous_codes[:,:,0]],1)
        out=dict(inputs,input_ids=torch.cat([ids,suffix],1),attention_mask=torch.cat([inputs['attention_mask'],torch.ones_like(suffix)],1))
        if 'mm_token_type_ids' in inputs:out['mm_token_type_ids']=torch.cat([inputs['mm_token_type_ids'],torch.zeros_like(suffix)],1)
        out['_rvq_previous_pairs']=previous_codes
        return out
    def prepare_inputs(self,backbone,inputs):
        out=dict(inputs);pairs=out.pop('_rvq_previous_pairs');emb=backbone.get_input_embeddings()
        x=emb(out['input_ids'])
        if pairs.shape[1]:x=torch.cat([x[:,:-pairs.shape[1]],emb(pairs).sum(-2)/math.sqrt(2.)],1)
        out['inputs_embeds']=x
        return out
    def position_ids(self,backbone,inputs):
        ids=inputs['input_ids'];p,_=backbone.model.get_rope_index(input_ids=ids,mm_token_type_ids=inputs.get('mm_token_type_ids',torch.zeros_like(ids)),image_grid_thw=inputs.get('image_grid_thw'),attention_mask=inputs['attention_mask'])
        out=torch.cat([p[:1],p],0).clone()
        for b in range(len(ids)):
            at=(ids[b]==self.start).nonzero().flatten()
            if len(at)!=1:raise ValueError('One action start required')
            at=int(at[0]);rounds=torch.arange(ids.shape[1]-at,device=ids.device);anchor=p[0,b,at]
            # Positions describe the target round, including the start query.
            out[1,b,at:]=anchor+rounds//32*8+(rounds%32)//4
            out[2,b,at:]=anchor+rounds%4
            out[3,b,at:]=anchor+rounds//32
        return out
    @torch.no_grad()
    def targets(self,absolute,anchor,mask):
        if absolute.shape[1:]!=(32,58) or anchor.shape[1:]!=(58,) or mask.shape[1:]!=(32,2):raise ValueError('Wrong codec input shapes')
        valid=mask.all(1)[:,None,:].expand(-1,64,-1)
        codec=self.get_codec(absolute.device)
        encodable=mask.any(-1).all(-1)
        idx=torch.zeros((len(absolute),8,16),device=absolute.device,dtype=torch.long)
        with torch.autocast(device_type=absolute.device.type,enabled=False):
            if encodable.any():
                encoded=codec.encode(absolute[encodable].float(),anchor[encodable].float(),mask[encodable])
                if encoded.shape!=(int(encodable.sum()),8,16):raise ValueError('New codec must emit [B,8,16]')
                idx[encodable]=encoded.long()
        tokens=self.to_tokens(idx)
        offsets=self.base+self.schedule(tokens.device)[...,1]*self.size
        tokens=torch.where(valid,tokens,offsets)
        return tokens,valid
    def loss(self,hidden,targets,valid,backbone):
        if hidden.shape[1]!=64 or targets.shape[1:]!=(64,2):raise ValueError('Pair targets must align with 64 causal hidden states')
        # One batched projection and CE; no GPU nonzero / host synchronization.
        books=torch.arange(16,device=hidden.device)
        rounds=(books//4%2)[:,None]*32+torch.arange(8,device=hidden.device)[None,:]*4+books[:,None]%4
        hands=books//8
        x=hidden[:,rounds].permute(1,0,2,3).reshape(16,-1,hidden.shape[-1])
        w=backbone.lm_head.weight[self.base:self.start].reshape(16,self.size,-1)
        logits=torch.bmm(x,w.transpose(1,2)).float()
        labels=(targets[:,rounds,hands[:,None]]-self.base-books[None,:,None]*self.size).permute(1,0,2).reshape(-1)
        mask=valid[:,rounds,hands[:,None]].permute(1,0,2).reshape(-1)
        loss=F.cross_entropy(logits.reshape(-1,self.size),labels,reduction='none')
        return (loss*mask).sum()/mask.sum().clamp_min(1)
    def sample_pair(self,hidden,round_index,backbone,generators=None):
        left_book=(round_index//32)*4+round_index%4;codes=[]
        for hand in range(2):
            offset=self.base+(left_book+hand*8)*self.size
            logits=F.linear(hidden,backbone.lm_head.weight[offset:offset+self.size]).float()
            code=logits.argmax(-1) if generators is None else torch.stack([torch.multinomial(p,1,generator=g)[0] for p,g in zip(logits.softmax(-1),generators)])
            codes.append(code+offset)
        return torch.stack(codes,-1)
    @torch.no_grad()
    def predict(self,policy,conditioned,anchor,seeds=None,use_cache=True):
        if policy.vlm_state_projector is not None:
            conditioned=policy.add_vlm_state(conditioned,policy.normalized_state_from_anchor(anchor))
        batch=len(anchor);pairs=conditioned['input_ids'].new_empty((batch,0,2))
        generators=None if seeds is None else [torch.Generator(device=anchor.device).manual_seed(int(s)) for s in seeds]
        if generators is not None and len(generators)!=batch:raise ValueError('One seed per sample')
        cache=None
        if use_cache:
            # Action IDs do not change RoPE positions. Build the full layout once.
            dummy=conditioned['input_ids'].new_full((batch,63,2),self.base)
            layout=self.append(conditioned,dummy)
            all_positions=self.position_ids(policy.backbone,layout)
            all_mask=layout['attention_mask'];prefix_length=conditioned['input_ids'].shape[1]
            generated=conditioned['input_ids'].new_empty((batch,64,2))
        for k in range(64):
            if use_cache:
                positions=all_positions[:,:,:prefix_length+k+1]
                if cache is None:full=self.append(conditioned,pairs)
            else:
                full=self.append(conditioned,pairs);positions=self.position_ids(policy.backbone,full)
            if use_cache and cache is not None:
                embed=policy.backbone.get_input_embeddings()(pairs[:,-1:]).sum(-2)/math.sqrt(2.)
                out=policy.backbone.model.language_model(inputs_embeds=embed,position_ids=positions[:,:,-1:],attention_mask=all_mask[:,:prefix_length+k+1],past_key_values=cache,use_cache=True,return_dict=True)
            else:
                full['position_ids']=positions
                out=policy.backbone.model(**policy.prepare_vlm_inputs(full),use_cache=use_cache,return_dict=True)
            cache=out.past_key_values if use_cache else None
            pair=self.sample_pair(out.last_hidden_state[:,-1],k,policy.backbone,generators)
            if use_cache:
                generated[:,k]=pair;pairs=generated[:,:k+1]
            else:pairs=torch.cat([pairs,pair[:,None]],1)
        return self.decode(pairs,anchor),self.canonical_tokens(pairs)
