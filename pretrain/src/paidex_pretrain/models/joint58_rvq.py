"""Frozen Joint58 codec + native VLM next-token action supervision.

Protocol adapted from Wall-X Qwen3.5 RVQ serialization/generation. Each level
has disjoint token IDs. Ground-truth codes are ONLY a causal training suffix;
expert memories are sliced before the suffix. No independent query decoder.
"""
import hashlib
import importlib.util
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class Joint58RVQ:
    def __init__(self, config, backbone):
        self.config = dict(config)
        self.levels = 8
        self.num_tokens = 64
        self.latents = 8
        self.size = int(config.get('codebook_size', 2048))
        self.base = int(config['base_vocab_size'])
        self.start = self.base + self.levels * self.size
        self.codec = None
        # Initialize added vocabulary without changing the baseline RNG stream.
        with torch.random.fork_rng(devices=[]):
            backbone.resize_token_embeddings(self.start + 1, mean_resizing=False)
        if backbone.get_input_embeddings().num_embeddings != self.start + 1:
            raise ValueError('RVQ vocabulary resize failed')

    def get_codec(self, device):
        if self.codec is not None:
            return self._get_codec(device)
        # Codec constructors initialize temporary weights before loading frozen
        # weights. Do not advance policy/flow RNG on first use or resume.
        import random
        import numpy as np
        py_state, np_state = random.getstate(), np.random.get_state()
        device = torch.device(device)
        devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
        try:
            with torch.random.fork_rng(devices=devices):
                return self._get_codec(device)
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)

    def _get_codec(self, device):
        if self.codec is None:
            import sys
            root = self.config['codec_source']
            sys.path.insert(0, root)
            path = Path(self.config['checkpoint'])
            h = hashlib.sha256()
            with path.open('rb') as f:
                for block in iter(lambda: f.read(8*1024*1024), b''): h.update(block)
            if h.hexdigest() != self.config['checkpoint_sha256']:
                raise ValueError('Frozen codec checkpoint SHA256 mismatch')
            spec = importlib.util.spec_from_file_location('joint58_frozen_inference', Path(root)/'codebook/inference.py')
            mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
            self.codec = mod.Joint58Codec(str(path), device=str(device))
            if self.codec.normalization_sha256 != self.config['normalization_sha256']:
                raise ValueError('Codec/Paidex normalization mismatch')
            self.codec.model.requires_grad_(False).eval()
        if self.codec.device != device:
            raise ValueError('Codec device changed after first use')
        self.codec.model.eval()
        return self.codec

    @torch.no_grad()
    def targets(self, absolute, anchor, mask):
        if absolute.shape[1:] != (32,58) or anchor.shape[1:] != (58,) or mask.shape[1:] != (32,2):
            raise ValueError('Joint58 target/state shape mismatch')
        # RVQ latents mix the entire trajectory. Exclude a sample's CE if any
        # frame has no valid hand, rather than inventing per-code temporal masks.
        valid_hand = mask.all(1)
        valid = valid_hand[:,None,:,None].expand(-1,8,-1,4).reshape(-1,64)
        encodable = mask.any(-1).all(-1)
        codec = self.get_codec(absolute.device)
        with torch.autocast(device_type=absolute.device.type, enabled=False):
            indices = torch.zeros((len(absolute),8,8),device=absolute.device,dtype=torch.long)
            if encodable.any():
                indices[encodable] = codec.encode(absolute[encodable], anchor[encodable], mask[encodable])
        indices = indices.masked_fill(~valid.reshape(-1,8,8),0)
        if indices.shape != (len(absolute),8,8): raise ValueError('Codec must emit B,8,8')
        return self.to_tokens(indices), valid

    def to_tokens(self, indices):
        if indices.shape[1:] != (8,8) or (indices < 0).any() or (indices >= self.size).any():
            raise ValueError('Invalid RVQ indices')
        offsets = torch.arange(8,device=indices.device)*self.size+self.base
        return (indices+offsets).reshape(len(indices),64)

    def from_tokens(self, tokens):
        indices=tokens.reshape(-1,8,8)-(torch.arange(8,device=tokens.device)*self.size+self.base)
        if (indices<0).any() or (indices>=self.size).any(): raise ValueError('Wrong RVQ level token')
        return indices

    def append(self, inputs, previous_codes):
        """Start + previous codes. Training passes 63, generation passes 0..63."""
        ids=inputs['input_ids']; n=len(ids)
        suffix=torch.cat((ids.new_full((n,1),self.start),previous_codes),dim=1)
        out=dict(inputs)
        out['input_ids']=torch.cat((ids,suffix),dim=1)
        out['attention_mask']=torch.cat((inputs['attention_mask'],torch.ones_like(suffix)),dim=1)
        if 'mm_token_type_ids' in inputs:
            out['mm_token_type_ids']=torch.cat((inputs['mm_token_type_ids'],torch.zeros_like(suffix)),dim=1)
        return out

    def loss(self, hidden, targets, valid, backbone):
        # One batch GEMM/CE for the 16384-class action vocabulary. Same objective.
        x = hidden.reshape(-1, hidden.shape[-1])
        labels = targets.reshape(-1)
        weights = valid.reshape(-1).float()
        scope = self.config.get('ce_vocabulary', 'full')
        if scope == 'action':
            logits = F.linear(x, backbone.lm_head.weight[self.base:self.start]).float()
            terms = F.cross_entropy(logits, labels-self.base, reduction='none')
            return (terms * weights).sum() / weights.sum().clamp_min(1)
        if scope != 'full':
            raise ValueError('Unknown CE vocabulary: ' + str(scope))
        # Historical full-vocabulary preflights still need bounded memory.
        total = x.sum() * 0
        for start in range(0, len(x), 8):
            def term(h, labels, mask):
                logits = backbone.lm_head(h).float()
                return (F.cross_entropy(logits, labels, reduction='none') * mask).sum()
            args = (x[start:start+8], labels[start:start+8], weights[start:start+8])
            total = total + (checkpoint(term, *args, use_reentrant=False)
                             if torch.is_grad_enabled() else term(*args))
        return total / weights.sum().clamp_min(1)

    @torch.no_grad()
    def decode(self, tokens, anchor):
        codec=self.get_codec(anchor.device)
        with torch.autocast(device_type=anchor.device.type,enabled=False):
            if anchor.ndim == 2 and anchor.shape[1] == 58:
                return codec.decode(self.from_tokens(tokens), anchor)
            return codec.decode_keypoints(self.from_tokens(tokens),anchor)

    def position_ids(self, backbone, inputs):
        """Wall RVQ time/level mRoPE; preserve 1-D causal positions separately."""
        ids=inputs['input_ids']
        positions,_=backbone.model.get_rope_index(
            input_ids=ids, mm_token_type_ids=inputs.get('mm_token_type_ids',torch.zeros_like(ids)),
            image_grid_thw=inputs.get('image_grid_thw'), attention_mask=inputs['attention_mask'])
        out=torch.cat((positions[:1],positions),dim=0).clone()
        for b in range(len(ids)):
            start=(ids[b]==self.start).nonzero().flatten()
            if not len(start): continue
            if len(start)!=1: raise ValueError('Expected one RVQ start token')
            at=int(start[0]);count=ids.shape[1]-at-1
            slots=torch.arange(count,device=ids.device)
            anchor=positions[0,b,at]
            out[1,b,at+1:]=anchor+1+slots//8
            out[2,b,at+1:]=anchor+1+slots%8
            out[3,b,at+1:]=anchor+1+slots%8
        return out
