"""Ordered front, left wrist and right wrist input for both pretrained image encoders."""
import numpy as np
import torch
from posttrain.data.collate import MultimodalCollator

class HandsOnCollator(MultimodalCollator):
    def __init__(self,processor,phoenix_config):
        super().__init__(processor,supervise_subtask=False)
        assert not phoenix_config['enabled']
        self.limit=1024
        tok=processor.tokenizer
        self.img,self.start,self.end=[tok.convert_tokens_to_ids(x) for x in ('<|image_pad|>','<|vision_start|>','<|vision_end|>')]
    def encode(self,samples,kind):
        assert kind=='conditioned' and all(len(s['images'])==3 and all(im.mode=='RGB' and im.size==(256,256) for im in s['images']) for s in samples)
        v=dict(super().encode(samples,kind))
        g=v['image_grid_thw'];ids=v['input_ids']
        assert ids.shape[1]<=self.limit and g.shape==(3*len(samples),3) and torch.all(g==g.new_tensor([1,16,16]))
        i,j=torch.where(ids==self.start)
        assert torch.all((ids==self.start).sum(-1)==3) and torch.all((ids==self.img).sum(-1)==192)
        assert torch.all(ids[i[:,None],j[:,None]+torch.arange(1,65)]==self.img) and torch.all(ids[i,j+65]==self.end)
        return v
    def __call__(self,samples):
        batch=super().__call__(samples)
        batch['window_index']=torch.tensor([s['window_index'] for s in samples],dtype=torch.long)
        return batch
