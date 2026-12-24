"""Paidex 4B continuous two-hand rollout adapter."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch,yaml
from .encoding import encode,decode,REP
from .cameras import CAMERAS
from .model import load_posttrained
from posttrain.data.processor import build_processor
from posttrain.data.wrist_stepwise import StepwiseWristNormalizer
from posttrain.flow import move
from .optical import transform58
from .vision import HandsOnCollator

class Policy:
 def __init__(self,checkpoint,cfg,device='cuda:0'):
  ck=Path(checkpoint);root=Path(cfg['manifest_dir'])
  from .optical import fixed_camera
  self.transform=fixed_camera(cfg['inference']['camera']);assert cfg['data']['representation']==REP
  self.model,rep=load_posttrained(ck,cfg);assert rep['strict'];self.model=self.model.to(device=device,dtype=torch.bfloat16).eval()
  self.collator=HandsOnCollator(build_processor(cfg['model']),cfg['model']['phoenix']);self.device=torch.device(device)
  stats=json.loads((root/'normalization.json').read_text());self.st,self.act=[StepwiseWristNormalizer(stats,k) for k in ('state','action')]
 @torch.inference_mode()
 def __call__(self,st,img,prompt,*,steps=10):
  T=self.transform;anchor=transform58(encode(st),np.linalg.inv(T));state=torch.from_numpy(self.st.encode(anchor))
  ims=[Image.fromarray(img[k]).convert('RGB').resize((256,256),Image.Resampling.BICUBIC) for k in CAMERAS]
  prefix=move(self.collator.encode([dict(state=state,images=ims,instruction=prompt,subtask='')],'conditioned'),self.device)
  mask=torch.ones((1,32,58),dtype=torch.bool,device=self.device)
  with torch.autocast(self.device.type,dtype=torch.bfloat16):
   y=self.model.predict_actions(prefix,state[None].to(self.device),action_mask=mask,steps=steps)[0].float().cpu().numpy()
  return decode(transform58(self.act.decode_absolute(y,anchor),T))
