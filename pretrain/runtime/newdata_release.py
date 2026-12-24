"""Published 18-bundle loader plus the existing online text shuffle and RVQ targets."""
import json, os, random, hashlib
from pathlib import Path
from collections import Counter
import torch
from paidex_pretrain.data.video32_dataset_release import Video32Dataset as Base
from paired_dataset import stand_transform, scale_transform
from text_format import format_fields

class Video32Dataset(Base):
 def read_raw(self,index,load_image=True):
  s=super().read_raw(index,load_image)
  train=Path(self.manifest).name=='train.jsonl'
  shuffle=train and self.config.get('subtask_shuffle',{}).get('enabled')
  if getattr(self,'_shuffle_pid',None)!=os.getpid():
   self._shuffle_pid=os.getpid();self._shuffle_rng=random.Random(torch.initial_seed());self._shuffle_counts=Counter()
  rng=self._shuffle_rng
  if shuffle and self.config.get('subtask_shuffle',{}).get('rng_mode')=='sample_epoch_v1':
   if not hasattr(self,'shuffle_epoch'):raise ValueError('Deterministic text shuffle requires explicit epoch')
   pid,slot=self._locate(index)
   key=json.dumps(['sample_epoch_v1',self.config['subtask_shuffle']['seed'],self.shuffle_epoch,int(pid),int(slot)],separators=(',',':'))
   rng=random.Random(int.from_bytes(hashlib.sha256(key.encode()).digest(),'big'))
  fields=s.get('subtask_fields')
  if fields is None:
   try:
    parsed=json.loads(s.get('subtask') or '')
    if isinstance(parsed,dict) and all(isinstance(parsed.get(k),str) and parsed[k].strip() for k in ('scene','left_hand','right_hand')):fields=parsed
   except (ValueError,TypeError):pass
  s.setdefault('stored_instruction',s['instruction']);s.setdefault('stored_subtask',s.get('subtask'))
  if fields is not None:
   if not all(isinstance(fields.get(k),str) and fields[k].strip() for k in ('scene','left_hand','right_hand')):raise ValueError('Invalid published structured text')
   if s.get('relabeled_task'):s['instruction']=s['relabeled_task']
   s['subtask_fields']=fields
   if shuffle:s['subtask'],kind=stand_transform(fields,rng)
   else:s['subtask']=format_fields(fields);kind='structured_eval'
  elif shuffle:s['subtask'],kind=scale_transform(s.get('subtask') or '',rng)
  else:kind='stored_eval'
  if train:
   self._shuffle_counts[kind]+=1
   self._shuffle_counts['source:'+s.get('subtask_label_source','stored')]+=1
   n=sum(v for k,v in self._shuffle_counts.items() if not k.startswith('source:'))
   if n==1 or n%1024==0:
    root=Path(os.environ['PAIDEX_METRICS_DIR'])/'text_audit';root.mkdir(parents=True,exist_ok=True)
    p=root/f'worker_{os.getpid()}.json';tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(pid=os.getpid(),rank=os.getenv('RANK'),samples=n,counts=dict(self._shuffle_counts))));tmp.replace(p)
  return s
