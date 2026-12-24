"""Online source-specific subtask augmentation; preserve video/action contracts."""
import os,random,re,bisect,json
from pathlib import Path
from collections import Counter
import torch
from paired_baseline import Video32Dataset as PairedBase
from paidex_pretrain.data.video32_h265_dataset import Video32Dataset as RawDataset
from text_format import format_fields
LABEL=re.compile(r'(left\s*hand|right\s*hand)\s*[:：]',re.I)
ORDERS=(('left_hand','right_hand','scene'),('right_hand','left_hand','scene'),('scene','left_hand','right_hand'),('scene','right_hand','left_hand'))
def scale_transform(text,rng):
 matches=list(LABEL.finditer(text or ''))
 if len(matches)!=2 or text[:matches[0].start()].strip():return text,'scale_unparseable_original'
 keys=['left' if m.group(1).lower().startswith('left') else 'right' for m in matches]
 if set(keys)!={'left','right'}:return text,'scale_unparseable_original'
 ends=[matches[1].start(),len(text)]
 if any(not text[m.end():end].strip() for m,end in zip(matches,ends)):return text,'scale_unparseable_original'
 if rng.random()>=.5:return text,'scale_parsed_original'
 chunks=[text[m.start():end].strip() for m,end in zip(matches,ends)]
 return ' '.join(chunks[::-1]),'scale_swapped'
def stand_transform(fields,rng):
 keep=rng.random()<.5;order=rng.choice(ORDERS);parts=[]
 for k in order:
  v=fields[k].strip()
  if not v.endswith(('.', '!', '?', '。', '！', '？')):v+='.'
  parts.append((k.replace('_',' ')+': ' if keep else '')+v)
 return ' '.join(parts),'stand_labels_kept' if keep else 'stand_labels_removed'
class Video32Dataset(PairedBase):
 def read_raw(self,index,load_image=True):
  if not self.config.get('subtask_shuffle',{}).get('enabled') or Path(self.manifest).name!='train.jsonl':
   return super().read_raw(index,load_image)
  s=RawDataset.read_raw(self,index,load_image)
  if getattr(self,'_shuffle_pid',None)!=os.getpid():
   self._shuffle_pid=os.getpid();self._shuffle_rng=random.Random(torch.initial_seed());self._shuffle_counts=Counter()
  pos=bisect.bisect_right(self.ends,index);stand=int(self.pack_ids[pos])>=2*(1<<40)
  s['stored_instruction']=s['instruction'];s['stored_subtask']=s['subtask']
  if stand:
   row=s['original_parquet_row'];task,fields=self._find(row['source_key'],round(s['timestamp']*1e6),round(row['action_timestamps'][-1]*1e6)+1)
   s['instruction']=task;s['subtask_fields']=fields;s['subtask_label_source']='egostand_frozen_relabel'
   s['subtask'],kind=stand_transform(fields,self._shuffle_rng)
  else:
   s['subtask'],kind=scale_transform(s['subtask'],self._shuffle_rng);s['subtask_label_source']='egoscale_stored_original'
  self._shuffle_counts[kind]+=1
  n=sum(self._shuffle_counts.values())
  if n==1 or n%1024==0:
   root=Path(os.environ.get('PAIDEX_METRICS_DIR',Path(__file__).resolve().parents[1]/'formal/new'))/'text_audit';root.mkdir(parents=True,exist_ok=True)
   p=root/f'worker_{os.getpid()}.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(dict(pid=os.getpid(),rank=os.getenv('RANK'),seed=torch.initial_seed(),samples=n,counts=dict(self._shuffle_counts)),indent=2));tmp.replace(p)
  return s
