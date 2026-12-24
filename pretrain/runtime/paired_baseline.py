"""Experiment-local label treatment; video/action arrays remain source-identical."""
import bisect, json, os, sqlite3
from collections import OrderedDict
from pathlib import Path
from paidex_pretrain.data.video32_h265_dataset import Video32Dataset as OriginalDataset

class Video32Dataset(OriginalDataset):
    def __init__(self,manifest,normalization,config):
        super().__init__(manifest,normalization,config)
        self.label_arm=config.get('paired_label_arm','old')
        assert self.label_arm in ('old','new')
        self.label_path=config.get('paired_label_snapshot')
        self.apply_new=self.label_arm=='new' and Path(manifest).name=='train.jsonl'
        self.label_connection=None;self.label_pid=None;self.label_cache=OrderedDict()
    def _find(self,key,start,end):
        if self.label_pid!=os.getpid():
            if self.label_connection is not None:self.label_connection.close()
            self.label_connection=sqlite3.connect(Path(self.label_path).as_uri()+'?mode=ro&immutable=1',uri=True)
            self.label_pid=os.getpid();self.label_cache=OrderedDict()
        if key not in self.label_cache:
            t=self.label_connection.execute('select id,task from tasks where path=?',(key,)).fetchone()
            if t is None:raise ValueError('Missing new task '+key)
            rows=self.label_connection.execute('select start_us,end_us,scene,left_hand,right_hand from segments where task_id=? order by start_us',(t[0],)).fetchall()
            self.label_cache[key]=(t[1],rows,[r[0] for r in rows])
            if len(self.label_cache)>256:self.label_cache.popitem(last=False)
        self.label_cache.move_to_end(key)
        task,rows,starts=self.label_cache[key];i=bisect.bisect_right(starts,start)-1
        if i<0 or rows[i][1]<=start:raise ValueError('Missing new segment '+key)
        anchor=rows[i];cursor=anchor[1]
        while cursor<end:
            i+=1
            if i>=len(rows) or rows[i][0]!=cursor:raise ValueError('New label coverage gap '+key)
            cursor=rows[i][1]
        fields=dict(zip(('scene','left_hand','right_hand'),anchor[2:]))
        if not task.strip() or not all(v.strip() for v in fields.values()):raise ValueError('Empty new label '+key)
        return task,fields
    def read_raw(self,index,load_image=True):
        from text_format import parse_old,format_fields
        s=super().read_raw(index,load_image=load_image)
        pos=bisect.bisect_right(self.ends,index)
        stand=int(self.pack_ids[pos]) >= 2*(1<<40)
        s['stored_instruction']=s['instruction'];s['stored_subtask']=s['subtask']
        if stand:
            row=s['original_parquet_row']
            task,fields=self._find(row['source_key'],round(s['timestamp']*1e6),round(row['action_timestamps'][-1]*1e6)+1)
            s['instruction']=task
            s['subtask_label_source']='egostand_frozen_relabel'
        else:
            fields=parse_old(s['subtask'])
            s['subtask_label_source']='egoscale_stored_old'
        s['subtask']=format_fields(fields);s['subtask_fields']=fields
        return s
    def __getstate__(self):
        d=super().__getstate__();d.update(label_connection=None,label_pid=None,label_cache=OrderedDict());return d
    def close(self):
        super().close()
        if getattr(self,'label_connection',None) is not None:self.label_connection.close();self.label_connection=None
        self.label_pid=None
        if hasattr(self,'label_cache'):self.label_cache.clear()

from paidex_pretrain.phoenix_data import PhoenixVideo32Dataset as OriginalPhoenixDataset

class PhoenixVideo32Dataset(Video32Dataset, OriginalPhoenixDataset):
    """Apply the same text treatment while retaining MAE current-frame pixels."""
    pass
