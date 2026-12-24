"""Align observed frames and complete future actions to continuous captions."""
import argparse, bisect, functools, json, sqlite3, struct
from pathlib import Path
import numpy as np
from old_subtask_parser_v2 import parse,flags
from publish_chunks import chunk_coverage,clean_timeline

@functools.lru_cache(10000)
def reject(raw):
 if not isinstance(raw,str):return True
 z=parse(raw);return z['status']=='review' or any(flags(raw,z).values())

def match(row,timeline):
    obs=row['observation_row']
    action=np.asarray(row['action_source_rows'])
    ts=np.asarray(row['action_timestamps'])
    if not (0<=obs<obs+32<row['frames'] and action.shape==ts.shape==(32,)
            and np.array_equal(action,np.arange(obs+1,obs+33))
            and np.allclose(ts,action/30,rtol=0,atol=.001)
            and abs(row['timestamp']-obs/30)<=.001):
        return None
    if row.get('check_previous') and reject(row.get('subtask')):return None
    origin=row.get('origin_frame',0)
    start=round((origin+obs)*1_000_000/30)
    last=round((origin+int(action[-1]))*1_000_000/30)
    count,kept=chunk_coverage(timeline,[(start,last)])
    return timeline[min(kept)][2:] if count else None

def build(source,chunks,output,missing):
    """Input is ordered by global pack ID. Slots retain their physical bit positions."""
    src=sqlite3.connect(source.resolve().as_uri()+'?mode=ro',uri=True)
    @functools.lru_cache(128)
    def labels(key):
        row=src.execute('select id,task from tasks where path=?',(key,)).fetchone()
        if not row:return None,[]
        return row[1],clean_timeline(list(src.execute(
            'select start_us,end_us,scene,left_hand,right_hand from segments where task_id=? order by start_us',(row[0],))))
    if output.exists():raise FileExistsError(output)
    output.parent.mkdir(exist_ok=True,parents=True)
    tmp=output.with_suffix('.partial')
    if tmp.exists():raise FileExistsError(tmp)
    db=sqlite3.connect(tmp)
    db.executescript('create table packs(id integer primary key,mask integer,labels blob);create table labels(id integer primary key,task text,scene text,left_hand text,right_hand text);')
    import itertools
    with db,missing.open('x') as gaps,chunks.open() as lines:
        for pid,rows in itertools.groupby(map(json.loads,lines),lambda r:r['pack_id']):
            found={}
            for row in rows:
                slot=row['frame_id']
                if slot not in range(32) or slot in found:raise ValueError(slot)
                task,timeline=labels(row['source_key'])
                text=match(row,timeline)
                if text is None:
                    print(json.dumps(row,ensure_ascii=False),file=gaps)
                    continue
                found[slot]=db.execute('insert into labels(task,scene,left_hand,right_hand) values(?,?,?,?)',(task,*text)).lastrowid
            if found:
                db.execute('insert into packs values(?,?,?)',(pid,sum(1<<i for i in found),
                    b''.join(struct.pack('<I',found[i]) for i in sorted(found))))
    db.close()
    src.close()
    tmp.rename(output)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','chunks','output','missing'): p.add_argument(k,type=Path)
    build(**vars(p.parse_args()))
