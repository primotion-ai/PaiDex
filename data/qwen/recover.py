"""Queue a single fresh annotation for each missing video and merge only uncovered intervals."""
import json, argparse, sqlite3
from pathlib import Path
from publish_chunks import collect,clean_timeline

def recover(source,gaps,work,merge):
    db=sqlite3.connect(source.resolve().as_uri()+'?mode=ro',uri=True)
    jobs={}
    for row in map(json.loads,gaps.open()):
        key=row['source_key']
        if key not in jobs:
            import hashlib
            video=row.get('video')
            if not video:
                records = dict(db.execute("select name,1 from sqlite_master where type='table'"))
                record = None
                for table,field in (("origins","video_path"), ("jobs","video")):
                    if table in records:
                        record = db.execute(f"select {field} from {table} where source_key=?", (key,)).fetchone()
                        if record: break
                if not record:raise ValueError('Missing video for '+key)
                video=record[0]
            jobs[key]=dict(video=video,output=str(work/hashlib.sha256(key.encode()).hexdigest()))
    work.mkdir(exist_ok=True,parents=True)
    if not merge:
        with (work/'jobs.jsonl').open('x') as f:
            for job in jobs.values(): print(json.dumps(job),file=f)
        return
    dest=work/'recovered.sqlite'
    if dest.exists():raise FileExistsError(dest)
    dst=sqlite3.connect(dest)
    db.backup(dst)
    with dst:
        for key,job in jobs.items():
            task,segments,_,_=collect(dict(job,training_chunks_us=[]),allow_partial=True,drop_noisy=True)
            if not segments:continue
            dst.execute('insert or ignore into tasks(path,task) values(?,?)',(key,task))
            tid=dst.execute('select id from tasks where path=?',(key,)).fetchone()[0]
            old=list(dst.execute('select start_us,end_us from segments where task_id=? order by start_us',(tid,)))
            for a,b,*fields in clean_timeline(segments):
                for left,right in old:
                    if right<=a: continue
                    if left>=b: break
                    if a<left:dst.execute('insert into segments values(?,?,?,?,?,?)',(tid,a,left,*fields))
                    a=max(a,right)
                if a<b:dst.execute('insert into segments values(?,?,?,?,?,?)',(tid,a,b,*fields))
    dst.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','gaps','work'):p.add_argument(k,type=Path)
    p.add_argument('--merge',action='store_true')
    recover(**vars(p.parse_args()))
