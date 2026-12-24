"""Short DELETE-journal transactions: queue and committed labels share one DB."""
import sqlite3,json,time,uuid,contextlib,hashlib
from pathlib import Path
SCHEMA='''
create table if not exists history(identity text primary key,status text not null);
create table if not exists jobs(id integer primary key,identity text unique,dataset text,video text,source_key text,state text,seconds real default 0,valid_seconds real default 0,signature text,stable_since real,checked real default 0,last_seen real,lease text,deadline real,worker text,attempts integer default 0,finished real,reason text,output text);
create index if not exists pending on jobs(state,checked,id);
create index if not exists finished on jobs(state,finished);
create table if not exists tasks(id integer primary key,path text unique not null,task text not null);
create table if not exists segments(task_id integer,start_us integer,end_us integer,scene text,left_hand text,right_hand text,primary key(task_id,start_us))without rowid;
create table if not exists origins(task_id integer primary key,identity text unique,dataset text,video_path text,source_key text,model text);
create table if not exists unresolved(package text primary key,chunk_count integer,covered integer,reason text)without rowid;
create table if not exists meta(key text primary key,value text);
'''
class LostLease(Exception):pass
class Store:
 def __init__(self,root):self.root=Path(root);self.path=self.root/'pool.sqlite'
 @contextlib.contextmanager
 def connect(self,write=False):
  c=sqlite3.connect(self.path,timeout=30);c.row_factory=sqlite3.Row;c.execute('pragma busy_timeout=30000');c.execute('pragma synchronous=FULL')
  try:
   if write:c.execute('begin immediate')
   yield c
   if write:c.commit()
  except BaseException:c.rollback();raise
  finally:c.close()
 def init(self):
  self.root.mkdir(parents=True,exist_ok=True)
  with self.connect()as c:
   c.execute('pragma journal_mode=DELETE');c.executescript(SCHEMA)
   if 'valid_seconds'not in {r[1]for r in c.execute('pragma table_info(jobs)')}:c.execute('alter table jobs add column valid_seconds real default 0')
 def history(self,rows):
  with self.connect(True)as c:c.executemany('insert or ignore into history values(?,?)',rows)
 def observe(self,rows,now=None):
  now=time.time()if now is None else now
  with self.connect(True)as c:
   for r in rows:
    if c.execute('select 1 from history where identity=?',(r['identity'],)).fetchone():continue
    old=c.execute('select * from jobs where identity=?',(r['identity'],)).fetchone()
    if old is None:
     c.execute('insert into jobs(identity,dataset,video,source_key,state,signature,stable_since,last_seen,reason)values(?,?,?,?,?,?,?,?,?)',(r['identity'],r['dataset'],r['video'],r['source_key'],'pending',r['signature'],now,now,'new_observation'))
    elif old['state']not in ('done','empty','error','leased'):
     # A renamed alias is usable only after a new stable observation interval.
     changed=old['signature']!=r['signature']or old['video']!=r['video']
     c.execute('update jobs set video=?,source_key=?,signature=?,stable_since=?,last_seen=?,state=?,checked=?,reason=?,seconds=? where id=?',(r['video'],r['source_key'],r['signature'],now if changed else old['stable_since'],now,'pending'if changed or old['state']=='missing'else old['state'],0 if changed else old['checked'],'source_changed'if changed else old['reason'],0 if changed else old['seconds'],old['id']))
 def claim(self,worker,limit,lease_seconds):
  now=time.time();token=uuid.uuid4().hex
  with self.connect(True)as c:
   # A crashed process may have completed HTTP calls without a durable commit.
   c.execute("update jobs set state='ready',lease=null,deadline=null,worker=null where state='leased' and deadline<?",(now,))
   queues={d:[dict(r)for r in c.execute("select * from jobs where state='ready' and dataset=? order by id limit ?",(d,limit))]for d in ['human100k','egoscale']};selected=[]
   while len(selected)<limit and any(queues.values()):
    for d in ['human100k','egoscale']:
     if queues[d]and len(selected)<limit:selected.append(queues[d].pop(0))
   for r in selected:
    c.execute("update jobs set state='leased',lease=?,deadline=?,worker=?,attempts=attempts+1 where id=?",(token,now+lease_seconds,worker,r['id']));r.update(lease=token)
  return selected
 def heartbeat(self,jobs,lease_seconds):
  with self.connect(True)as c:
   for r in jobs:
    current=c.execute('select state,lease from jobs where id=?',(r['id'],)).fetchone()
    if current is not None and current['state']in ('done','empty','error','pending','missing')and current['lease']is None:continue
    n=c.execute("update jobs set deadline=? where id=? and state='leased' and lease=? and deadline>?",(time.time()+lease_seconds,r['id'],r['lease'],time.time())).rowcount
    if n!=1:raise LostLease(r['id'])
 def reset(self,r,reason):
  with self.connect(True)as c:
   c.execute("update jobs set state='pending',checked=0,stable_since=?,lease=null,deadline=null,reason=? where id=? and state='leased' and lease=?",(time.time(),reason,r['id'],r['lease']))
 def commit(self,r,task,segments,output,reason,model):
  now=time.time()
  with self.connect(True)as c:
   cur=c.execute('select * from jobs where id=?',(r['id'],)).fetchone()
   if cur is None or cur['state']!='leased'or cur['lease']!=r['lease']or cur['deadline']<=now:raise LostLease(r['id'])
   state='done'if task and segments else 'empty'
   if state=='done':
    tid=c.execute('insert into tasks(path,task)values(?,?)',(r['source_key'],task)).lastrowid
    c.executemany('insert into segments values(?,?,?,?,?,?)',[(tid,*s)for s in segments]);c.execute('insert into origins values(?,?,?,?,?,?)',(tid,r['identity'],r['dataset'],r['video'],r['source_key'],model))
   else:c.execute('insert or replace into unresolved values(?,0,0,?)',(r['identity'],reason))
   c.execute('update jobs set state=?,finished=?,reason=?,output=?,valid_seconds=?,lease=null,deadline=null where id=?',(state,now,reason,output,sum(b-a for a,b,*_ in segments)/1e6 if state=='done'else 0,r['id']))
 def status(self):
  now=time.time()
  with self.connect()as c:
   rows=[dict(r)for r in c.execute('select dataset,state,count(*) videos,sum(seconds)/3600 hours,sum(valid_seconds)/3600 valid_label_hours from jobs group by dataset,state')];windows={}
   for h in [1,3,6]:
    a=[dict(r)for r in c.execute("select state,count(*) videos,sum(seconds)/3600 source_hours,sum(valid_seconds)/3600 valid_label_hours from jobs where finished>=? group by state",(now-h*3600,))];windows[str(h)]={'outcomes':a,'with_labels_source_hours_per_day':sum((r['source_hours']or 0)*24/h for r in a if r['state']=='done'),'valid_label_hours_per_day':sum((r['valid_label_hours']or 0)*24/h for r in a if r['state']=='done')}
   history=[dict(r)for r in c.execute('select status,count(*) videos from history group by status')];pending_reasons=[dict(r)for r in c.execute("select dataset,reason,count(*) videos from jobs where state in ('pending','missing') group by dataset,reason")]
  return dict(epoch=now,counts=rows,history=history,windows=windows,pending_reasons=pending_reasons)
 def export(self,path):
  p=Path(path)
  if p.exists():raise FileExistsError(p)
  p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.building')
  if tmp.exists():raise FileExistsError(tmp)
  # SQLite online backup includes committed transactions only, including DELETE journals.
  with self.connect()as src:
   dst=sqlite3.connect(tmp)
   try:src.backup(dst);assert dst.execute('pragma quick_check').fetchone()==('ok',)
   finally:dst.close()
  tmp.replace(p)
def signature(p):
 s=Path(p).stat();return json.dumps([s.st_size,s.st_mtime_ns,s.st_ino,s.st_dev],separators=(',',':'))
