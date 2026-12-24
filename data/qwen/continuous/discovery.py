"""Discover primary videos without requiring action metadata or training chunks."""
import os,sys,json,time,sqlite3,collections,concurrent.futures as cf,multiprocessing,signal,importlib.util
from pathlib import Path
from store import signature
SUFFIXES=['.aria2','.aria2__temp','.part','.tmp','.incomplete']
# Reuse the validated head/tail + MP4-container checker; copy is bundled locally.
def probe_task(row):
 import video_probe
 def timeout(*a):raise TimeoutError('Probe exceeded 35 seconds')
 signal.signal(signal.SIGALRM,timeout);signal.alarm(35)
 try:return video_probe.probe(dict(video=row['video']))
 finally:signal.alarm(0)
def identify(dataset,video,cfg):
 p=Path(video);root=Path(cfg['human_root']if dataset=='human100k'else cfg['ego_root']);rel=p.relative_to(root).as_posix()
 source_key=rel if dataset=='human100k'else rel.split('/videos/',1)[0]
 key=rel if dataset=='human100k'else Path(source_key).name
 return dict(identity=dataset+':'+key,dataset=dataset,video=str(p),source_key=source_key,signature=signature(p))
def iter_videos(cfg):
 for dataset,root in [('human100k',cfg['human_root']),('egoscale',cfg['ego_root'])]:
  for directory,dirs,files in os.walk(root):
   drop={'data','meta','annotations','observation.images.main_right'}if dataset=='human100k'else{'data','meta','annotations','base_1_camera','base_2_camera','base_3_camera'}
   dirs[:]=[d for d in dirs if d not in drop]
   if dataset=='human100k'and not any('/videos/'+k+'/'in directory+'/'for k in ['observation.images.main','observation.images.main_left']):continue
   if dataset=='egoscale'and '/videos/base_0_camera/'not in directory+'/':continue
   for n in files:
    if n.endswith('.mp4'):
     try:yield identify(dataset,str(Path(directory)/n),cfg)
     except (OSError,ValueError):continue

def scan_once(store,cfg):
 now=time.time();seen=set();batch=[];duplicates=0;found=collections.Counter()
 # Prefer a stable complete alias if two directories expose the same task.
 aliases={}
 for r in iter_videos(cfg):
  found[r['dataset']]+=1;p=Path(r['video']);score=(not any(Path(str(p)+s).exists()for s in SUFFIXES),json.loads(r['signature'])[0]>0)
  if r['identity']in aliases:
   duplicates+=1
   if score<=aliases[r['identity']][0]:continue
  aliases[r['identity']]=(score,r)
 for _,r in aliases.values():
  seen.add(r['identity']);batch.append(r)
  if len(batch)>=500:store.observe(batch,now);batch=[]
 if batch:store.observe(batch,now)
 with store.connect(True)as c:
  waiting=[dict(r)for r in c.execute("select * from jobs where state in ('pending','missing','ready')")]
  for r in waiting:
   if r['identity']not in seen:c.execute("update jobs set state='missing',reason='original_video_missing' where id=?",(r['id'],))
   elif r['state']=='ready'and any(Path(r['video']+s).exists()for s in SUFFIXES):c.execute("update jobs set state='pending',stable_since=?,reason='download_marker_returned' where id=?",(now,r['id']))
 with store.connect()as c:rows=[dict(r)for r in c.execute("select * from jobs where state='pending' and stable_since<=? and checked<=?",(now-cfg['stable_seconds'],now-cfg['scan_interval_seconds']))]
 checked=0
 with cf.ProcessPoolExecutor(max_workers=cfg['probe_workers'],mp_context=multiprocessing.get_context('spawn'))as ex:
  for r,answer in zip(rows,ex.map(probe_task,rows,chunksize=1)):
   # Fenced by the observed signature, so a concurrent source revision cannot become ready.
   good=answer['state']=='ready'
   try:good=good and signature(r['video'])==r['signature']
   except OSError:good=False
   with store.connect(True)as c:c.execute("update jobs set state=?,seconds=?,checked=?,reason=? where id=? and state='pending' and signature=?",('ready'if good else'pending',answer.get('seconds',0),time.time(),answer.get('reason','probe_failed'),r['id'],r['signature']))
   checked+=1
 return dict(found=dict(found),duplicates=duplicates,checked=checked,epoch=time.time())
