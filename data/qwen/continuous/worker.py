import json,time,os,sys,subprocess,threading,hashlib,signal,urllib.request
from pathlib import Path
from store import Store,signature,LostLease
from discovery import SUFFIXES

def healthy(endpoint):
 try:
  opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
  with opener.open(endpoint.removesuffix('/v1')+'/health',timeout=3)as r:return r.status==200
 except OSError:return False

def execute(cfg,endpoint,name):
 store=Store(cfg['state_root']);sys.path.insert(0,str(Path(cfg['publisher']).parent));from publish_chunks import collect
 while True:
  if not healthy(endpoint):time.sleep(5);continue
  import shutil
  scratch=Path(cfg['scratch_root']);scratch.mkdir(parents=True,exist_ok=True)
  if shutil.disk_usage(store.root).free<cfg['min_free_state_gib']*2**30 or shutil.disk_usage(scratch).free<cfg['min_free_scratch_gib']*2**30:time.sleep(30);continue
  jobs=store.claim(name,cfg['batch_videos'],cfg['lease_seconds'])
  if not jobs:time.sleep(5);continue
  done=threading.Event();lost=threading.Event();active=list(jobs)
  def keepalive():
   while not done.wait(20):
    try:
     # Jobs already committed by this batch are no longer heartbeat candidates.
     with store.connect()as c:pending=[r for r in active if c.execute("select 1 from jobs where id=? and lease=? and state='leased'",(r['id'],r['lease'])).fetchone()]
     if pending:store.heartbeat(pending,cfg['lease_seconds'])
    except Exception:lost.set();return
  thread=threading.Thread(target=keepalive,daemon=True);thread.start();child=None
  try:
   usable=[]
   for r in jobs:
    p=Path(r['video'])
    try:
     if signature(p)!=r['signature']or any(Path(str(p)+s).exists()for s in SUFFIXES)or time.time()-max(p.stat().st_mtime,p.stat().st_ctime)<cfg['stable_seconds']:store.reset(r,'source_changed_or_downloading');continue
    except OSError:store.reset(r,'source_missing_before_inference');continue
    revision=hashlib.sha256((r['identity']+r['signature']).encode()).hexdigest();r['output']=str(store.root/'work'/revision);usable.append(r)
   if not usable:continue
   folder=store.root/'batches'/jobs[0]['lease'];folder.mkdir(parents=True,exist_ok=True);manifest=folder/'jobs.jsonl';manifest.write_text(''.join(json.dumps(dict(video=r['video'],output=r['output']))+'\n'for r in usable))
   cmd=['bash',str(Path(cfg['pipeline'])/'run.sh'),str(manifest),'--config',str(Path(__file__).parent/'pipeline_config.json'),'--endpoint',endpoint,'--parallel-videos',str(cfg['batch_videos'])]
   env={**os.environ,'QWEN_PIPELINE_PYTHON':cfg['client_python'],'PYTHONDONTWRITEBYTECODE':'1'}
   with(folder/'runner.log').open('a')as log:
    child=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
    while child.poll()is None:
     if lost.wait(1):child.terminate();raise LostLease('heartbeat lost')
   if not manifest.with_suffix('.batch.json').is_file():raise RuntimeError('Runner exited before durable batch report; recover lease and cached requests')
   for r in usable:
    if lost.is_set():raise LostLease('heartbeat lost')
    try:
     if signature(r['video'])!=r['signature']:store.reset(r,'source_changed_during_inference');continue
    except OSError:store.reset(r,'source_missing_after_inference');continue
    task,segments,_,_=collect(dict(output=r['output'],training_chunks_us=[]),allow_partial=True,drop_noisy=True)
    reason='partial_or_complete_single_pass'if segments else 'empty_or_invalid_after_single_pass'
    store.commit(r,task,segments,r['output'],reason,cfg['model_name'])
    # Only remove request scratch after durable commit; keep compact diagnostics and timeline.
    diagnostic={k:json.loads((Path(r['output'])/k).read_text())for k in ['failure.json','run.json']if(Path(r['output'])/k).exists()}
    Path(r['output']).mkdir(parents=True,exist_ok=True)
    (Path(r['output'])/'retained_diagnostics.json').write_text(json.dumps(diagnostic,ensure_ascii=False))
    import shutil
    shutil.rmtree(Path(r['output'])/'calls',ignore_errors=True)
  finally:
   done.set();thread.join(timeout=35)
   if child is not None and child.poll()is None:
    child.terminate()
    try:child.wait(15)
    except subprocess.TimeoutExpired:child.kill();child.wait()
