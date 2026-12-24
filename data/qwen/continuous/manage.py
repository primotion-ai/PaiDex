#!/usr/bin/env python3
import os,sys,json,time,signal,subprocess,hashlib,uuid,shutil,argparse,fcntl,datetime
from pathlib import Path
from store import Store
HERE=Path(__file__).resolve().parent

def load():
 cfg=json.loads((HERE/'config.json').read_text())
 cfg.update(pipeline=str(HERE.parent),publisher=str(HERE.parent/'publish_chunks.py'),
            client_python=sys.executable,vllm_python=os.getenv('VLLM_PYTHON',sys.executable))
 for k in ['human_root','ego_root','model_path','state_root','cache_root','scratch_root']:
  cfg[k]=str(Path(os.getenv('PAIDEX_'+k.upper(),cfg[k])).resolve())
 Path(cfg['scratch_root']).mkdir(exist_ok=True,parents=True)
 return cfg
def save(path,r):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(r,ensure_ascii=False,indent=2));tmp.replace(path)
def verify():
 locked=json.loads((HERE/'policy_lock.json').read_text())
 for path,digest in locked.items():
  p=HERE/path
  if hashlib.sha256(p.read_bytes()).hexdigest()!=digest:raise RuntimeError('Frozen policy/code changed: '+path)
def instance(cfg):
 p=Path(cfg['state_root'])/'instance.json'
 if not p.exists():save(p,dict(id=uuid.uuid4().hex))
 return json.loads(p.read_text())['id']
def owned(pid,tag):
 try:return ('CONTINUOUS_ANNOTATION_INSTANCE='+tag).encode()in Path('/proc') .joinpath(str(pid),'environ').read_bytes().split(b'\0')
 except OSError:return False
def stop_owned(cfg):
 tag=instance(cfg);groups=set()
 for p in Path('/proc').iterdir():
  if p.name.isdigit()and owned(int(p.name),tag):
   try:groups.add(os.getpgid(int(p.name)))
   except OSError:pass
 for pg in groups:
  if pg!=os.getpgrp():
   try:os.killpg(pg,signal.SIGTERM)
   except ProcessLookupError:pass
 for _ in range(20):
  if not any(owned(int(p.name),tag)for p in Path('/proc').iterdir()if p.name.isdigit()):return
  time.sleep(1)
 for pg in groups:
  if pg!=os.getpgrp():
   try:os.killpg(pg,signal.SIGKILL)
   except ProcessLookupError:pass

def gpu_preflight(gpus,cfg):
 if not gpus or len(set(gpus))!=len(gpus):raise ValueError('GPU list must be nonempty and unique')
 import socket
 for rank,gpu in enumerate(gpus):
  mem=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip()
  if int(mem)>cfg['free_gpu_max_mib']:raise RuntimeError(f'GPU {gpu} is occupied ({mem} MiB); refusing to start')
  s=socket.socket();s.settimeout(.3);busy=s.connect_ex(('127.0.0.1',cfg['port_base']+rank))==0;s.close()
  if busy:raise RuntimeError('Requested server port already in use')

def supervisor(cfg):
 from worker import healthy
 root=Path(cfg['state_root']);root.mkdir(parents=True,exist_ok=True)
 with(root/'supervisor.lock').open('a')as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);verify();stop_owned(cfg);gpus=cfg['gpus'];gpu_preflight(gpus,cfg);tag=instance(cfg);children={};last_launch={};unhealthy={};ever_healthy=set();stop=False
  def interrupted(*args):raise KeyboardInterrupt
  signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
  def spawn(key,cmd,env=None):
   if time.time()-last_launch.get(key,0)<15:return
   last_launch[key]=time.time()
   with(root/'logs'/f'{key}.log').open('a')as log:p=subprocess.Popen(cmd,env={**os.environ,**(env or {}),'CONTINUOUS_ANNOTATION_INSTANCE':tag},stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   children[key]=p;return p
  def alive(key):return key in children and children[key].poll()is None
  def kill(key):
   if key in children:
    p=children[key]
    try:os.killpg(p.pid,signal.SIGTERM)
    except ProcessLookupError:pass
    try:p.wait(20)
    except subprocess.TimeoutExpired:
     try:os.killpg(p.pid,signal.SIGKILL)
     except ProcessLookupError:pass
  (root/'logs').mkdir(exist_ok=True)
  try:
   while True:
    if not alive('scanner'):kill('scanner');spawn('scanner',[cfg['client_python'],str(HERE/'manage.py'),'scan-loop'])
    for rank,gpu in enumerate(gpus):
     key='model_'+str(rank);port=cfg['port_base']+rank;endpoint=f'http://127.0.0.1:{port}/v1'
     ready=healthy(endpoint)
     if ready:ever_healthy.add(key);unhealthy[key]=0
     else:unhealthy[key]=unhealthy.get(key,0)+1
     if alive(key)and not ready and ((key in ever_healthy and unhealthy[key]>=9)or time.time()-last_launch.get(key,0)>1800):kill('worker_'+str(rank));kill(key);ever_healthy.discard(key);unhealthy[key]=0
     if not alive(key):
      kill('worker_'+str(rank));kill(key);cache=Path(cfg['cache_root'])/tag/str(gpu);scratch=Path(cfg['scratch_root'])/tag[:12]/str(rank);scratch.mkdir(parents=True,exist_ok=True);env=dict(CUDA_VISIBLE_DEVICES=gpu,PORT=str(port),HOST='127.0.0.1',MODEL_PATH=cfg['model_path'],VLLM_PYTHON=cfg['vllm_python'],SERVED_MODEL_NAME=cfg['model_name'],TMPDIR=str(scratch))
      for var,suffix in dict(HF_HOME='hf',XDG_CACHE_HOME='xdg',VLLM_CACHE_ROOT='vllm',TRITON_CACHE_DIR='triton',TORCHINDUCTOR_CACHE_DIR='inductor',CUDA_CACHE_PATH='cuda',FLASHINFER_WORKSPACE_BASE='flashinfer').items():
       p=cache/suffix;p.mkdir(parents=True,exist_ok=True);env[var]=str(p)
      spawn(key,['bash',str(Path(cfg['pipeline'])/'start_server.sh')],env)
     if ready and alive(key)and not alive('worker_'+str(rank)):
      kill('worker_'+str(rank));spawn('worker_'+str(rank),[cfg['client_python'],str(HERE/'manage.py'),'worker','--endpoint',endpoint,'--name','gpu_'+gpu])
    save(root/'heartbeat.json',dict(epoch=time.time(),pid=os.getpid(),gpus=gpus,children={k:dict(pid=p.pid,alive=p.poll()is None)for k,p in children.items()}));time.sleep(10)
  finally:
   # Stop the scanner and clients before model servers; all descendants share their group.
   for key in sorted(children,key=lambda k:k.startswith('model_')):kill(key)
   stop_owned(cfg)

def scan(cfg,loop):
 from discovery import scan_once
 root=Path(cfg['state_root']);s=Store(root)
 with(root/'scanner.lock').open('a')as f:
  fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   try:r=scan_once(s,cfg);save(root/'scan_status.json',r)
   except Exception as e:
    save(root/'scan_error.json',dict(epoch=time.time(),error=repr(e)))
    if not loop:raise
   if not loop:break
   time.sleep(cfg['scan_interval_seconds'])

def main():
 p=argparse.ArgumentParser();p.add_argument('command',choices=['init','scan-once','scan-loop','status','worker','supervise','export']);p.add_argument('--gpus',help='Physical IDs, e.g. 4,5,6,7');p.add_argument('--endpoint');p.add_argument('--name');p.add_argument('--out');a=p.parse_args();cfg=load();root=Path(cfg['state_root']);s=Store(root)
 if a.command=='init':
  verify();s.init()
  with s.connect(True)as c:
   for key,value in [('model',cfg['model_name']),('precision','BF16'),('prompt_sha256',hashlib.sha256((Path(cfg['pipeline'])/'prompts.py').read_bytes()).hexdigest()),('pipeline_config',(HERE/'pipeline_config.json').read_text())]:c.execute('insert or replace into meta values(?,?)',(key,value))
  print(json.dumps(s.status(),ensure_ascii=False,indent=2))
 elif a.command=='status':
  r=s.status();r['timestamp']=datetime.datetime.now(datetime.timezone.utc).isoformat();r['state_root']=str(root)
  for n in ['scan_status','heartbeat']:
   path=root/(n+'.json')
   if path.exists():r[n]=json.loads(path.read_text());r[n]['age_seconds']=time.time()-r[n]['epoch']
  print(json.dumps(r,ensure_ascii=False,indent=2))
 elif a.command.startswith('scan-'):verify();scan(cfg,a.command=='scan-loop')
 elif a.command=='worker':
  verify();from worker import execute;execute(cfg,a.endpoint,a.name)
 elif a.command=='supervise':
  if a.gpus:cfg['gpus']=a.gpus.split(',')
  supervisor(cfg)
 elif a.command=='export':
  if not a.out:p.error('--out is required')
  s.export(a.out);print(a.out)
if __name__=='__main__':main()
