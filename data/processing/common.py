import os,json,time,hashlib,math
from pathlib import Path
C=Path(os.environ['EGOSCALE_RUN'])
FLASH=C
class ResourceStop(RuntimeError):pass
def request_stop(reason):
 # The first cause wins across hosts and workers. Later failures must not
 # embed/rewrite the shared marker and recursively grow its JSON payload.
 try:
  with (C/'STOP').open('x') as f:json.dump(reason,f,ensure_ascii=False,allow_nan=False)
 except FileExistsError:return False
 return True
def atomic_json(p,x):
 p=Path(p);t=p.with_name(p.name+f'.tmp.{os.getpid()}');t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False));t.replace(p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def resources():
 v=os.statvfs(FLASH);m={k:int(val.split()[0])*1024 for k,val in (l.split(':',1) for l in Path('/proc/meminfo').read_text().splitlines())}
 return {'free_bytes':v.f_bavail*v.f_frsize,'free_inodes':v.f_favail,'total_inodes':v.f_files,'inode_reserve_fraction':0.10,'inode_reserve_count':math.ceil(v.f_files*0.10) if v.f_files>0 else None,'free_inode_percent':100.0*v.f_favail/v.f_files if v.f_files>0 and v.f_favail>=0 else None,'memory_available':m['MemAvailable'],'epoch':time.time()}
def guard(extra_bytes=0):
 if (C/'STOP').exists():raise ResourceStop('Shared stop requested; see '+str(C/'STOP'))
 r=resources();v=os.statvfs(C)
 if r['free_bytes']<int(os.getenv('RESERVE_GIB','5'))*1024**3+extra_bytes or (0 <= r['free_inodes'] < 10000) or v.f_bavail*v.f_frsize<int(os.getenv('RESERVE_GIB','5'))*1024**3 or r['memory_available']<16*1024**3:
  request_stop({'reason':'resource_reserve','snapshot':r,'reservation':extra_bytes})
  raise ResourceStop('Resource reserve reached; see '+str(C/'STOP'))
 return r
