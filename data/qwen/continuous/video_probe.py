import os,time,json
from pathlib import Path
SUFFIXES=[".aria2",".aria2__temp",".part",".tmp",".incomplete"]
def probe(r):
 p=Path(r['video'])
 try:
  st=p.stat();r.update(bytes=st.st_size,mtime_ns=st.st_mtime_ns,inode=st.st_ino)
  if any(Path(str(p)+s).exists()for s in SUFFIXES):r.update(state='pending',reason='download_marker');return r
  if not st.st_size:r.update(state='pending',reason='empty_file');return r
  if time.time()-max(st.st_mtime,st.st_ctime)<300:r.update(state='pending',reason='recent_write_wait_5min');return r
  import struct
  boxes=set();offset=0
  with p.open('rb')as f:
   while offset<st.st_size:
    f.seek(offset);b=f.read(8)
    if len(b)!=8:raise ValueError('Incomplete MP4 header')
    length,kind=struct.unpack('>I4s',b);header=8
    if length==1:length=struct.unpack('>Q',f.read(8))[0];header=16
    elif length==0:length=st.st_size-offset
    if length<header or offset+length>st.st_size:raise ValueError('Incomplete MP4 container')
    boxes.add(kind);offset+=length
  if not {b'moov',b'mdat'}<=boxes:raise ValueError('Missing MP4 moov/mdat')
  import av
  with av.open(str(p))as c:
   s=c.streams.video[0];s.codec_context.thread_count=1;next(c.decode(video=0));duration=float(s.duration*s.time_base)if s.duration else c.duration/1e6
   if duration<=0:raise ValueError('Invalid duration')
   c.seek(max(0,int((duration-.3)/float(s.time_base))),stream=s);last=None
   for f in c.decode(video=0):last=f
   if last is None:raise ValueError('Undecodable tail')
   end=float(last.pts*last.time_base)+1/float(s.average_rate or 30)
   if abs(end-duration)>.25:raise ValueError('Truncated video tail')
  after=p.stat()
  if(st.st_size,st.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise ValueError('File changed during probe')
  r.update(state='ready',seconds=duration,reason='complete_mp4_head_tail_decode_passed')
 except Exception as e:r.update(state='pending',reason=type(e).__name__+': '+str(e))
 return r
