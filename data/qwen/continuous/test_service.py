import unittest,tempfile,json,time,concurrent.futures,sqlite3,sys
from pathlib import Path
from store import Store,LostLease,signature
from discovery import identify
import video_probe
class QueueTests(unittest.TestCase):
 def setUp(self):self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.s=Store(self.root);self.s.init()
 def tearDown(self):self.tmp.cleanup()
 def add(self,n=20):
  rows=[dict(identity=f'human100k:v{i}',dataset='human100k',video=f'/v{i}',source_key=f'v{i}',signature='[]')for i in range(n)];self.s.observe(rows)
  with self.s.connect(True)as c:c.execute("update jobs set state='ready',seconds=10")
 def test_concurrent_claims_disjoint_and_no_duplicate_admission(self):
  self.add(40);self.add(40)
  with concurrent.futures.ThreadPoolExecutor(max_workers=8)as ex:jobs=[j for rows in ex.map(lambda i:self.s.claim(str(i),5,600),range(8))for j in rows]
  self.assertEqual(len(jobs),40);self.assertEqual(len({j['id']for j in jobs}),40);self.assertEqual(self.s.claim('extra',1,600),[])
 def test_atomic_commit_fencing_and_resume(self):
  self.add(1);old=self.s.claim('old',1,600)[0]
  with self.s.connect(True)as c:c.execute('update jobs set deadline=?',(time.time()-1,))
  new=self.s.claim('new',1,600)[0];seg=[(0,1000000,'scene','left action','right action')]
  with self.assertRaises(LostLease):self.s.commit(old,'task',seg,'/out','ok','model')
  with self.assertRaises(LostLease):self.s.heartbeat([old],600)
  self.s.commit(new,'task',seg,'/out','ok','model');self.s.heartbeat([new],600)
  self.assertEqual(Store(self.root).claim('restart',1,600),[])
  with self.s.connect()as c:self.assertEqual(c.execute('select count(*)from tasks').fetchone()[0],1);self.assertEqual(c.execute("select state from jobs").fetchone()[0],'done')
  self.s.export(self.root/'snapshot.sqlite');c=sqlite3.connect(self.root/'snapshot.sqlite');self.assertEqual(c.execute('select count(*)from segments').fetchone()[0],1);c.close()
 def test_single_pass_empty_is_terminal(self):
  self.add(1);j=self.s.claim('w',1,600)[0];self.s.commit(j,None,[],'/out','repeat_discarded','m');self.assertEqual(self.s.claim('next',1,600),[])
 def test_history_missing_return_revision_stability(self):
  r=dict(identity='human100k:x',dataset='human100k',video='/x',source_key='x',signature='a');self.s.history([(r['identity'],'already_labelled')]);self.s.observe([r]);self.assertEqual(self.s.status()['counts'],[])
  r['identity']='human100k:y';self.s.observe([r],100);r['signature']='b';self.s.observe([r],200)
  with self.s.connect()as c:q=c.execute('select *from jobs').fetchone();self.assertEqual(q['stable_since'],200);self.assertEqual(q['state'],'pending')
 def test_reuse_exact_cleanup_rules(self):
  cfg=json.loads((Path(__file__).parent/'config.json').read_text());sys.path.insert(0,str(Path(__file__).resolve().parents[1]));from publish_chunks import clean_timeline,has_generation_loop
  self.assertTrue(has_generation_loop('hold '*30));self.assertFalse(has_generation_loop('The left hand holds a cup while the right hand turns the knob.'))
  self.assertEqual(clean_timeline([(0,10,'s','l','r'),(5,15,'S','L','R')]),[(0,5,'s','l','r'),(10,15,'S','L','R')])
 def test_shutdown_only_owned_processes(self):
  import manage,subprocess,os,uuid
  tag=uuid.uuid4().hex;cfg={'state_root':str(self.root)};manage.save(self.root/'instance.json',dict(id=tag))
  a=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'],env={**os.environ,'CONTINUOUS_ANNOTATION_INSTANCE':tag},start_new_session=True)
  b=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'],start_new_session=True)
  try:
   manage.stop_owned(cfg);a.wait(timeout=5);self.assertIsNone(b.poll())
  finally:
   if a.poll()is None:a.kill();a.wait()
   b.kill();b.wait()
 def test_policy_lock_detects_mutation(self):
  import manage,hashlib
  p=self.root/'prompt.py';p.write_text('unchanged');(self.root/'policy_lock.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest()}));before=manage.HERE
  try:
   manage.HERE=self.root;manage.verify();p.write_text('changed')
   with self.assertRaises(RuntimeError):manage.verify()
  finally:manage.HERE=before
 def test_probe_complete_marker_and_corrupt_mp4(self):
  import av,numpy as np
  p=self.root/'v.mp4'
  with av.open(str(p),'w')as c:
   s=c.add_stream('mpeg4',rate=30);s.width=64;s.height=64;s.pix_fmt='yuv420p'
   for i in range(60):
    f=av.VideoFrame.from_ndarray(np.full((64,64,3),i,dtype=np.uint8),format='rgb24')
    for packet in s.encode(f):c.mux(packet)
   for packet in s.encode():c.mux(packet)
  real=video_probe.time.time
  try:
   video_probe.time.time=lambda:real()+301
   r=video_probe.probe(dict(video=str(p)));self.assertEqual(r['state'],'ready');self.assertAlmostEqual(r['seconds'],2,places=2)
   marker=Path(str(p)+'.aria2');marker.touch();self.assertEqual(video_probe.probe(dict(video=str(p)))['state'],'pending');marker.unlink()
   with p.open('ab')as f:f.write(b'truncated')
   self.assertEqual(video_probe.probe(dict(video=str(p)))['state'],'pending')
  finally:video_probe.time.time=real
if __name__=='__main__':unittest.main(verbosity=2)
