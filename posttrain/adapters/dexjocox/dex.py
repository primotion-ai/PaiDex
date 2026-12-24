from posttrain.adapters.dexjocox.slots import state_order
import os,json,glob
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
root=Path(os.environ.get('DATA','datasets/dexjoco-x'))
I=np.eye(3)
def rot(q):return Rotation.from_quat(q[..., [1,2,3,0]]).as_matrix()
def six(r):return r[...,:,:2].swapaxes(-1,-2).reshape(*r.shape[:-2],6)
def unsix(x):
 a,b=np.split(x,2,-1)
 unit=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-10)
 a=unit(a);c=unit(np.cross(a,b));return np.stack([a,np.cross(c,a),c],-1)
def camera(d):
 f=d['cameras']['front'];assert f['body']=='world'
 return np.diag([1,-1,-1])@rot(np.array(f['quaternion_body_wxyz'])).T,np.array(f['position_body_m'])
def prompt(task,h,d):return f"Task: {task}. Robot hand: {h}. {d['instruction']}"
def encode(x,st):
 offset,scale=st
 return (x-offset)/scale
def inverse(z,st):
 offset,scale=st
 return z[...,:len(offset)]*scale+offset
def quant(x,w=None,active=None):
 out=[]
 for j,v in enumerate(x.T):
  good=slice(None) if active is None else active[:,j]
  v=v[good]
  if not len(v):out.append((0.,1.));continue
  if w is None:q=np.quantile(v,[.01,.99])
  else:
   idx=np.argsort(v);cw=np.cumsum(w[good][idx]);v=v[idx]
   pos=np.array([.01,.99])*(cw[-1]-1);lo=np.floor(pos).astype(int)
   a=v[np.searchsorted(cw,lo,side='right')];b=v[np.searchsorted(cw,np.ceil(pos).astype(int),side='right')]
   q=a+(b-a)*(pos-lo)
  c=q.mean();scale=max(1e-6,(q[1]-q[0])/2)
  if w is not None:scale=max(scale,np.max(abs(v-c))/8)
  out.append((c,scale))
 return np.array(out).T
def fit(x,w=None,active=None):
 return quant(x.astype(float),w,active)
def state_vec(p,r,q,st):
 mu,scale,codec,_=st
 return np.pad(np.r_[(np.r_[p,six(r)]-mu)/scale,encode(q,codec)],(0,22-len(codec[0])))
def target(p,r,P,R):return np.concatenate([P-p,six(r.swapaxes(-1,-2)@R)-six(I)],-1)
def prepare():
 from .codec_io import pack
 files=sorted(root.glob('*/*/scene_*/native.npz'));assert len(files)==2100
 validation=set(json.load(open(Path(__file__).with_name('val.json'))));assert len(validation)==105
 info=[];data={};stats={};start=0
 for f in files:
  task,h,scene,_=f.relative_to(root).parts;train='_'.join([task,h,scene]) not in validation
  d=json.load(open(f.with_name('contract.json')));C,o=camera(d)
  with np.load(f) as a:
   s,u,m,sm,am=[a[k] for k in ('state','action','arm_mask','state_mask','action_mask')]
  n=len(s);assert np.all(m==[True,task.startswith('bimanual')])
  info.append(dict(key='_'.join([task,h,scene]),task=task,hand=h,train=train,start=start,n=n,text=prompt(task,h,d)))
  for side,name in enumerate(['left','right']):
   j=1-side
   if not m[0,j]:continue
   nq=len(d['joint_names'][name]);na=len(d['actuator_names'][name])
   assert np.all(sm[:,j]==(np.arange(31)<7+nq)) and np.all(am[:,j]==(np.arange(28)<6+na))
   x=s[:,j].astype(float);y=u[:,j];r=rot(x[:,3:7]);p=x[:,:3]
   data.setdefault((h,side),[]).append((start,train,(p-o)@C.T,C@r,x[:,7:7+nq],(p+y[:,:3]-o)@C.T,C@Rotation.from_rotvec(y[:,3:6]).as_matrix()@r,y[:,6:6+na]))
  start+=n
 assert start==933865
 S=np.zeros((start,2,31),'f');A=np.zeros_like(S);M=np.zeros_like(S,bool)
 anchors=np.zeros((start,2,12),'f');goals=np.zeros_like(anchors)
 rules={};scales={}
 for key,rows in data.items():
  h,b=key
  cat=lambda i:np.concatenate([row[i] for row in rows if row[1]])
  task_at={e['start']:e['task'] for e in info}
  for task in sorted(set(task_at[row[0]] for row in rows)):
   u=np.concatenate([row[7] for row in rows if row[1] and task_at[row[0]]==task])
   med=np.median(u,axis=0)
   fixed=(np.ptp(u,axis=0)<=np.deg2rad(.5))|((abs(u-med)>.001).mean(0)<=.01)
   rules[h,b,task]=(fixed,med)
  w=np.c_[cat(2),six(cat(3))];mu,scale=quant(w)
  wt=np.concatenate([np.minimum(32,np.arange(len(row[2]))+1) for row in rows if row[1]])
  active=np.concatenate([np.broadcast_to(~rules[h,b,task_at[row[0]]][0],row[7].shape) for row in rows if row[1]])
  aligned=cat(4).shape[1]==active.shape[1]
  qs=fit(cat(4),active=active[:,state_order(h,b)] if aligned else None)
  us=fit(cat(7),wt,active)
  stats[key]=(mu,scale,qs,us)
  end=np.zeros(start,int)
  for k,tr,p,r,q,P,R,u in rows:
   z=slice(k,k+len(p));S[z,b,:9]=(np.c_[p,six(r)]-mu)/scale
   S[z,b,9:9+len(qs[0])]=encode(q,qs);A[z,b,9:9+len(us[0])]=encode(u,us);M[z,b,:9+len(us[0])]=1
   fixed,med=rules[h,b,task_at[k]]
   if fixed.any():
    idx=9+np.flatnonzero(fixed);M[z,b,idx]=False;A[z,b,idx]=0
    if aligned:S[z,b,9+np.flatnonzero(fixed[state_order(h,b)])]=0
   anchors[z,b]=np.c_[p,r.reshape(-1,9)];goals[z,b]=np.c_[P,R.reshape(-1,9)]
   if tr:end[z]=np.arange(len(p),0,-1)
  sc=np.empty((32,9),'f')
  for i in range(32):
   idx=np.flatnonzero(end>i);x=anchors[idx,b];y=goals[idx+i,b]
   v=np.abs(target(x[:,:3],x[:,3:].reshape(-1,3,3),y[:,:3],y[:,3:].reshape(-1,3,3)))
   sc[i,:3]=np.quantile(v[:,:3],.99,axis=0);sc[i,3:]=np.quantile(v[:,3:].max(1),.99)
  scales.setdefault(h,np.ones((32,2,9),'f'))[:,b]=np.maximum(.001,sc)
  print(key,len(w),qs[1].shape,us[1].shape,sc[0,:4])
 assert np.isfinite(S).all() and np.isfinite(A).all()
 print('fixed axes',sum(f.sum() for f,_ in rules.values()))
 assert len(rules)==63 and len(stats)==14
 for k,v in dict(S=S,A=A,M=M,anchors=anchors,goals=goals).items():np.save(k,v)
 Path('codec.json').write_text(json.dumps(pack((stats,scales,rules)),allow_nan=False));json.dump(info,open('index.json','w'))
if __name__=='__main__':prepare()
