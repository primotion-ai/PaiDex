"""Build a sampled manifest while preserving physical slots and annotation masks."""
from pathlib import Path
import argparse,ctypes as ct,hashlib,json,sqlite3,time
import numpy as np
import pyarrow.parquet as pq
from paidex_pretrain.data.sampled_manifest import validate_index,sha256
lib=ct.CDLL(str(Path(__file__).with_name('sampling.so').resolve()))

def ptr(x):
 assert x.flags.c_contiguous
 return ct.c_void_p(x.ctypes.data)

def select(pid,tag,orig,c,goal,ego):
 if not goal or goal%32 or goal>=2**32:raise ValueError('Use a positive multiple of 32 below 2**32')
 n=np.bitwise_count(c)
 rem=goal-int(n[~ego].sum());a=n[ego];hist=np.bincount(a,minlength=33);s=np.arange(33)
 assert len(a)<=rem<=np.maximum(1,a).sum()
 lo=0.;hi=1.
 for _ in range(55):
  r=(lo+hi)/2
  if np.dot(hist,np.maximum(1,s*r))<rem:lo=r
  else:hi=r
 # A shared probability for all candidate slots above each pack's minimum.
 weight=np.maximum(1,s*hi)
 q=np.floor(weight[a]).astype('u1');need=rem-int(q.sum())
 rng=np.random.default_rng(0x135295a)
 for k in rng.permutation(33):
  if not need:break
  if weight[k]%1==0:continue
  ids=np.flatnonzero(a==k);cnt=min(need,round(len(ids)*(weight[k]%1)))
  if cnt:q[rng.choice(ids,cnt,replace=False)]+=1;need-=cnt
 if need:
  ids=np.flatnonzero((q<a)&(q==np.floor(weight[a])))
  q[rng.choice(ids,need,replace=False)]+=1
 assert int(q.sum())==rem and (q>=1).all() and (q<=np.maximum(1,a)).all()
 out=np.empty_like(a,dtype='u4');oe=orig[ego];ce=c[ego]
 lib.pick(len(a),ptr(oe),ptr(ce),ptr(q),ptr(out))
 assert (np.bitwise_count(out)==q).all() and not (out&~np.where(ce!=0,ce,oe)).any()
 kee=c.copy();kee[ego]=out;num=np.bitwise_count(kee)
 assert int(num.sum())==goal and not (kee&~orig).any() and (kee[ego]!=0).all() and (kee[~ego]==c[~ego]).all()
 active=np.flatnonzero(num);cnt=num[active];order=np.empty(len(active),'u4')
 splits=lib.order_packs(len(active),ptr(cnt),ptr(order))
 assert (np.bincount(order,minlength=len(order))==1).all()
 # Shuffle groups of intact 32-row batches to remove bucket-depletion bias.
 ids=active[order];ends=np.cumsum(num[ids],dtype='u4')
 assert int(ends[-1])==goal
 stops=np.flatnonzero(ends%32==0)+1;starts=np.r_[0,stops[:-1]];width=stops-starts
 shuf=rng.permutation(len(stops));base=np.repeat(starts[shuf]-np.r_[0,np.cumsum(width[shuf])[:-1]],width[shuf])
 ids=ids[base+np.arange(len(ids))];ends=np.cumsum(num[ids],dtype='u4')
 assert np.array_equal(np.sort(ids),active) and (ends[-1]==goal)
 assert splits==int(goal//32-np.count_nonzero(ends%32==0))
 rec=np.empty(len(ids),dtype=[('pid','<u8'),('overlay','<u4'),('keep','<u4'),('end','<u4')])
 rec['pid']=pid[ids];rec['overlay']=tag[ids];rec['keep']=kee[ids];rec['end']=ends
 return rec

def grid(rows,mask):
    result=0
    for i,(frame,t) in enumerate(rows):
        if mask>>i & 1:
            tick=round(t*5) if frame%6 or abs(t*30-frame)>.2 else frame//6
            if tick%5 in (0,2):result|=1<<i
    return result

def build(root,goal,overlay):
    src=root/'manifests/train.jsonl'
    dest=root/'sampled'
    dest.mkdir(exist_ok=False)
    db=sqlite3.connect(overlay.resolve().as_uri()+'?mode=ro',uri=True) if overlay else None
    def parts():
        for entry in map(json.loads,src.open()):
            pid=entry['pack_id']
            if db:
                row=db.execute('select mask from packs where id=?',(pid,)).fetchone()
                if not row: continue
                tag=row[0]
            else:tag=entry.get('row_mask',0)
            base=tag or (1<<entry['length'])-1
            table=pq.read_table(root/entry['labels'],columns=['observation_row','timestamp'])
            if base>>len(table):raise ValueError(pid)
            cand=grid(zip(table.column(0).to_pylist(),table.column(1).to_pylist()),base)
            yield pid,tag,base,cand
    data=np.fromiter(parts(),dtype='u8,u4,u4,u4')
    pid,tag,orig,c=[np.ascontiguousarray(data[k]) for k in data.dtype.names]
    ego=np.isin(pid>>40,[0,1,11,15,17])
    if not goal:goal=(int(np.bitwise_count(c[~ego]).sum())+int(np.sum(np.maximum(1,np.bitwise_count(c[ego])))))//32*32
    rec=select(pid,tag,orig,c,goal,ego)
    index=dest/'packs.npy'
    np.save(index,rec,allow_pickle=False)
    desc=dict(format='video32_sampled_48x32_v1',packs=len(rec),samples=goal,index=index.name,sha256=sha256(index))
    validate_index(index,desc)
    (dest/'train.jsonl').write_text(json.dumps(desc))
    val=src.with_name('val.jsonl')
    (dest/'val.jsonl').write_bytes(val.read_bytes() if val.exists() else b'')
    hashes=dict(train=sha256(dest/'train.jsonl'),index=sha256(index),val=sha256(dest/'val.jsonl'))
    (dest/'ready.json').write_text(json.dumps(dict(complete=True,status='validated',manifest_sha256=hashes,totals={'train':goal})))
    print(desc)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--goal',type=int,default=0)
    p.add_argument('--overlay',type=Path)
    build(**vars(p.parse_args()))
