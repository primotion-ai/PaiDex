"""Arm-only URDF FK and joint-limited warm-start IK for absolute optical-frame pose9."""
import ast,json
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from posttrain.adapters.bench2dex.base.src.prepare import P

def unit(x):
    n=np.linalg.norm(x)
    if n<1e-9: raise ValueError('Degenerate frame axis')
    return x/n

def transform(xyz,R):
    T=np.eye(4);T[:3,3]=xyz;T[:3,:3]=R;return T

def origin(j):
    o=j.find('origin')
    vec=lambda k:np.fromstring(o.get(k,'0 0 0') if o is not None else '0 0 0',sep=' ')
    return transform(vec('xyz'), Rotation.from_euler('xyz',vec('rpy')).as_matrix())

def derive(robot,side,rows,all_hand,official,cam):
    xml=ET.parse(P/'config/urdf'/(robot+'.urdf')).getroot()
    js=xml.findall('joint'); names=official['name_sanitize']
    by_name={names.get(j.get('name'),j.get('name')):j for j in js}
    par={j.find('child').get('link'):j for j in js}
    def path(link):
        r=[]
        while link in par:
            j=par[link];r.insert(0,j);link=j.find('parent').get('link')
        return r
    paths=[path(by_name[r['name']].find('parent').get('link')) for r in rows if r['slot']<67]
    chain=[]
    for tup in zip(*paths):
        if len(set(tup))!=1:break
        chain.append(tup[0])
    def name(j):return names.get(j.get('name'),j.get('name'))
    arm={r['name']:r['index'] for r in rows if r['slot']>=67}
    assert {name(j) for j in chain if j.get('type')!='fixed'}==set(arm),(robot,side)
    joints=[];root_T=np.eye(4)
    for j in chain:
        T=origin(j);root_T=root_T@T
        d=dict(origin=T.tolist(),name=name(j))
        if j.get('type')!='fixed':
            assert j.get('type') in ('revolute','continuous')
            lim=j.find('limit');d.update(idx=arm[name(j)],axis=unit(np.fromstring(j.find('axis').get('xyz'),sep=' ')).tolist(),limits=[float(lim.get('lower')),float(lim.get('upper'))])
        joints.append(d)
    # Neutral knuckle landmarks fix the orientation of a rigid arm EEF; moving
    # wrist FE/AA is independently predicted and never applied twice.
    roots={}
    for finger in ('index','middle','ring','pinky'):
        cand=[(i,n) for n,i,_,label in all_hand if label.startswith(finger+'_MCP') and n in by_name]
        if not cand:continue
        p=path(by_name[min(cand)[1]].find('child').get('link'));T=np.eye(4)
        for j in p:T=T@origin(j)
        roots[finger]=(np.linalg.inv(root_T)@T)[:3,3]
    lateral='pinky' if 'pinky' in roots else 'ring'
    x=unit(roots[lateral]-roots['index']);v=roots.get('middle',(roots[lateral]+roots['index'])/2)
    y=unit(v-x*(x@v));palm=transform([0,0,0],np.stack([x,y,np.cross(x,y)],axis=-1))
    # The RPC guarantees qpos and RGB, not camera extrinsics. Use a fixed nominal
    # stereo-left optical frame at training and inference, including randomized episodes.
    tree=ast.parse((P/'vendor/Bench2Dex/robots'/(robot+'.py')).read_text())
    const={}
    for n in tree.body:
        if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name):
            try:const[n.targets[0].id]=ast.literal_eval(n.value)
            except (ValueError,TypeError):pass
    xpos=const.get('BASE_X_OFFSET')
    if xpos is None:
        node=next(n for n in ast.walk(tree) if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='robot_pos')
        xpos=ast.literal_eval(node.value.elts[0])
    pos=[xpos,-.55+const['BACK_EDGE_MARGIN'],.75+const['BASE_Z_OFFSET']]
    world_base=transform(pos,Rotation.from_euler('xyz',const['ROBOT_RPY_DEG'],degrees=True).as_matrix())
    eye=np.array(cam['position']);z=unit(np.array(cam['target'])-eye);x=unit(np.cross(z,[0,0,1]));world_cam=transform(eye,np.stack([x,np.cross(z,x),z],axis=-1))
    return dict(end_link=chain[-1].find('child').get('link'),knuckle_lateral=lateral,root_to_camera=(np.linalg.inv(world_cam)@world_base).tolist(),palm=palm.tolist(),chain=joints)

class Arm:
    def __init__(self,spec):
        self.base=np.asarray(spec['root_to_camera']);self.palm=np.asarray(spec['palm'])
        self.steps=[];self.idx=[];self.lo=[];self.hi=[]
        fixed=np.eye(4)
        for j in spec['chain']:
            fixed=fixed@np.asarray(j['origin'])
            if 'idx' in j:
                self.steps.append((fixed,np.array(j['axis'])));fixed=np.eye(4)
                self.idx.append(j['idx']);self.lo.append(j['limits'][0]);self.hi.append(j['limits'][1])
        self.tip=fixed@self.palm;self.lo=np.array(self.lo);self.hi=np.array(self.hi)
    def fk(self,q,axes=False):
        q=np.asarray(q);T=np.broadcast_to(self.base,(*q.shape[:-1],4,4));points=[];dirs=[]
        for i,(fixed,axis) in enumerate(self.steps):
            T=T@fixed
            if axes:points.append(T[:3,3].copy());dirs.append(T[:3,:3]@axis)
            theta=q[...,i,None]*axis
            rot=Rotation.from_rotvec(theta.reshape(-1,3)).as_matrix().reshape(*q.shape[:-1],3,3)
            T=T.copy();T[...,:3,:3]=T[...,:3,:3]@rot
        T=T@self.tip
        if axes:
            J=np.concatenate([np.cross(dirs,T[:3,3]-points),dirs],axis=1).T
            return T,J
        return T
    def encode(self,native,limit=False):
        q=native[...,self.idx]
        T=self.fk(np.clip(q,self.lo,self.hi) if limit else q);return np.concatenate([T[...,:3,3],T[...,:3,0],T[...,:3,1]],axis=-1)
    def solve(self,p,q0):
        try:
            x=unit(p[3:6]);y=unit(p[6:9]-x*(x@p[6:9]))
        except ValueError:return q0.copy()
        goal=np.stack([x,y,np.cross(x,y)],axis=1)
        err=lambda T:np.r_[p[:3]-T[:3,3],Rotation.from_matrix(goal@T[:3,:3].T).as_rotvec()]
        q=np.clip(q0,self.lo,self.hi);w=np.array([1,1,1,.25,.25,.25])
        for _ in range(40):
            T,J=self.fk(q,True);e=err(T)*w
            if np.linalg.norm(e[:3])<1e-5 and np.linalg.norm(e[3:])<2.5e-5:break
            J=J*w[:,None];dq=J.T@np.linalg.solve(J@J.T+1e-5*np.eye(6),e)
            dq*=min(1.,.25/max(np.max(np.abs(dq)),1e-10))
            for alpha in (1.,.5,.25,.125):
                trial=np.clip(q+alpha*dq,self.lo,self.hi)
                if np.linalg.norm(err(self.fk(trial))*w)<np.linalg.norm(e):q=trial;break
            else:break
        return q
