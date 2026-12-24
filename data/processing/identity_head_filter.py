"""Detect suspect identity-pose runs on native frames, before image work."""
import numpy as np

def identity_head_runs(poses, valid, frame_indices, timestamps, fps, tolerance=1e-8, minimum_frames=33):
 p=np.asarray(poses,dtype=float);v=np.asarray(valid,dtype=bool);f=np.asarray(frame_indices);t=np.asarray(timestamps,dtype=float)
 assert p.shape==(len(t),7) and len(v)==len(f)==len(t) and fps>0
 mask=v & np.isfinite(p).all(1) & (np.abs(p[:,:3]).max(1)<=tolerance) & (np.abs(p[:,3:6]).max(1)<=tolerance) & (np.abs(np.abs(p[:,6])-1)<=tolerance)
 continuous=(np.diff(f)==1)&np.isfinite(np.diff(t))&(np.diff(t)>0)&(np.abs(np.diff(t)-1/fps)<=.25/fps)
 runs=[];start=None
 for i,good in enumerate(mask):
  if start is not None and (not good or (i>0 and not continuous[i-1])):
   if i-start>=minimum_frames:runs.append((start,i))
   start=None
  if good and start is None:start=i
 if start is not None and len(t)-start>=minimum_frames:runs.append((start,len(t)))
 return runs

def intersecting_runs(anchor, targets, runs):
 lo=int(anchor);hi=int(np.max(targets))+1
 return [(a,b) for a,b in runs if a<hi and b>lo]
