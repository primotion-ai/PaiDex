"""Fixed-window, GT-subtask-conditioned open-loop validation for fused left-camera data."""
import bisect
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from paidex_pretrain.data.left_camera_frame import restore_camera_positions, OBSERVATION_DELTA, ABSOLUTE_CAMERA

METRIC_NAMES = ('bone_deviation_cm', 'wrist_aligned_shape_cm', 'wrist_ade_cm')
EDGES = [(0,s) for s in (1,5,9,13,17)] + [(s+i,s+i+1) for s in (1,5,9,13,17) for i in range(3)]

def metric_values(pred, gt, anchor):
    """Return [batch, 3] scores in cm, equally weighted across hands and time."""
    pred, gt, anchor = [np.asarray(x, dtype=np.float64) for x in (pred, gt, anchor)]
    if pred.shape != gt.shape or pred.ndim != 5 or pred.shape[2:] != (2,21,3) or anchor.shape != (len(pred),2,21,3):
        raise ValueError('Expected prediction/GT [B,H,2,21,3] and anchor [B,2,21,3]')
    if not all(np.isfinite(x).all() for x in (pred,gt,anchor)):
        raise ValueError('Nonfinite open-loop trajectory')
    i,j = np.asarray(EDGES).T
    ref = np.linalg.norm(anchor[:,:,i]-anchor[:,:,j],axis=-1)
    if np.any(ref <= 1e-4):
        raise ValueError('Invalid reference bone length (<= 0.1 mm)')
    bone = np.linalg.norm(pred[:,:,:,i]-pred[:,:,:,j],axis=-1)
    shape = np.linalg.norm((pred[:,:,:,1:]-pred[:,:,:,:1])-(gt[:,:,:,1:]-gt[:,:,:,:1]),axis=-1)
    wrist = np.linalg.norm(pred[:,:,:,0]-gt[:,:,:,0],axis=-1)
    return np.stack((np.abs(bone-ref[:,None]).mean((1,2,3)),shape.mean((1,2,3)),wrist.mean((1,2))),axis=-1)*100

WUJI_METRIC_UNITS = {
    'wrist_ade_cm': 'cm',
    'wrist_rotation_deg': 'deg',
    'joint_mae_deg': 'deg',
    'label_shape_cm': 'cm',
}
HEAD_FLOW_NAMES = ('hand_flow_loss','head_flow_loss','weighted_hand_loss','weighted_head_loss','total_flow_loss',
                   'hand_xyz_flow_mse','hand_rotation_flow_mse','hand_joint_flow_mse')


def wuji_metric_values(pred_normalized, label_normalized, anchor, normalizer, absolute_labels=None):
    """Physical open-loop errors, averaged over time/hands (and joints).

    All coordinates are denormalized first. T0 deltas are restored to absolute
    values; absolute actions are used directly. Shape uses
    the B-label FK, subtracting wrist translation only, never raw XYZ targets.
    """
    from paidex_pretrain.data.joint58_frame import restore_keypoints, restore_absolute, observation_anchor, six_to_rotation
    values = normalizer.decode(pred_normalized)
    labels = normalizer.decode(label_normalized)
    mode = getattr(normalizer, 'action_delta_mode', 'observation')
    if mode not in ('observation', 'absolute', 'observation_wrist_only'):
        raise ValueError('Unknown WuJi action mode')
    base = observation_anchor(anchor)
    if mode == 'observation_wrist_only':
        values=normalizer.restore(values,base)
        if absolute_labels is None:raise ValueError('Clipped wrist training labels cannot be used as physical evaluation GT; supply raw absolute labels')
        labels=np.asarray(absolute_labels)
        mode='absolute'
    pred = (restore_absolute(values, base) if mode == 'observation' else values).reshape(*values.shape[:-1], 2, 29)
    label = (restore_absolute(labels, base) if mode == 'observation' else labels).reshape(pred.shape)
    wrist = np.linalg.norm(pred[..., :3]-label[..., :3], axis=-1).mean((1,2))*100
    relative = np.swapaxes(six_to_rotation(pred[...,3:9]),-1,-2) @ six_to_rotation(label[...,3:9])
    cosine = np.clip((np.trace(relative,axis1=-2,axis2=-1)-1)/2,-1,1)
    rotation = np.rad2deg(np.arccos(cosine)).mean((1,2))
    joints = np.rad2deg(np.abs(pred[...,9:]-label[...,9:])).mean((1,2,3))
    from paidex_pretrain.data.joint58_frame import decode_absolute
    xyz = restore_keypoints(values, anchor) if mode == 'observation' else decode_absolute(anchor, values)
    label_xyz = restore_keypoints(labels, anchor) if mode == 'observation' else decode_absolute(anchor, labels)
    centered = xyz[...,1:,:]-xyz[...,:1,:]
    label_centered = label_xyz[...,1:,:]-label_xyz[...,:1,:]
    shape = np.linalg.norm(centered-label_centered,axis=-1).mean((1,2,3))*100
    scores = np.column_stack((wrist, rotation, joints, shape))
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite physical WuJi open-loop metrics')
    return scores


def window_identity(dataset,index):
    if hasattr(dataset, 'window_identity'):
        return dataset.window_identity(index)
    pos=bisect.bisect_right(dataset.ends,index)
    entry=dataset.shards[pos]
    row=int(entry['row_indices'][index-(int(dataset.ends[pos-1]) if pos else 0)])
    return entry,row

class OpenLoopValidation:
    def __init__(self,dataset,collator,accelerator,manifest,output,config):
        from paidex_pretrain.data.fused_left_camera_dataset import FusedLeftCameraDataset
        from paidex_pretrain.data.joint58_dataset import Joint58Dataset
        self.is_wuji = isinstance(dataset, Joint58Dataset)
        self.head_prediction = getattr(dataset,'head_prediction',False)
        self.metric_names = tuple(WUJI_METRIC_UNITS) if self.is_wuji else METRIC_NAMES
        self.metric_units = dict(WUJI_METRIC_UNITS) if self.is_wuji else 'cm'
        if self.head_prediction:
            from paidex_pretrain.models.head_prediction import HEAD_METRIC_NAMES
            self.metric_names += HEAD_METRIC_NAMES + HEAD_FLOW_NAMES
            self.metric_units.update(head_pose_mse='normalized squared',head_translation_ade_cm='cm',head_translation_fde_cm='cm',
                                     head_rotation_mean_deg='deg',head_rotation_final_deg='deg',head_rotation_degenerate_fraction='fraction')
            self.metric_units.update({name:'normalized velocity squared' for name in HEAD_FLOW_NAMES})
        if not self.is_wuji and (not isinstance(dataset,FusedLeftCameraDataset) or not dataset.is_camera):
            raise ValueError('Open-loop validation currently supports fused left-camera representation only')
        self.dataset,self.collator,self.accelerator=dataset,collator,accelerator
        self.seed=int(config.get('seed',42));self.steps=int(config.get('flow_steps',10));self.batch_size=int(config.get('batch_size',4));count=int(config.get('windows',100))
        if count != 100 or len(dataset)<count or self.steps<1 or self.batch_size<1:
            raise ValueError('Require exactly 100 validation windows, positive flow_steps and batch_size')
        self.indices=sorted(np.random.default_rng(self.seed).choice(len(dataset),size=count,replace=False).tolist())
        self.identities=[]
        for index in self.indices:
            e,row=window_identity(dataset,index);self.identities.append({'index':index,'shard':e['shard'],'row':row})
        manifest=Path(manifest)
        self.provenance={'protocol':'fixed_left_camera_open_loop_v1','windows':count,'hands':count*2,'seed':self.seed,'flow_steps':self.steps,'condition':'reference current subtask when available; no future inputs','gt':'raw gt_left_camera, never reconstructed from clipped training action','units':'cm','selection':self.identities,'manifest_sha256':hashlib.sha256((manifest/'val.jsonl').read_bytes()).hexdigest(),'normalization_sha256':hashlib.sha256((manifest/'normalization.json').read_bytes()).hexdigest()}
        if self.is_wuji:
            self.provenance.update(protocol='wuji_B_open_loop_physical_v3_'+dataset.action_delta_mode, label_source=dataset.config.get('label_source', 'stored_B'),
                gt='stored absolute B labels; B FK for wrist-centered shape; no raw XYZ scores',
                units=WUJI_METRIC_UNITS, representation=dataset.representation)
        if getattr(dataset,'head_config',{}).get('enabled') and not self.head_prediction:
            self.provenance.update(condition='reference current subtask and known future camera trajectory',
                                   head_conditioned=True, head_tokens=1)
        if self.head_prediction:
            self.provenance.update(protocol='joint67_hand_head_prediction_v1',
                                   condition='reference current subtask; head generated from noise without future head condition',
                                   head_conditioned=False,head_prediction=True,action_dim=67,
                                   units=self.metric_units,head_translation_scale=.03,head_rotation_scale=.1)
        signature=json.dumps(self.provenance,sort_keys=True).encode();self.selection_sha256=hashlib.sha256(signature).hexdigest()
        self.provenance['selection_sha256']=self.selection_sha256
        if accelerator.is_main_process:
            path=Path(output)/'open_loop_validation_windows.json'
            if path.exists() and json.loads(path.read_text())!=self.provenance:
                raise ValueError('Fixed open-loop validation protocol or selected windows changed')
            path.write_text(json.dumps(self.provenance,indent=2)+'\n')

    @torch.no_grad()
    def evaluate(self,model):
        a=self.accelerator;policy=a.unwrap_model(model)
        if hasattr(model,'zero_optimization_stage') and model.zero_optimization_stage()!=1:
            raise ValueError('Open-loop validation requires unpartitioned model weights (ZeRO-1)')
        use_state=getattr(policy,'use_state',True)
        training=policy.training;policy.eval();started=time.perf_counter();packet=np.zeros(len(self.metric_names)+1,dtype=np.float64);error=None
        device=a.device;devices=[device.index if device.index is not None else torch.cuda.current_device()] if device.type=='cuda' else []
        try:
            with torch.random.fork_rng(devices=devices),torch.inference_mode():
                selected=self.identities[a.process_index::a.num_processes]
                for start in range(0,len(selected),self.batch_size):
                    ids=selected[start:start+self.batch_size];fields=[];anchors=[];targets=[];seeds=[];label_normalized=[]
                    for identity in ids:
                        sample=self.dataset[identity['index']]
                        entry,row=window_identity(self.dataset,identity['index'])
                        if self.is_wuji:
                            anchors.append(np.asarray(sample['anchor_camera']).reshape(2,21,3))
                            label_normalized.append(sample['action'].numpy())
                        else:
                            archive=self.dataset.actions[entry['gt_path']]
                            anchors.append(np.array(archive['state_left_camera'][row],dtype=np.float64,copy=True))
                            targets.append(np.array(archive['gt_left_camera'][row],dtype=np.float64,copy=True))
                        fields.append({k:sample[k] for k in ('instruction','subtask','images','state','package','timestamp','head_motion','head_time','phoenix_pixels','rvq_absolute','rvq_anchor','rvq_hand_mask') if k in sample})
                        seeds.append(self.seed+int(hashlib.sha256(f"{identity['shard']}:{row}".encode()).hexdigest()[:8],16))
                    conditioned={k:v.to(device) for k,v in dict(self.collator.encode(fields,'conditioned')).items()}
                    state=torch.stack([f['state'] for f in fields]).to(device) if use_state else None
                    head_inputs = ()
                    if getattr(policy,'head_motion_conditioning',False):
                        head_inputs = tuple(torch.stack([f[k] for f in fields]).to(device)
                                            for k in ('head_motion','head_time'))
                    dtype=torch.bfloat16 if device.type=='cuda' and a.mixed_precision=='bf16' else torch.float32
                    x=torch.stack([torch.randn(policy.horizon,policy.action_dim,device=device,dtype=dtype,generator=torch.Generator(device=device).manual_seed(seed)) for seed in seeds]);mask=torch.ones_like(x,dtype=torch.bool)
                    with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda' and a.mixed_precision=='bf16'):
                        if self.head_prediction:
                            # Evaluate flow losses on the same unique held-out windows, without
                            # distributed sampler padding/duplication. This supervised forward is
                            # separate from the open-loop integration below, which starts at noise.
                            torch.manual_seed(seeds[0])
                            if device.type=='cuda':torch.cuda.manual_seed(seeds[0])
                            labels_tensor=torch.as_tensor(np.stack(label_normalized),device=device)
                            fm=policy(prefix={},conditioned=conditioned,text={},
                                      text_labels=torch.full_like(conditioned['input_ids'],-100),
                                      action=labels_tensor,action_mask=torch.ones_like(labels_tensor,dtype=torch.bool),state=state,
                                      **({k:torch.stack([f[k] for f in fields]).to(device) for k in ('rvq_absolute','rvq_anchor','rvq_hand_mask')} if policy.joint58_rvq is not None else {}))
                            g=fm['action_group_mse_unweighted']
                            hand=sum(g[k] for k in ('xyz','rotation','joint'))/3
                            flow_scores=torch.stack((hand,g['head'],.9*hand,.1*g['head'],fm['losses']['action'],
                                                     g['xyz'],g['rotation'],g['joint'])).float().cpu().numpy()
                        conditioned=policy.add_vlm_state(conditioned,state)
                        _,memories=policy.encode_prefix(conditioned);prefix_mask=policy.action_prefix_mask(conditioned)
                        for step in range(self.steps):
                            t=torch.full((len(ids),),step/self.steps,device=device,dtype=x.dtype)
                            x=x+policy.action_head(x,state,t,memories,prefix_mask,mask,*head_inputs)/self.steps
                    anchor=np.stack(anchors)
                    if self.is_wuji:
                        prediction=x.float().cpu().numpy();labels=np.stack(label_normalized)
                        scores=wuji_metric_values(prediction[...,:58] if self.head_prediction else prediction,
                                                 labels[...,:58] if self.head_prediction else labels,
                                                 anchor, self.dataset.normalizer,
                                                 absolute_labels=np.stack([f['rvq_absolute'].cpu().numpy() for f in fields]) if getattr(self.dataset.normalizer,'action_delta_mode',None)=='observation_wrist_only' else None)
                        if self.head_prediction:
                            from paidex_pretrain.models.head_prediction import HEAD_METRIC_NAMES,head_pose_metrics
                            hm=head_pose_metrics(torch.from_numpy(prediction[...,58:]),torch.from_numpy(labels[...,58:]), normalizer=getattr(self.dataset,"head_normalizer",None))
                            scores=np.column_stack([scores]+[hm[k].numpy() for k in HEAD_METRIC_NAMES]
                                                   +[np.full(len(ids),v) for v in flow_scores])
                    else:
                        gt=np.stack(targets)
                        delta=self.dataset.normalizer.decode(x.float().cpu().numpy())
                        pred=restore_camera_positions(delta,anchor.reshape(len(ids),126),getattr(self.dataset,'action_delta_mode',OBSERVATION_DELTA)).reshape(len(ids),policy.horizon,2,21,3)
                        scores=metric_values(pred,gt,anchor)
                    packet[:-1]+=scores.sum(0);packet[-1]+=len(ids)
        except Exception as exc:
            error=exc
        finally:
            policy.train(training)
        failure=a.reduce(torch.tensor([int(error is not None)],device=device),reduction='sum').item()
        if failure:
            raise RuntimeError(f'Open-loop validation failed on {int(failure)} ranks; local error: {error}') from error
        total=a.reduce(torch.tensor(packet,device=device,dtype=torch.float64),reduction='sum').cpu().numpy()
        if int(total[-1])!=100:raise RuntimeError(f'Expected 100 unique windows, got {total[-1]}')
        elapsed=a.gather(torch.tensor([time.perf_counter()-started],device=device)).max().item()
        mode = getattr(self.dataset,'action_delta_mode',OBSERVATION_DELTA)
        anchor_usage = ('GT current pose for B skeleton calibration only; absolute prediction needs no anchor addition'
                        if self.is_wuji and mode == 'absolute' else
                        'GT current pose for reference bone lengths only; absolute prediction needs no anchor addition'
                        if mode == ABSOLUTE_CAMERA else
                        'GT current pose for delta decoding and reference bone lengths only')
        condition = ('reference_current_subtask_and_known_future_head'
                     if getattr(policy,'head_motion_conditioning',False) else 'reference_current_subtask')
        return {**dict(zip(self.metric_names,(total[:-1]/total[-1]).tolist())),'windows':100,'hand_windows':200,'flow_steps':self.steps,'seconds':elapsed,'selection_sha256':self.selection_sha256,'condition':condition,'state_conditioned':use_state,'action_delta_mode':mode,'anchor_usage':anchor_usage,'units':self.metric_units,
                **({'head_conditioned':False,'head_pose_metric_mode':'open_loop_from_noise'} if self.head_prediction else {})}
