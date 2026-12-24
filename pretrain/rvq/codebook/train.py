"""Train the upstream encoder/RVQ/decoder on absolute bimanual Joint58 trajectories."""
import argparse,json,math,os,random,time,queue,threading
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from xtokenizer.model.tokenizer import InferenceTokenizerModel
from codebook.data import Stream
from codebook.common import ARCH, REPRESENTATION, config, sha
from codebook.evaluation import METRICS, per_hand_errors
from codebook.representation import representation, transform
from codebook.normalization import encode as norm_encode, decode as norm_decode


from codebook.split_model import SplitTokenizer as HandTokenizer, LOSS_VERSION, PARTS

def save_json(path,x):
    p=path.with_suffix('.tmp');p.write_text(json.dumps(x,indent=2,allow_nan=False));p.replace(path)

def main():
    global ARCH, REPRESENTATION
    mode = config().get("action_mode", "absolute")
    if mode != "relative_wrist_t0": raise ValueError("Expected relative wrists and absolute joints")
    ARCH = dict(ARCH, action_mode=mode, token_layout="time_part_level", num_code_tokens=128, temporal_alignment="consecutive_group_contextual_mean")
    REPRESENTATION = representation(mode)
    ap=argparse.ArgumentParser();ap.add_argument('--out',default=config()['codec_output']);ap.add_argument('--steps',type=int,required=True);ap.add_argument('--batch',type=int,required=True);ap.add_argument('--preflight',action='store_true');ap.add_argument('--resume');ap.add_argument('--validation-file',default='validation.npz');ap.add_argument('--validation-source',default='egodex');ap.add_argument('--evaluate-on-resume',action='store_true');ap.add_argument('--checkpoint-every',type=int);ap.add_argument('--warmup',type=int,default=0);args=ap.parse_args()
    if args.checkpoint_every is None: args.checkpoint_every=args.steps
    if not 0<=args.warmup<args.steps: raise ValueError('Invalid warmup')
    if config().get("normalization_pending"): raise ValueError("Run fit_normalization before preparation/training")
    recipe=config()
    if not args.preflight and not recipe['formal_launch_enabled']:
        raise RuntimeError('This recipe is configured for preflight only')
    if not args.preflight and not args.resume and Path(args.out, 'latest.pt').exists():
        raise RuntimeError('Refuse to overwrite an existing training run')
    prep=json.loads(Path(args.out, 'PREP_STATUS.json').read_text())
    assert prep['phase']=='complete'
    assert prep['input_sha256']==recipe['input_sha256'], 'Preparation belongs to a different data recipe'
    if args.steps < 1 or args.batch < 1 or args.checkpoint_every < 1: raise ValueError('Positive steps/batch/checkpoint interval required')
    if args.resume:
        resume_plan=Path(args.out,'PLAN.json')
        if not resume_plan.exists(): resume_plan=Path(args.resume).resolve().parent/'PLAN.json'
        old=json.loads(resume_plan.read_text())
        if old['steps'] != args.steps: raise ValueError('Resume must preserve the original schedule horizon')
    for path,digest in recipe['input_sha256'].items():
        assert sha(path)==digest, ('Changed recipe input',path)
    rank=int(os.environ.get('RANK',0));world=int(os.environ.get('WORLD_SIZE',1));local=int(os.environ.get('LOCAL_RANK',0))
    torch.cuda.set_device(local);device=torch.device('cuda',local)
    if world>1:dist.init_process_group('nccl')
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=True
    torch.manual_seed(0x1352952);np.random.seed(0x1352952);random.seed(0x1352952)
    out=Path(args.out);norm=dict(np.load(out/'normalization.npz'))
    norm={k:torch.tensor(v,device=device) for k,v in norm.items()}
    model=HandTokenizer(ARCH).to(device)
    # Match upstream RVQ with training-safe distributed codebook updates.
    for layer in model.codebooks():
        layer._codebook.use_ddp=world>1
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,betas=(.9,.95),weight_decay=.01)
    start_step=0;resume_lr=None;lr_start_step=0
    if args.resume:
        checkpoint=torch.load(args.resume,map_location='cpu',weights_only=True,mmap=True)
        assert checkpoint['architecture']==ARCH
        assert checkpoint.get('loss_version') == LOSS_VERSION, 'Refuse cross-objective resume'
        assert checkpoint['representation']==REPRESENTATION
        assert checkpoint['normalization_sha256']==sha(out/'normalization.json')
        model.load_state_dict(checkpoint['model'],strict=True)
        optimizer.load_state_dict(checkpoint['optimizer'])
        start_step=int(checkpoint['step']);resume_lr=optimizer.param_groups[0]['lr']
        assert start_step<args.steps
        lr_start_step=start_step
        if (out/'PLAN.json').exists():
            old_plan=json.loads((out/'PLAN.json').read_text())
            if old_plan.get('steps')==args.steps and old_plan.get('resume_lr') is not None:
                lr_start_step=old_plan.get('lr_start_step',old_plan['start_step']);resume_lr=old_plan['resume_lr']
        torch.manual_seed(0x1352952+start_step+rank)
        if rank==0:print(json.dumps(dict(resumed_from=args.resume,start_step=start_step,resume_lr=resume_lr)),flush=True)
        del checkpoint
        # Preserve original global-step cosine schedule. New rank seeds restart
        # the sampler because batch size changed; this is not exact cursor resume.
        resume_lr=None;lr_start_step=0
    if world>1:model=DDP(model,device_ids=[local],broadcast_buffers=False)
    bare=model.module if world>1 else model
    # Threaded prefetch avoids large shared-memory allocations.
    loader=DataLoader(Stream(out,rank=rank,seed=0x1352952+start_step),batch_size=args.batch,num_workers=0)
    batches=queue.Queue(maxsize=2)
    def feed():
        try:
            for batch in loader:batches.put(batch)
        except BaseException as exc:batches.put(exc)
    threading.Thread(target=feed,daemon=True).start()
    def inputs(b):
        d=b['action'].to(device,non_blocking=True).float();a=b['state'].to(device,non_blocking=True).float()
        m=b['mask'].to(device,non_blocking=True).bool();cm=m.repeat_interleave(29,-1)
        target=transform(d,a,mode)
        x=norm_encode(target,norm,'action').masked_fill(~cm,0)
        a=norm_encode(a,norm,'state')
        return x,a,cm,d,m
    val=dict(np.load(out/args.validation_file));eval_sources=recipe['validation_sources'];n_sources=len(eval_sources)
    @torch.no_grad()
    def evaluate():
        bare.eval()
        sums=torch.zeros(n_sources,2,len(METRICS),device=device,dtype=torch.float64)
        counts=torch.zeros(n_sources,2,device=device,dtype=torch.float64)
        hist=torch.zeros(16,2048,device=device)
        for start in range(rank*args.batch,len(val['action']),world*args.batch):
            b={k:torch.from_numpy(v[start:start+args.batch]) for k,v in val.items()}
            x,a,cm,d,m=inputs(b)
            with torch.autocast('cuda',dtype=torch.bfloat16):y,idx,_,_=bare(x,a,cm)
            rec=transform(norm_decode(y.float(),norm),b['state'].to(device).float(),mode,inverse=True)
            errors=per_hand_errors(rec.cpu().numpy(),d.cpu().numpy(),b['anchor_camera'].numpy(),m.cpu().numpy())
            err=torch.from_numpy(errors).to(device)
            src=b['source'].to(device)
            for si in range(n_sources):
                valid=m & (src==si)[:,None,None]
                for hand in range(2):
                    selected=err[:,:,hand][valid[:,:,hand]]
                    if not torch.isfinite(selected).all():raise RuntimeError('Nonfinite FK metrics')
                    sums[si,hand]+=selected.sum(0);counts[si,hand]+=len(selected)
            for q in range(16):hist[q]+=torch.bincount(idx[:,:,q][m[:,:,q//8].reshape(len(m),32//ARCH['compression_ratio'],ARCH['compression_ratio']).any(-1)].flatten(),minlength=2048)
        if world>1:
            for value in (sums,counts,hist):dist.all_reduce(value)
        if not (counts>0).all():raise RuntimeError('Empty validation hand/domain')
        prob=hist/hist.sum(-1,keepdim=True).clamp_min(1)
        values=sums/counts[...,None]
        overall=sums.sum((0,1))/counts.sum()
        result=dict(metrics=dict(zip(METRICS,overall.tolist())),
            per_source={name:{side:dict(zip(METRICS,values[i,j].tolist())) for j,side in enumerate(('left','right'))} for i,name in enumerate(eval_sources)},
            valid_hand_frames=counts.tolist(),codes_used=(hist>0).sum(-1).tolist(),
            perplexity=torch.exp(-(prob*prob.clamp_min(1e-12).log()).sum(-1)).tolist(),
            codebook_order=[f'{name}_{q+1}' for name,_,_,_ in PARTS for q in range(4)],validation_chunks=len(val['action']),target='direct absolute58 joint/position/rotation errors; no FK',metric_version='split29_direct_v1',fk_used=False)
        bare.train();return result
    started=time.time();steps=2 if args.preflight else args.steps
    if rank==0:
        save_json(out/('PREFLIGHT_CONFIG.json' if args.preflight else 'PLAN.json'),dict(architecture=ARCH,steps=steps,batch_per_gpu=args.batch,world_size=world,gpus=os.environ.get('CUDA_VISIBLE_DEVICES'),parameters=sum(p.numel() for p in bare.parameters()),initialization='four independent 9D/20D wrist/finger encoder/RVQ/decoder',loss_version=LOSS_VERSION,loss='sum_hands((position_mse+rotation6d_mse+joint_mse)/3 + 0.25 mean(wrist_commit,finger_commit)); each group masked mean; normalized configured targets; clip per part',semantic_auxiliary_heads=False,data=prep['windows'],seed=0x1352952,lr=1e-4,checkpoint_every=args.checkpoint_every,resumed_from=args.resume,start_step=start_step,resume_lr=resume_lr,lr_start_step=lr_start_step,validation_source=args.validation_source,validation_file=args.validation_file,sampling_restart='new deterministic seed at resume; no exact data cursor',lr_schedule='global-step warmup cosine; sampler restarts on resume'))
    if args.evaluate_on_resume:
        result=evaluate();result['step']=start_step
        if rank==0:
            save_json(out/'EVALUATION.json',result)
            with (out/'eval_history.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
            print(json.dumps(dict(resume_evaluation=result)),flush=True)
    for step in range(start_step+1,steps+1):
        b=batches.get()
        if isinstance(b,BaseException):raise b
        x,a,cm,d,m=inputs(b)
        lr=1e-4*min(step/max(args.warmup,1),1)*(.1+.9*.5*(1+math.cos(math.pi*step/args.steps)))
        if resume_lr is not None:
            lr=1e-5+(resume_lr-1e-5)*.5*(1+math.cos(math.pi*(step-lr_start_step)/(args.steps-lr_start_step)))
        for g in optimizer.param_groups:g['lr']=lr
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):y,idx,mse,commit= model(x,a,cm);loss=mse+.25*commit
        if not torch.isfinite(loss):raise RuntimeError('Non-finite loss')
        loss.backward();gn=torch.stack([torch.nn.utils.clip_grad_norm_(hand.parameters(),1,error_if_nonfinite=True) for hand in bare.parts]).max()
        if args.preflight:
            for name,mod in [(f'{side}.{name}',getattr(hand,name)) for side,hand in enumerate(bare.parts) for name in ('encoder','decoder')]:
                assert any(p.grad is not None and p.grad.abs().sum()>0 for p in mod.parameters()),name
        optimizer.step()
        if step%10==0 or step==1 or args.preflight:
            metrics=torch.tensor([float(loss),float(mse),float(commit),float(gn),*[float(v) for v in bare.last_group_mses]],device=device)
            if world>1:dist.all_reduce(metrics);metrics/=world
            if rank==0:
                record=dict(step=step,batch_per_gpu=args.batch,global_batch=args.batch*world,loss=float(metrics[0]),mse=float(metrics[1]),commitment=float(metrics[2]),grad_norm=float(metrics[3]),position_mse=float(metrics[4]),rotation6d_mse=float(metrics[5]),joint_mse=float(metrics[6]),loss_version=LOSS_VERSION,lr=lr,elapsed_s=time.time()-started,tokens_shape=list(idx.shape),time=time.time(),pid=os.getpid())
                print(json.dumps(record),flush=True)
                with (out/('preflight_metrics.jsonl' if args.preflight else 'metrics.jsonl')).open('a') as f:f.write(json.dumps(record)+'\n')
                save_json(out/'STATUS.json',dict(status='preflight' if args.preflight else 'running',**record))
        if args.preflight and step==steps:
            assert idx.shape==(args.batch,8,16)
            assert int(idx.min())>=0 and int(idx.max())<2048
            codebook_diff=0.0
            if world>1:
                for layer in bare.codebooks():
                    local_code=layer._codebook.embed.detach()
                    reference=local_code.clone();dist.broadcast(reference,src=0)
                    discrepancy=(local_code-reference).abs().max();dist.all_reduce(discrepancy,op=dist.ReduceOp.MAX)
                    codebook_diff=max(codebook_diff,float(discrepancy))
                assert codebook_diff<1e-6,codebook_diff
            bare.eval()
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                y,ids,_,_=bare(x,a,cm)
                reconstructed=bare.decode(ids,a)
            difference=float((y-reconstructed).abs().max());assert difference<.02,difference
            result=evaluate();result.update(roundtrip_max_error=difference,codebook_rank_difference=codebook_diff,gradients_verified=True,indices_shape=list(ids.shape),world_size=world)
            if rank==0:
                save_json(out/'PREFLIGHT.json',result)
                torch.save(dict(loss_version=LOSS_VERSION,representation=REPRESENTATION,normalization_sha256=sha(out/'normalization.json'),architecture=ARCH,model=bare.state_dict(),normalization={k:v.cpu() for k,v in norm.items()},step=step),out/'preflight_tokenizer.pt')
        if not args.preflight and (step%args.checkpoint_every==0 or step==steps):
            result=evaluate();result['step']=step
            if rank==0:
                save_json(out/'EVALUATION.json',result)
                with (out/'eval_history.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
                payload=dict(loss_version=LOSS_VERSION,representation=REPRESENTATION,normalization_sha256=sha(out/'normalization.json'),architecture=ARCH,model=bare.state_dict(),optimizer=optimizer.state_dict(),step=step,normalization={k:v.cpu() for k,v in norm.items()},evaluation=result,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all())
                p=out/'latest.tmp';torch.save(payload,p);p.replace(out/'latest.pt')
                numbered=out/f'checkpoint_{step:06d}.pt'
                if numbered.exists():numbered.unlink()
                os.link(out/'latest.pt',numbered)
                if step==steps:
                    torch.save(dict(loss_version=LOSS_VERSION,representation=REPRESENTATION,normalization_sha256=sha(out/'normalization.json'),architecture=ARCH,model=bare.state_dict(),normalization={k:v.cpu() for k,v in norm.items()},step=step),out/'joint58_tokenizer.pt')
                    save_json(out/'COMPLETE.json',dict(status='complete',step=step,evaluation=result,elapsed_s=time.time()-started))
            if world>1:dist.barrier()
    if world>1:dist.destroy_process_group()

if __name__=='__main__':main()
