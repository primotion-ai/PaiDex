"""Pre-tune FLA convolution and L2 normalization forward/backward without touching policy weights."""
import json,math,time
from pathlib import Path
import torch

def warmup_fla_convolution(model_config,training_config,device,output=None):
    settings=training_config.get("fla_conv_warmup",{})
    device=torch.device(device)
    if not settings.get("enabled",False) or device.type!="cuda" or model_config.get("tiny",False) or model_config.get("causal_conv_impl")!="fla":return None
    from fla.modules.conv import causal_conv1d
    config=json.loads((Path(model_config["local_model_path"])/"config.json").read_text())["text_config"]
    channels=2*config["linear_num_key_heads"]*config["linear_key_head_dim"]+config["linear_num_value_heads"]*config["linear_value_head_dim"]
    width=config["linear_conv_kernel_dim"];batch=int(training_config["batch_size"]);max_tokens=int(settings["max_tokens"])
    if max_tokens<1:raise ValueError("fla_conv_warmup.max_tokens must be positive")
    dtype=torch.bfloat16 if training_config.get("mixed_precision", "bf16")=="bf16" else torch.float32
    mode=settings.get('mode','full')
    if mode not in ('full','targeted','distributed_full'):raise ValueError('Unknown FLA warmup mode')
    lengths=sorted(set(int(t) for t in settings.get('token_lengths',[320,352,384])))
    if any(not 1<=t<=max_tokens for t in lengths):raise ValueError('Invalid target token length')
    conv_buckets=(range(1,math.ceil(batch*max_tokens/1024)+1) if mode!='targeted'
                  else sorted({math.ceil(batch*t/1024) for t in lengths}))
    report={"mode":mode,"target_token_lengths":lengths if mode=='targeted' else None,"batch_size":batch,"max_tokens":max_tokens,"channels":channels,"kernel_width":width,"dtype":str(dtype),"scope":"Selected common keys only when targeted; uncommon shapes compile lazily. No input truncation, padding or numerical changes.","records":[]}
    start=time.perf_counter();device_index=device.index if device.index is not None else torch.cuda.current_device()
    if mode=='distributed_full':
        import torch.distributed as dist
        if not dist.is_initialized() or dist.get_world_size()!=settings['world_size']:
            raise RuntimeError('Distributed FLA warmup requires the configured world size')
        if not settings['l2norm'] or model_config['linear_attention_impl']!='fla':
            raise RuntimeError('Distributed warmup requires FLA conv and L2')
        rank=dist.get_rank()
        heads=max(config['linear_num_key_heads'],config['linear_num_value_heads'])
        plan=bucket_plan(batch,max_tokens,heads,dist.get_world_size())
        tuners=autotuners()
        conv_buckets=[nb for kind,nb in plan[rank] if kind=='conv']
        report.update(rank=rank, jobs=plan[rank], expected_keys=2*sum(map(len, plan)), scope='All FLA conv and L2 NB keys, disjoint global rank owners')
    with torch.random.fork_rng(devices=[device_index]):
        torch.manual_seed(1234)
        for nb in conv_buckets:
            tokens=min(max_tokens,(nb*1024)//batch)
            if tokens<1 or math.ceil(batch*tokens/1024)!=nb:continue
            x=torch.randn(batch,tokens,channels,device=device,dtype=dtype,requires_grad=True)
            weight=(torch.randn(channels,width,device=device,dtype=dtype)*.01).requires_grad_()
            torch.cuda.synchronize(device);before=time.perf_counter()
            y,_=causal_conv1d(x,weight,activation="silu",backend="triton")
            torch.cuda.synchronize(device);forward_end=time.perf_counter()
            dy=torch.randn_like(y);torch.autograd.grad(y,(x,weight),dy)
            torch.cuda.synchronize(device);end=time.perf_counter()
            row={"nb":nb,"tokens":tokens,"forward_seconds":forward_end-before,"backward_seconds":end-forward_end}
            report["records"].append(row);print(json.dumps({"fla_conv_warmup":row}),flush=True)
            del x,weight,y,dy
        if settings.get("l2norm", True) and model_config.get("linear_attention_impl") == "fla":
            from fla.modules.l2norm import l2norm
            max_rows = batch*max_tokens*max(config["linear_num_key_heads"],config["linear_num_value_heads"])
            norm_dim = config["linear_key_head_dim"]
            report["l2norm_records"] = []
            norm_buckets=(range(1,math.ceil(max_rows/65536)+1) if mode!='targeted'
                          else sorted({math.ceil(batch*t*max(config['linear_num_key_heads'],config['linear_num_value_heads'])/65536) for t in lengths}))
            if mode=='distributed_full':
                norm_buckets=[nb for kind,nb in plan[rank] if kind=='l2']
            for nb in norm_buckets:
                rows = min(nb*65536, max_rows)
                x = torch.randn(rows,norm_dim,device=device,dtype=dtype,requires_grad=True)
                torch.cuda.synchronize(device);before=time.perf_counter()
                y = l2norm(x)
                torch.cuda.synchronize(device);forward_end=time.perf_counter()
                torch.autograd.grad(y,x,torch.randn_like(y))
                torch.cuda.synchronize(device);end=time.perf_counter()
                row={"nb":nb,"rows":rows,"dim":norm_dim,"forward_seconds":forward_end-before,"backward_seconds":end-forward_end}
                report["l2norm_records"].append(row);print(json.dumps({"fla_l2norm_warmup":row}),flush=True)
                del x,y
    if mode=='distributed_full':
        report['local_seconds']=time.perf_counter()-start
        report['merged_keys']=exchange(tuners,plan,rank,device)
        if rank==0:
            print(json.dumps(dict(event='all_fla_buckets_ready',buckets=sum(map(len,plan)),keys=report['merged_keys'],seconds=time.perf_counter()-start)),flush=True)
    report["total_seconds"]=time.perf_counter()-start
    # Release temporary warmup buffers before building the full policy.
    torch.cuda.empty_cache()
    if output is not None:Path(output).write_text(json.dumps(report,indent=2))
    return report

def bucket_plan(batch, limit, heads, world):
    # Interleave the sorted conv and L2 jobs, reversing every other pass.
    jobs = [('conv', i) for i in range(1, math.ceil(batch*limit/1024)+1)]
    jobs += [('l2', i) for i in range(1, math.ceil(batch*limit*heads/65536)+1)]
    plan = [[] for _ in range(world)]
    for i, job in enumerate(jobs):
        q,r = divmod(i,world)
        plan[r if q%2==0 else world-1-r].append(job)
    return plan

def autotuners():
    from fla.modules.conv.triton.kernels import causal_conv1d_fwd_kernel,causal_conv1d_bwd_kernel
    from fla.modules.l2norm import l2norm_fwd_kernel,l2norm_bwd_kernel
    result={}
    for name,kernel in [('conv_fwd',causal_conv1d_fwd_kernel),('conv_bwd',causal_conv1d_bwd_kernel),
                        ('l2_fwd',l2norm_fwd_kernel),('l2_bwd',l2norm_bwd_kernel)]:
        while not hasattr(kernel,'configs') and hasattr(kernel,'fn'):
            kernel=kernel.fn
        if not hasattr(kernel,'cache') or list(kernel.keys)!= (['D','W','NB'] if name.startswith('conv') else ['D','NB']):
            raise RuntimeError(f'Unsupported FLA/Triton cache for {name}')
        result[name]=kernel
    return result

def winners(tuners,jobs):
    result=[]
    for kind,nb in jobs:
        for direction in ['fwd','bwd']:
            name=kind+'_'+direction
            tuner=tuners[name]
            found=[(key,cfg) for key,cfg in tuner.cache.items() if key[len(tuner.keys)-1]==nb]
            if not found:
                raise RuntimeError(f'Missing autotune result for {name} NB={nb}')
            for key,cfg in found:
                result.append((name,key,cfg.all_kwargs()))
    return result

def merge_winners(tuners,plan,packets,*,audit=True):
    if audit and len(packets)!=len(plan): raise RuntimeError('Missing warmup ranks')
    seen=set()
    for jobs,packet in zip(plan,packets):
        if audit: expected={(kind+'_'+direction,nb) for kind,nb in jobs for direction in ('fwd','bwd')}
        actual=set()
        for name,key,kwargs in packet:
            tuner=tuners[name]
            if audit: actual.add((name,key[len(tuner.keys)-1]))
            if audit and (name,key) in seen: raise RuntimeError('Duplicate autotune key')
            seen.add((name,key))
            winner=next((c for c in tuner.configs if c.all_kwargs()==kwargs),None)
            if winner is None: raise RuntimeError('Incompatible Triton autotune candidates')
            tuner.cache[key]=winner
        if audit and actual!=expected:raise RuntimeError(f'Incomplete warmup {actual ^ expected}')
    return len(seen)

def exchange(tuners,plan,rank,device):
    import torch.distributed as dist
    info=(torch.cuda.get_device_name(device),torch.cuda.get_device_capability(device))
    gathered=[None]*len(plan)
    dist.all_gather_object(gathered,(info,winners(tuners,plan[rank])))
    if any(hw!=info for hw,_ in gathered):raise RuntimeError('Heterogeneous warmup GPUs')
    # Blocking gather already delivers all peer packets. No additional rank barrier.
    return merge_winners(tuners,plan,[v for _,v in gathered],audit=True)
