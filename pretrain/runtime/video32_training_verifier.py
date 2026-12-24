"""Verification-only gradient, identity, freezing and checkpoint roundtrip audit."""
from pathlib import Path
import hashlib,json,time
import torch
from accelerate.utils import gather_object
from paidex_pretrain.training.checkpointing import load_training_checkpoint

def module_hash(module):
    h=hashlib.sha256()
    for name,v in module.state_dict().items():
        h.update(name.encode());h.update(v.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

class TrainingVerifier:
    def __init__(self,accelerator,model,config):
        self.a=accelerator;self.model=model;self.raw=accelerator.unwrap_model(model);self.selected={};self.gradients={};self.indices=[];self.batch_shapes=[];self.started=time.time();self.config=config
        named=dict(self.raw.named_parameters())
        filters={'qwen_vision':lambda n:n.endswith('visual.patch_embed.proj.weight'),
                 'qwen_language':lambda n:'language_model.layers.0.' in n,
                 'action_expert':lambda n:n.startswith('action_head.layers.0.'),
                 'merger':lambda n:n.endswith('visual.merger.linear_fc1.weight')}
        for group,predicate in filters.items():
            choices=[(n,p) for n,p in named.items() if p.requires_grad and p.ndim>=2 and predicate(n)]
            if not choices:raise RuntimeError('No auditable parameter for '+group)
            name,param=choices[0];self.selected[group]=(name,param,param.detach().cpu().clone())
            def hook(gradient,group=group):
                finite=bool(torch.isfinite(gradient).all());norm=float(gradient.float().norm());self.gradients.setdefault(group,[]).append({'finite':finite,'norm':norm})
                if not finite:raise FloatingPointError('Nonfinite '+group+' gradient')
                return gradient
            param.register_hook(hook)
        self.encoder_hash=module_hash(self.raw.phoenix_encoder)
        assert all(not p.requires_grad for p in self.raw.phoenix_encoder.parameters())
    def batch(self,batch):
        ids=batch.pop('_sample_indices');self.indices.extend(ids.detach().cpu().tolist())
        bs=self.config['batch_size']
        assert bs==len(ids)
        assert tuple(batch['action'].shape)==(bs,32,67) and tuple(batch['state'].shape)==(bs,58)
        assert 'head_motion' not in batch and 'head_time' not in batch
        x=batch['conditioned'];assert x['phoenix_pixels'].shape==(bs,3,448,448)
        count=((x['input_ids']==self.raw.backbone.config.image_token_id)&x['attention_mask'].bool()).sum(-1)
        assert bool((count==196).all())
        self.last_batch=batch;self.batch_shapes.append({'action':list(batch['action'].shape),'state':list(batch['state'].shape),'tokens':int(x['input_ids'].shape[1])})
    def finish(self,checkpoint):
        a=self.a;raw=self.raw
        assert module_hash(raw.phoenix_encoder)==self.encoder_hash
        assert all(not p.requires_grad and p.grad is None for p in raw.phoenix_encoder.parameters())
        assert not raw.phoenix_encoder.training
        changed={k:not torch.equal(p.detach().cpu(),initial) for k,(_,p,initial) in self.selected.items()}
        assert all(changed.values()),changed
        assert all(any(row['norm']>0 for row in self.gradients[k]) for k in self.selected)
        assert len(self.indices)==len(set(self.indices))
        all_ids=gather_object(self.indices);assert len(all_ids)==len(set(all_ids))
        saved={n:p.detach().cpu().clone() for n,p,_ in self.selected.values()}
        raw.eval()
        def probe():
            with torch.random.fork_rng(devices=[a.device.index]),torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                torch.manual_seed(781);torch.cuda.manual_seed(781)
                value=raw(**self.last_batch)['loss'].detach().float().cpu()
                assert torch.isfinite(value);return value
        before=probe()
        # Prove the saved checkpoint restores trainable AND frozen parameters.
        with torch.no_grad():
            for _,p,_ in self.selected.values():p.view(-1)[0].add_(1)
            next(raw.phoenix_encoder.parameters()).view(-1)[0].add_(1)
        load_training_checkpoint(a,checkpoint)
        for n,p,_ in self.selected.values():assert torch.equal(p.detach().cpu(),saved[n]),n
        assert module_hash(raw.phoenix_encoder)==self.encoder_hash
        after=probe();assert torch.equal(before,after),(before,after)
        result={'passed':True,'rank':a.process_index,'optimizer_updates':len(self.batch_shapes),'samples':len(self.indices),'global_unique_samples':len(all_ids),'batch_shapes':self.batch_shapes,'sample_indices':self.indices,'selected_parameters':{k:v[0] for k,v in self.selected.items()},'parameter_updates':changed,'gradient_checks':self.gradients,'frozen_encoder_sha256':self.encoder_hash,'frozen_encoder_unchanged':True,'checkpoint_load_restored_trainable_and_frozen_parameters':True,'checkpoint_probe_loss_before':float(before),'checkpoint_probe_loss_after':float(after),'checkpoint':str(checkpoint),'elapsed_seconds':time.time()-self.started}
        output=Path(self.config['verification_output']);output.mkdir(parents=True,exist_ok=True);(output/f'rank{a.process_index}.json').write_text(json.dumps(result,indent=2));print('VIDEO32 TRAINING VERIFICATION PASSED',json.dumps({k:v for k,v in result.items() if k not in ('gradient_checks','sample_indices','batch_shapes')}),flush=True)
