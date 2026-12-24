"""Full distributed training state plus portable resume metadata."""
import json
import os
from pathlib import Path
import yaml


def save_training_checkpoint(accelerator, path, progress, normalization):
    path=Path(path)
    accelerator.save_state(path,exclude_frozen_parameters=False)
    # Publish progress only after all parameter/optimizer/RNG shards finish.
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        (path/'normalization.json').write_text(Path(normalization).read_text())
        (path/'resolved_config.yaml').write_text(yaml.safe_dump(progress['configuration'],sort_keys=False))
        temporary=path/'progress.json.tmp'
        temporary.write_text(json.dumps(progress,indent=2))
        os.replace(temporary,path/'progress.json')
    accelerator.wait_for_everyone()


def load_training_checkpoint(accelerator, path):
    """Restore FSDP1 optimizer using named sharded states, including lazy Adam states.

    Accelerate 1.8 builds a restore template from optimizer.state_dict(), whose
    integer keys do not match FSDP saved parameter names under torch 2.8.
    Keep this compatibility change local to our checkpoint restore call.
    """
    # DeepSpeed/DDP states do not expose fsdp_plugin. Only FSDP1 needs
    # the optimizer compatibility shim; other backends use native restore.
    plugin = getattr(accelerator.state, "fsdp_plugin", None)
    if plugin is None or plugin.fsdp_version != 1:
        accelerator.load_state(path)
        return
    from unittest.mock import patch
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, StateDictType
    from torch.distributed.checkpoint import FileSystemReader
    from torch.distributed.checkpoint.optimizer import load_sharded_optimizer_state_dict

    def restore_optimizer(fsdp_plugin, accelerator, optimizer, model, input_dir,
                          optimizer_index=0, adapter_only=False):
        if fsdp_plugin.state_dict_type != StateDictType.SHARDED_STATE_DICT:
            raise ValueError("Local FSDP restore requires SHARDED_STATE_DICT")
        with FSDP.state_dict_type(model, fsdp_plugin.state_dict_type,
                                 fsdp_plugin.state_dict_config,
                                 fsdp_plugin.optim_state_dict_config):
            state = load_sharded_optimizer_state_dict(
                model_state_dict=model.state_dict(), optimizer_key="optimizer",
                storage_reader=FileSystemReader(str(Path(input_dir) / f"optimizer_{optimizer_index}")),
            )["optimizer"]
            optimizer.load_state_dict(FSDP.optim_state_dict_to_load(model, optimizer, state))
    with patch("accelerate.accelerator.load_fsdp_optimizer", restore_optimizer):
        accelerator.load_state(path)
