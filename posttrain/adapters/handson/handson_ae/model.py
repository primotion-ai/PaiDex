"""Strict initialization from a complete pretraining model."""
import json
from pathlib import Path
import warnings

from accelerate import init_empty_weights
import torch

from posttrain.factory import build_policy


def model_file(checkpoint):
    path = Path(checkpoint)
    if path.is_file():
        return path
    candidate = path/'model.safetensors'
    if not candidate.is_file():
        raise FileNotFoundError(candidate)
    return candidate


def adapt_action_weights(state, previous, current):
    """Drop head input/output coordinates while preserving the learned hidden projection.

    The old 67-wide hidden layer is retained as an internal feature layer.
    It does not predict head motion; the final output has exactly 58 coordinates.
    """
    if (previous['action_dim'], previous['head_prediction']) == (current['action_dim'], current['head_prediction']):
        return state, []
    if (previous['action_dim'], previous['head_prediction'], current['action_dim'], current['head_prediction']) != (67, True, 58, False):
        raise ValueError('Only explicit pretrained hand58+head9 -> hand58 conversion is supported')
    slices = {
        'action_head.action_in.0.weight': (slice(None), slice(0,58)),
        'action_head.action_out.2.weight': (slice(0,58), slice(None)),
        'discrete_out.weight': (slice(0,58*current['bins']), slice(None)),
        'discrete_out.bias': (slice(0,58*current['bins']),),
    }
    converted, report = dict(state), []
    for key, index in slices.items():
        value = state[key]
        converted[key] = value[index].contiguous()
        report.append(dict(key=key, source_shape=list(value.shape), target_shape=list(converted[key].shape)))
    return converted, report


def load_pretrained(config):
    path = model_file(config['initial_checkpoint'])
    from safetensors.torch import load_file
    import yaml
    payload = {"module": load_file(str(path))}
    previous = {"model": yaml.safe_load(Path("pretrain/4b/config/model.yaml").read_text())}
    for key in ('horizon', 'state_dim', 'mot_width', 'mot_layers', 'action_expert'):
        if config['model'][key] != previous['model'][key]:
            raise ValueError(f'Pretraining architecture mismatch: {key}')
    # Allocate architecture only, then assign every model tensor from the
    # consolidated ZeRO-1 module. No optimizer/RNG/step state is restored.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='.*copying from a non-meta parameter.*')
        with init_empty_weights():
            model = build_policy({**config['model'], 'load_weights': False}, config['training'])
            if config['model']['action_dim'] == 58:
                hidden = config['model'].get('action_output_hidden_dim')
                if hidden != 67:
                    raise ValueError('Retain the pretrained output projection hidden width of 67')
                model.action_head.action_out = torch.nn.Sequential(
                    torch.nn.Linear(config['model']['mot_width'], hidden, bias=False),
                    torch.nn.GELU(approximate='tanh'),
                    torch.nn.Linear(hidden, 58, bias=False))
    state, mapping = adapt_action_weights(payload['module'], previous['model'], config['model'])
    result = model.load_state_dict(state, strict=True, assign=True)
    model.backbone.tie_weights()
    assert not result.missing_keys and not result.unexpected_keys
    if any(p.is_meta for p in model.parameters()):
        raise ValueError('Uninitialized meta parameters remain after checkpoint loading')
    report = dict(checkpoint=str(path),
                  model_keys=len(payload['module']), strict=True, action_mapping=mapping,
                  missing_keys=[], unexpected_keys=[],
                  action_dim=model.action_dim, state_dim=config['model']['state_dim'],
                  horizon=model.horizon, head_prediction=model.head_prediction,
                  phoenix_frozen=model.phoenix_encoder is None or not any(p.requires_grad for p in model.phoenix_encoder.parameters()),
                  optimizer_restored=False, posttrain_start_step=0)
    return model, report


def load_posttrained(directory, config):
    """Load the consolidated SFT checkpoint directly, once, without loading a base snapshot."""
    import yaml
    directory = Path(directory)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='.*copying from a non-meta parameter.*')
        with init_empty_weights():
            model = build_policy({**config['model'], 'load_weights': False}, config['training'])
            if config['model']['action_dim'] == 58:
                hidden = config['model']['action_output_hidden_dim']
                model.action_head.action_out = torch.nn.Sequential(
                    torch.nn.Linear(config['model']['mot_width'], hidden, bias=False),
                    torch.nn.GELU(approximate='tanh'),
                    torch.nn.Linear(hidden, 58, bias=False))
    from safetensors.torch import load_file
    state = load_file(str(directory/'model.safetensors'))
    result = model.load_state_dict(state, strict=True, assign=True)
    model.backbone.tie_weights()
    if any(p.is_meta for p in model.parameters()):
        raise ValueError('Uninitialized checkpoint parameters')
    return model, dict(checkpoint=str(directory), strict=True,

                       model_loads=1, missing_keys=result.missing_keys, unexpected_keys=result.unexpected_keys)
