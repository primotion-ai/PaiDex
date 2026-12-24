"""Native Qwen3.5 model factories; smoke mode never downloads weights."""

from pathlib import Path
import inspect
import torch
from transformers import AutoConfig, Qwen3_5Config, Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5 import modeling_qwen3_5

_REFERENCE_CHUNK = inspect.unwrap(modeling_qwen3_5.torch_chunk_gated_delta_rule)
_REFERENCE_RECURRENT = inspect.unwrap(modeling_qwen3_5.torch_recurrent_gated_delta_rule)
_REFERENCE_CONV = inspect.unwrap(modeling_qwen3_5.causal_conv1d_fn)


def tiny_config():
    return Qwen3_5Config(
        text_config=dict(
            vocab_size=320,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            layer_types=["linear_attention"] * 3 + ["full_attention"],
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5,
                "mrope_section": [1, 1, 2],
            },
            pad_token_id=0,
            eos_token_id=2,
        ),
        vision_config=dict(
            depth=2,
            hidden_size=32,
            intermediate_size=64,
            num_heads=4,
            out_hidden_size=64,
            patch_size=8,
            spatial_merge_size=2,
            temporal_patch_size=2,
            num_position_embeddings=64,
        ),
        image_token_id=300,
        video_token_id=301,
        vision_start_token_id=302,
        vision_end_token_id=303,
        tie_word_embeddings=True,
    )


def build_backbone(config):
    if config.get("causal_conv_impl") == "fla":
        from fla.modules.conv import causal_conv1d
        def conv(hidden_states, weight, bias=None, activation=None, **kwargs):
            if not hidden_states.is_cuda or activation not in (None, "silu", "swish"):
                return _REFERENCE_CONV(hidden_states, weight, bias, activation, **kwargs)
            dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else weight.dtype
            x = hidden_states.to(dtype).transpose(1, 2)
            w = weight.to(dtype)
            if w.data_ptr() % 16:
                w = w.clone()
            b = None if bias is None else bias.to(dtype)
            if b is not None and b.data_ptr() % 16:
                b = b.clone()
            y, _ = causal_conv1d(x, w, bias=b, activation=activation, backend="triton")
            return y.transpose(1, 2).to(hidden_states.dtype)
        modeling_qwen3_5.causal_conv1d_fn = conv
    else:
        modeling_qwen3_5.causal_conv1d_fn = _REFERENCE_CONV
    if config.get("linear_attention_impl") == "fla":
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
        def chunk(q, *args, **kwargs):
            return (chunk_gated_delta_rule if q.is_cuda else _REFERENCE_CHUNK)(q, *args, **kwargs)
        def recurrent(q, *args, **kwargs):
            return (fused_recurrent_gated_delta_rule if q.is_cuda else _REFERENCE_RECURRENT)(q, *args, **kwargs)
        modeling_qwen3_5.torch_chunk_gated_delta_rule = chunk
        modeling_qwen3_5.torch_recurrent_gated_delta_rule = recurrent
    if config.get("tiny", False):
        modeling_qwen3_5.causal_conv1d_fn = _REFERENCE_CONV
        modeling_qwen3_5.torch_chunk_gated_delta_rule = _REFERENCE_CHUNK
        modeling_qwen3_5.torch_recurrent_gated_delta_rule = _REFERENCE_RECURRENT
        model = Qwen3_5ForConditionalGeneration(tiny_config())
        if config.get("vision_attention_impl") == "batched_sdpa":
            from .vision_attention import enable_batched_vision_attention
            enable_batched_vision_attention(model)
        return model
    path = Path(config["local_model_path"])
    if not path.is_dir():
        raise FileNotFoundError(f"Local Qwen3.5 directory missing: {path}")
    native = AutoConfig.from_pretrained(path, local_files_only=True)
    if native.model_type != "qwen3_5":
        raise ValueError("Expected native Qwen3.5 multimodal checkpoint")
    dtype = getattr(torch, config.get("dtype", "bfloat16"))
    if config.get("load_weights", True):
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            path, local_files_only=True, dtype=dtype, attn_implementation="sdpa"
        )
    else:
        model = Qwen3_5ForConditionalGeneration._from_config(
            native, dtype=dtype, attn_implementation="sdpa"
        )
    if config.get("vision_attention_impl") == "batched_sdpa":
        from .vision_attention import enable_batched_vision_attention
        enable_batched_vision_attention(model)
    if config.get("compile_backbone_norms", False):
        from .backbone_kernels import enable_compiled_backbone_norms
        enable_compiled_backbone_norms(model)
    return model
