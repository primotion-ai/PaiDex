"""Incremental Qwen inference for the 64-code Joint58 action suffix."""
import torch


@torch.no_grad()
def predict_rvq_cached(policy, conditioned, anchor, seeds):
    rvq = policy.joint58_rvq
    if getattr(rvq,"parallel_pairs",False):
        return rvq.predict(policy,conditioned,anchor,seeds,use_cache=True)
    backbone = policy.backbone.model
    tokens = conditioned["input_ids"].new_empty((len(anchor), 0))
    generators = [torch.Generator(device=anchor.device).manual_seed(int(seed)) for seed in seeds]
    if len(generators) != len(anchor):
        raise ValueError("One seed per trajectory required")

    prefix = rvq.append(conditioned, tokens)
    positions = rvq.position_ids(policy.backbone, prefix)
    output = backbone(**prefix, position_ids=positions, use_cache=True, return_dict=True)
    cache = output.past_key_values
    if cache is None:
        raise RuntimeError("Qwen did not return its attention and recurrent state cache")

    for slot in range(rvq.num_tokens):
        offset = rvq.base + (slot % rvq.levels) * rvq.size
        weight = policy.backbone.lm_head.weight[offset:offset + rvq.size]
        logits = torch.nn.functional.linear(output.last_hidden_state[:, -1], weight)
        probabilities = logits.float().softmax(-1)
        code = torch.stack([
            torch.multinomial(p, 1, generator=g) for p, g in zip(probabilities, generators)
        ]) + offset
        tokens = torch.cat((tokens, code), dim=1)
        if slot < rvq.num_tokens - 1:
            full = rvq.append(conditioned, tokens)
            position = rvq.position_ids(policy.backbone, full)[:, :, -1:].contiguous()
            output = backbone.language_model(
                input_ids=code, position_ids=position, attention_mask=full["attention_mask"],
                past_key_values=cache, use_cache=True, return_dict=True,
            )
            cache = output.past_key_values
    return rvq.decode(tokens, anchor), tokens
