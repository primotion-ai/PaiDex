"""Condition on one projected current state immediately after the RGB/text prefix."""
from types import MethodType
import torch

def append_state(self, inputs, state):
    x = dict(inputs)
    current = x.pop('current_state')
    n = len(state)
    assert current.shape == (n, 1, 62) and torch.equal(state, current[:, 0])
    x['_vlm_state_values'] = current
    for key, value in [('input_ids', self.sft_state_token), ('attention_mask', 1), ('mm_token_type_ids', 0)]:
        z = x[key]
        x[key] = torch.cat((z, z.new_full((n, 1), value)), 1)
    return x

def prepare(self, inputs):
    x = dict(inputs)
    state = x.pop('_vlm_state_values')
    ids = x['input_ids']
    tokens = self.backbone.get_input_embeddings()(ids[:, :-1])
    projected = self.vlm_state_projector(state.to(self.vlm_state_projector[0].weight.dtype))
    if self._audit_state_tokens and self.training and torch.is_grad_enabled():
        assert ids[:, -1].eq(self.sft_state_token).all() and not ids[:, :-1].eq(self.sft_state_token).any()
        def collect(grad):
            self._state_token_grad = grad.detach().float().square().sum((0, 2)).sqrt()
        projected.register_hook(collect)
        self._audit_state_tokens = False
    x['inputs_embeds'] = torch.cat((tokens, projected.to(tokens.dtype)), 1)
    return x

def install_current(net):
    net.add_vlm_state = MethodType(append_state, net)
    net.prepare_vlm_inputs = MethodType(prepare, net)
    net._audit_state_tokens = False
    return net
