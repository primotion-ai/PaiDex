"""One contextualized feature and one quantized latent per input frame."""
from torch import nn
from xtokenizer.model.encoder import Encoder
from xtokenizer.model.decoder import Decoder
from xtokenizer.model.rvq import ResidualVectorQuantizer

class FrameEncoder(Encoder):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for name in ('latent_queries', 'query_pos_encoding', 'cross_attn', 'cross_norm'):
            delattr(self, name)

    def forward(self, x, padding_mask=None, obs_state=None, robot_type_id=None):
        x = self.input_proj(x)
        if robot_type_id is not None: x = x + self.robot_type_embedding(robot_type_id)[:, None]
        x = self.input_pos_encoding(x)
        x = self.self_attention(x, src_key_padding_mask=None if padding_mask is None else ~padding_mask)
        if obs_state is not None:
            obs = self.obs_proj(obs_state)
            update, _ = self.obs_cross_attn(x, obs, obs, need_weights=False)
            x = self.obs_norm(x + update)
        # No temporal query pooling: index t remains frame t.
        return self.ffn_norm(x + self.ffn(x))

class FrameDecoder(Decoder):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for name in ('position_queries', 'pos_encoding', 'cross_attn', 'cross_norm'):
            delattr(self, name)

    def forward(self, latents, target_length=None, dof_mask=None, obs_state=None, robot_type_id=None):
        if target_length is not None and target_length != latents.shape[1]:
            raise ValueError('Frame-aligned decoder requires one latent per output frame')
        x = self.latent_pos_encoding(latents)
        if robot_type_id is not None: x = x + self.robot_type_embedding(robot_type_id)[:, None]
        if obs_state is not None:
            obs = self.obs_proj(obs_state)
            update, _ = self.obs_cross_attn(x, obs, obs, need_weights=False)
            x = self.obs_norm(x + update)
        # Contextual refinement is noncausal; each output starts from its own latent.
        out = self.output_proj(self.self_attention(x))
        return out if dof_mask is None else out * dof_mask.float()

class FrameTokenizer(nn.Module):
    def __init__(self, arch):
        super().__init__()
        if arch['compression_ratio'] not in (4,8) or arch['max_chunk_length'] != 32:
            raise ValueError('Expected 4x or 8x temporal grouped compression')
        self.compression_ratio=arch['compression_ratio']
        enc, dec, rvq = arch['encoder'], arch['decoder'], arch['rvq']
        self.encoder = FrameEncoder(input_dim=arch["action_dim"], hidden_dim=arch['hidden_dim'],
            num_heads=enc['num_heads'], num_layers=enc['num_layers'], dropout=enc['dropout'],
            compression_ratio=1, max_latents=32, action_dim=arch["action_dim"], num_robot_types=1)
        self.decoder = FrameDecoder(output_dim=arch["action_dim"], hidden_dim=arch['hidden_dim'],
            num_heads=dec['num_heads'], num_layers=dec['num_layers'], dropout=dec['dropout'],
            compression_ratio=1, max_seq_len=32, num_robot_types=1)
        self.rvq = ResidualVectorQuantizer(hidden_dim=arch['hidden_dim'], **rvq)
