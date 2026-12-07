"""Estimate receiver layer states from aligned sender and converted KV, then project each K/V pair together."""
import torch
from torch import nn
from torch.nn import functional as F

from multiagent.model.cache_renderer import renderer_from_config


def unit_rms(x, eps=1e-6):
    values = x.float()
    return (values * torch.rsqrt(values.square().mean(-1, keepdim=True) + eps)).to(x.dtype)


class LayerStateRenderer(nn.Module):
    def __init__(self, parent_config, source_stride=4, cache_stride=2, rms_eps=1e-6):
        super().__init__()
        self.parent = renderer_from_config(parent_config)
        self.parent_config = dict(parent_config)
        self.source_stride = source_stride
        self.cache_stride = cache_stride
        self.rms_eps = rms_eps
        self.receiver_layers = parent_config['receiver_layers']
        self.hidden_size = parent_config['receiver_hidden']
        self.heads = parent_config['receiver_kv_heads']
        self.head_dim = parent_config['receiver_head_dim']
        self.target_width = self.heads * self.head_dim
        self.source_layers = parent_config['sender_layers']
        self.source_layer_width = parent_config['sender_flat_dim'] // self.source_layers
        if self.source_layer_width % (2*source_stride) or self.target_width % cache_stride:
            raise ValueError('Feature strides must divide each K and V width')
        self.features = self.hidden_size + self.source_layer_width // source_stride + 2*self.target_width // cache_stride
        # Only the linear estimates are fitted. Projection and norm weights are frozen pointwise maps.
        self.state_weight = nn.Parameter(torch.zeros(self.receiver_layers, self.hidden_size, self.features, dtype=torch.bfloat16))
        self.state_bias = nn.Parameter(torch.zeros(self.receiver_layers, self.hidden_size, dtype=torch.bfloat16))
        self.register_buffer('projection', torch.zeros(self.receiver_layers, 2*self.target_width, self.hidden_size, dtype=torch.bfloat16))
        self.register_buffer('input_norm', torch.ones(self.receiver_layers, self.hidden_size, dtype=torch.bfloat16))
        self.register_buffer('key_norm', torch.ones(self.receiver_layers, self.head_dim, dtype=torch.bfloat16))
        self.register_buffer('blend', torch.tensor(0.))

    def config_dict(self):
        return dict(arch='layer-state', parent_config=self.parent_config, source_stride=self.source_stride,
                    cache_stride=self.cache_stride, rms_eps=self.rms_eps)

    def gather_source(self, memory, embeds, limits, mask):
        if limits is None:
            if memory.shape[:2] != embeds.shape[:2]:
                raise ValueError('Token-aligned state projection requires explicit source limits for unequal lengths')
            return memory if mask is None else memory * mask[..., None].to(memory.dtype)
        indices = (limits.to(memory.device) - 1).clamp(min=0, max=memory.shape[1]-1)
        aligned = memory.gather(1, indices[..., None].expand(-1, -1, memory.shape[-1]))
        valid = limits.to(memory.device) > 0
        if mask is not None:
            valid = valid & mask.bool().gather(1, indices)
        return aligned.masked_fill(~valid[..., None], 0)

    def layer_features(self, embed, source, parent_layer, i):
        source_layer = round(i * (self.source_layers-1) / (self.receiver_layers-1))
        start = source_layer * self.source_layer_width
        source_parts = source[..., start:start+self.source_layer_width].chunk(2, dim=-1)
        cache_parts = parent_layer.flatten(-2).unbind(-2)
        return torch.cat([unit_rms(embed),
                          *(unit_rms(x)[..., ::self.source_stride] for x in source_parts),
                          *(unit_rms(x)[..., ::self.cache_stride] for x in cache_parts)], dim=-1)

    def layer_cache(self, embed, source, parent_layer, i):
        if i == 0:
            # Before the receiver's first attention, its state is exactly the token embedding.
            state = unit_rms(embed, self.rms_eps)
        else:
            features = self.layer_features(embed, source, parent_layer, i).to(self.state_weight.dtype)
            estimate = F.linear(features, self.state_weight[i], self.state_bias[i])
            state = unit_rms(estimate, self.rms_eps)
        z = state.to(self.input_norm.dtype) * self.input_norm[i]
        pair = F.linear(z, self.projection[i]).unflatten(-1, (2, self.heads, self.head_dim))
        key = unit_rms(pair[..., 0, :, :], self.rms_eps) * self.key_norm[i]
        return torch.stack((key, pair[..., 1, :, :]), dim=-3)

    def forward(self, receiver_embeds, receiver_positions, memory=None, memory_positions=None,
                memory_mask=None, memory_key_limits=None, receiver_mask=None):
        parent = self.parent(receiver_embeds, receiver_positions, memory, memory_positions,
                             memory_mask, memory_key_limits, receiver_mask)
        if memory is None or self.blend.item() == 0:
            return parent
        source = self.gather_source(memory, receiver_embeds, memory_key_limits, memory_mask)
        layers = [self.layer_cache(receiver_embeds, source, parent[:, :, i], i) for i in range(self.receiver_layers)]
        corrected = torch.stack(layers, dim=2)
        mixed = torch.lerp(parent.float(), corrected.float(), self.blend.float()).to(parent.dtype)
        if receiver_mask is not None:
            mixed = mixed.masked_fill(~receiver_mask.bool()[:, :, None, None, None, None], 0)
        return mixed
