"""Use task-conditioned, per-head RMS calibration on top of an existing SwaT renderer."""
import math

import torch

from multiagent.model.cache_renderer import CacheRendererV2


def masked_average(x, mask):
    if mask is None:
        return x.mean(dim=1)
    weights = mask.float().view(mask.shape[0],mask.shape[1],*([1]*(x.ndim-2)))
    return (x * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)


class PrefixScaleRenderer(CacheRendererV2):
    def __init__(self, sender_heads, **kwargs):
        super().__init__(**kwargs)
        self.sender_heads=sender_heads
        per_head=self.sender_layer_dim//(2*sender_heads)
        if per_head * 2 * sender_heads != self.sender_layer_dim:
            raise ValueError('Sender memory does not split into heads')
        d=2*math.ceil(self.receiver_hidden/8)+2*self.sender_layers*sender_heads+1
        self.register_buffer('feature_center',torch.zeros(d))
        self.register_buffer('feature_scale',torch.ones(d))
        outputs=self.receiver_layers*2*self.receiver_kv_heads
        self.register_buffer('scale_weights',torch.zeros(d,outputs))
        self.register_buffer('scale_bias',torch.zeros(outputs))
        self.register_buffer('scale_limits',torch.tensor([-.69,.69]))
        self.register_buffer('global_strength',torch.tensor(0.))
        self.register_buffer('feature_strength',torch.tensor(0.))

    def config_dict(self):
        return dict(super().config_dict(),arch='prefix-scale',sender_heads=self.sender_heads)

    def features(self,embeds,memory,receiver_mask=None,memory_mask=None):
        sample=embeds[:,:,::8].float()
        token_mean=masked_average(sample,receiver_mask)
        token_rms=masked_average(sample.square(),receiver_mask).clamp_min(1e-12).sqrt()
        batch,n=memory.shape[:2]
        source=memory.view(batch,n,self.sender_layers,2,self.sender_heads,-1)[...,::16].float()
        source_rms=masked_average(source.square().mean(-1),memory_mask).clamp_min(1e-12).log().mul(.5).flatten(1)
        length=(torch.full((batch,),embeds.shape[1],device=embeds.device) if receiver_mask is None else receiver_mask.sum(1))
        return torch.cat((token_mean,token_rms,source_rms,length.float().log1p()[:,None]),dim=-1)

    def forward(self,receiver_embeds,receiver_positions,memory=None,memory_positions=None,
                memory_mask=None,memory_key_limits=None,receiver_mask=None):
        cache=super().forward(receiver_embeds,receiver_positions,memory,memory_positions,
                              memory_mask,memory_key_limits,receiver_mask)
        if self.global_strength.item()==0 and self.feature_strength.item()==0:
            return cache
        with torch.autocast(device_type=cache.device.type,enabled=False):
            log_scale=self.global_strength.float()*self.scale_bias.float().expand(cache.shape[0],-1)
            if memory is not None and self.feature_strength.item()!=0:
                x=self.features(receiver_embeds,memory,receiver_mask,memory_mask)
                z=((x-self.feature_center)/self.feature_scale).clamp(-5,5)
                log_scale=log_scale+self.feature_strength.float()*(z@self.scale_weights.float())
            scale=log_scale.clamp(self.scale_limits[0],self.scale_limits[1]).exp().view(cache.shape[0],1,self.receiver_layers,2,self.receiver_kv_heads,1)
            return (cache.float()*scale).to(cache.dtype)
