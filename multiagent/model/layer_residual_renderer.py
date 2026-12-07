"""Correct each receiver layer's converted K/V with a bounded, token-aligned residual."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from multiagent.model.cache_renderer import renderer_from_config
from multiagent.model.layer_state_renderer import unit_rms


class LayerResidualRenderer(nn.Module):
    def __init__(self,parent_config,rank=48,stride=8,max_shift=.6):
        super().__init__()
        self.parent_config=dict(parent_config)
        self.parent=renderer_from_config(parent_config)
        self.rank=rank
        self.stride=stride
        self.max_shift=max_shift
        self.layers=parent_config['receiver_layers']
        self.source_layers=parent_config['sender_layers']
        self.heads=parent_config['receiver_kv_heads']
        self.head_dim=parent_config['receiver_head_dim']
        sender_width=parent_config['sender_flat_dim']//(2*self.source_layers)
        output_width=2*self.heads*self.head_dim
        features=(math.ceil(parent_config['receiver_hidden']/stride)
                  +2*math.ceil(sender_width/stride)+2*math.ceil((self.heads*self.head_dim)/stride))
        self.down=nn.Parameter(torch.empty(self.layers,features,rank))
        self.up=nn.Parameter(torch.zeros(self.layers,rank,output_width))
        nn.init.normal_(self.down,std=1/math.sqrt(features))
        indices=torch.linspace(0,self.source_layers-1,self.layers).round().long()
        self.register_buffer('source_indices',indices)

    def config_dict(self):
        return dict(arch='layer-residual',parent_config=self.parent_config,rank=self.rank,
                    stride=self.stride,max_shift=self.max_shift)

    def train(self,mode=True):
        super().train(mode)
        self.parent.eval()
        return self

    def source_features(self,memory,embeds,limits,mask):
        batch,length,_=memory.shape
        source=memory.reshape(batch,length,self.source_layers,2,-1)[...,::self.stride]
        source=unit_rms(source.index_select(2,self.source_indices)).flatten(3)
        if limits is None:
            if source.shape[:2]!=embeds.shape[:2]:
                raise ValueError('Aligned source features require matching positions or causal limits.')
            return source if mask is None else source.masked_fill(~mask.bool()[:,:,None,None],0)
        idx=(limits.long()-1).clamp(0,length-1)
        aligned=source.gather(1,idx[:,:,None,None].expand(-1,-1,self.layers,source.shape[-1]))
        keep=limits>0
        if mask is not None:
            keep=keep&mask.bool().gather(1,idx)
        return aligned.masked_fill(~keep[:,:,None,None],0)

    def forward(self,receiver_embeds,receiver_positions,memory=None,memory_positions=None,
                memory_mask=None,memory_key_limits=None,receiver_mask=None):
        base=self.parent(receiver_embeds,receiver_positions,memory,memory_positions,memory_mask,
                         memory_key_limits,receiver_mask)
        if memory is None:
            return base
        source=self.source_features(memory,receiver_embeds,memory_key_limits,memory_mask)
        local=unit_rms(base.flatten(-2)[...,::self.stride]).flatten(3)
        embed=unit_rms(receiver_embeds[...,::self.stride])[:,:,None,:].expand(-1,-1,self.layers,-1)
        features=torch.cat((source,local,embed),dim=-1)
        hidden=F.silu(torch.einsum('btlf,lfr->btlr',features,self.down))
        correction=torch.einsum('btlr,lro->btlo',hidden,self.up).reshape_as(base)
        magnitude=torch.stack((self.parent.stat_key_rms,self.parent.stat_value_rms),dim=1)
        result=(base.float()+self.max_shift*correction.float().tanh()*magnitude[None,None,...,None]).to(base.dtype)
        if receiver_mask is not None:
            result=result.masked_fill(~receiver_mask.bool()[:,:,None,None,None,None],0)
        return result
