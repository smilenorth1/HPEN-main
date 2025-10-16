import typing as t

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import numbers
import numpy as np
from mmengine.model import BaseModule
from basicsr.utils.registry import ARCH_REGISTRY
from basicsr.archs import TAB
from basicsr.archs import RestormerBlock


# Layer Norm
class LayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_first"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape, )

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x


"""Global"""
class Global(nn.Module):
    def __init__(self, dim, n_levels=2):
        super().__init__()
        self.n_levels = n_levels
        chunk_dim = dim // n_levels

        # Spatial Weighting
        self.conv1 = nn.Conv2d(chunk_dim, chunk_dim, 3, 1, 1, groups=chunk_dim)
        self.conv2 = nn.Conv2d(chunk_dim, chunk_dim, 3, 1, 2, dilation=2)

        # # Feature Aggregation
        self.aggr = nn.Conv2d(dim, dim, 1, 1, 0)

        # Activation
        self.act = nn.GELU()

        self.r = RestormerBlock.Restormer(dim=dim, num_heads=6, ffn_expansion_factor=2,
                                        bias=True, LayerNorm_type='WithBias')

    def forward(self, x):
        res = x
        xc = x.chunk(self.n_levels, dim=1)

        m1 = self.act(self.conv1(xc[0]))
        m2 = self.act(self.conv2(xc[1]))

        out = self.aggr(torch.cat((m1, m2), dim=1)) + res
        out = self.r(self.r(out))
        return out


class AttBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()

        self.tab = TAB.TAB(dim=dim, qk_dim=36, mlp_dim=96, heads=4, n_iter=5, num_tokens=16, group_size=256)
        self.g = Global(dim)
        self.t = nn.Conv2d(dim, dim, 3, 1, 1)

    def forward(self, x):
        x = self.tab(x)
        g = self.g(x)
        x = self.t(g)
        return x


# @ARCH_REGISTRY.register()
class HPEN(nn.Module):
    def __init__(self, dim, n_blocks=8, ffn_scale=2.0, upscaling_factor=4):
        super().__init__()
        self.to_feat = nn.Conv2d(3, dim, 3, 1, 1)

        self.feats = nn.Sequential(*[AttBlock(dim) for _ in range(n_blocks)])

        self.to_img = nn.Sequential(
            nn.Conv2d(dim, 3 * upscaling_factor**2, 3, 1, 1),
            nn.PixelShuffle(upscaling_factor)
        )

    def forward(self, x):
        x = self.to_feat(x)
        x = self.feats(x) + x
        x = self.to_img(x)
        return x


if __name__== '__main__':
    #############Test Model Complexity #############
    from fvcore.nn import flop_count_table, FlopCountAnalysis, ActivationCountAnalysis

    # x = torch.randn(1, 3, 640, 480)
    x = torch.randn(1, 3, 320, 240)

    model = HPEN(dim=36, n_blocks=8, ffn_scale=2.0, upscaling_factor=2)
    print(model)
    print(f'params: {sum(map(lambda x: x.numel(), model.parameters()))}')
    print(flop_count_table(FlopCountAnalysis(model, x), activations=ActivationCountAnalysis(model, x)))
    output = model(x)
    print(output.shape)