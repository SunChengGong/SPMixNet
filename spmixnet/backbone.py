# Copyright 2022 - Valeo Comfort and Driving Assistance - Gilles Puy @ valeo.ai
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import os
import sys

import torch
import warnings
import torch.nn as nn


cbam_path = "???"


if cbam_path not in sys.path:
    sys.path.append(cbam_path)
from . import gridAttn
from spmixnet import WI_SCATTER_REDUCE

if WI_SCATTER_REDUCE:
    from .helper_projection import projection_3d_to_2d_scatter_reduce as projection_3d_to_2d
    from .helper_projection import get_all_projections_scatter_reduce_with_density as get_all_projections, \
    projection_3d_to_2d_scatter_reduce
else:
    from .helper_projection import projection_3d_to_2d_sparse_matrix as projection_3d_to_2d
    from .helper_projection import get_all_projections_sparse_matrices as get_all_projections


class myLayerNorm(nn.LayerNorm):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward(self, x):
        return super().forward(x.transpose(1, -1)).transpose(1, -1)

NORM_OPTIONS = {
	"batchnorm": nn.BatchNorm1d,
	"layernorm": myLayerNorm,
}


class DropPath(nn.Module):
    """
    Stochastic Depth

    Original code of this module is at:
    https://github.com/facebookresearch/dino/blob/main/vision_transformer.py
    """

    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob
        self.keep_prob = 1 - drop_prob

    def extra_repr(self):
        return f"prob={self.drop_prob}"

    def forward(self, x):
        if not self.training or self.drop_prob == 0.0:
            return x
        # work with diff dim tensors, not just 2D ConvNets
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = self.keep_prob + torch.rand(
            shape, dtype=x.dtype, device=x.device
        )
        random_tensor.floor_()  # binarize
        output = x.div(self.keep_prob) * random_tensor
        return output
class HGCM(nn.Module):
    def __init__(
        self,
        channels,
        drop_path_prob=0.0,
        groups=(4, 2),
        reduction=4,
        layer_norm=False,
    ):
        super().__init__()

        if layer_norm:
            self.norm = myLayerNorm(channels)
        else:
            self.norm = nn.BatchNorm1d(channels)

        # -------- Stage 1: Fine-grained channel mixing --------
        self.mix_stage1 = nn.Sequential(
            nn.Conv1d(channels, channels, 1, groups=groups[0]),
            nn.GELU(),
            nn.Conv1d(channels, channels, 1, groups=groups[0]),
        )

        # -------- Stage 2: Coarse-grained channel mixing --------
        self.mix_stage2 = nn.Sequential(
            nn.Conv1d(channels, channels, 1, groups=groups[1]),
            nn.GELU(),
            nn.Conv1d(channels, channels, 1, groups=groups[1]),
        )

        # -------- Hierarchical Channel Attention --------
        self.channel_attn = nn.Sequential(
            nn.Conv1d(channels, channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels // reduction, channels, 1),
            nn.Sigmoid(),
        )

        # -------- LayerScale --------
        self.scale = nn.Conv1d(
            channels, channels, 1, bias=False, groups=channels
        )

        self.drop_path = DropPath(drop_path_prob)

    def forward(self, tokens):
        """
        tokens: [B, C, N]
        """
        x = self.norm(tokens)

        # Hierarchical channel mixing
        x = self.mix_stage1(x)
        x = self.mix_stage2(x)

        # Channel attention (global over points)
        attn = x.mean(dim=2, keepdim=True)
        attn = self.channel_attn(attn)
        x = x * attn

        # Residual scaling
        x = self.scale(x)
        x = self.drop_path(x)

        return tokens + x

class GASM(nn.Module):
    def __init__(self, channels, grid_shape, drop_path_prob, which_norm="batchnorm"):
        super().__init__()
        self.compressed = False
        self.H, self.W = grid_shape
        self.norm = NORM_OPTIONS[which_norm](channels)
        self.ffn = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
        )
        self.scale = nn.Conv1d(
            channels, channels, 1, bias=False, groups=channels
        )  # Implement LayerScale
        self.grid_shape = grid_shape
        self.drop_path = DropPath(drop_path_prob)
        # gridAttn 模块，支持额外传入 density_map
        self.grid_attn = gridAttn.GridAttn(channels)

    def extra_repr(self):
        return f"(grid): [{self.grid_shape[0]}, {self.grid_shape[1]}]"

    def compress(self):
        # Join scale and last conv
        self.ffn[-1].weight.data = (
            self.ffn[-1].weight.data * self.scale.weight.data[..., None]
        )
        self.ffn[-1].bias.data = (
            self.ffn[-1].bias.data * self.scale.weight.data[:, 0, 0]
        )
        # Flag
        self.compressed = True

    def forward_compressed(self, tokens, sp_mat, density_map):
        """
        tokens <- tokens + LayerScale( Inflate( FFN( Flatten( BN(tokens) ) ) ) )
        """
        assert not self.training

        B, C, N = tokens.shape
        residual = self.norm(tokens)

        residual = projection_3d_to_2d_scatter_reduce(
            residual, sp_mat, B, C, self.H, self.W
        )


        residual = residual.reshape(B, C, self.H, self.W)


        residual = self.ffn(residual)


        residual = self.grid_attn(residual, density_map) + residual


        residual = residual.reshape(B, C, self.H * self.W)

        residual = torch.gather(residual, 2, sp_mat["inflate"])

        return tokens + self.drop_path(residual)

    def forward(self, tokens, sp_mat, density_map):
        """
        tokens <- tokens + LayerScale( Inflate( FFN( Flatten( BN(tokens) ) ) ) )

        tokens:    [B, C, N]
        sp_mat:    dict，包含
                   - "inflate": [B, C, N]，每个点对应的 2D 网格 index
                   - "mask_zero_padding": [B, 1, N]，用于加权
        density_map: [B, 1, H, W]，由 get_all_projections_scatter_reduce_with_density 生成
        """
        if self.compressed:
            return self.forward_compressed(tokens, sp_mat, density_map)

        B, C, N = tokens.shape
        residual = self.norm(tokens)

        # 3D -> 2D flatten，得到 [B, C, H*W]
        residual = projection_3d_to_2d_scatter_reduce(
            residual, sp_mat, B, C, self.H, self.W
        )

        # reshape 到 [B, C, H, W]
        residual = residual.reshape(B, C, self.H, self.W)


        residual = self.ffn(residual)


        residual = self.grid_attn(residual, density_map) + residual

        # 展开到 [B, C, H*W]，做 LayerScale
        residual = residual.reshape(B, C, self.H * self.W)
        residual = self.scale(residual)

        # 使用 inflate 将 2D 网格上的特征 gather 回点云上
        residual = torch.gather(residual, 2, sp_mat["inflate"])

        return tokens + self.drop_path(residual)


class FeatureFusion(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels * 2, out_channels, 1),  # 拼接后压缩通道
            nn.ReLU(inplace=True)
        )

    def forward(self, current_feat, skip_feat):
        fused_feat = torch.cat([current_feat, skip_feat], dim=1)  # (B, 2C, N)
        fused_feat = self.conv(fused_feat)                         # (B, C, N)
        return fused_feat

class SPMixNet(nn.Module):
    def __init__(self, channels, depth, grids_shape, drop_path_prob, which_norm="batchnorm"):
        super().__init__()
        self.depth = depth
        self.grids_shape = grids_shape
        self.channel_mix = nn.ModuleList(
            [HGCM(channels, drop_path_prob, layer_norm=(which_norm=="layernorm")) for _ in range(depth)]
        )
        self.spatial_mix = nn.ModuleList(
            [
                GASM(channels, grids_shape[d % len(grids_shape)], drop_path_prob, which_norm)
                for d in range(depth)
            ]
        )
    def compress(self):
        for d in range(self.depth):
            self.channel_mix[d].compress()
            self.spatial_mix[d].compress()

    def forward(self, tokens, cell_ind, occupied_cell):
        """
        tokens:        [B, C, N]
        cell_ind:      [B, num_scales, N]，每个尺度上每个点的 cell index（flatten 后的格子索引）
        occupied_cell: [B, N]，是否占用，用于统计密度

        get_all_projections_scatter_reduce_with_density 返回：
            - sp_mat_list:  每个尺度一个 dict，包含 "inflate" 和 "mask_zero_padding"
            - density_maps: 每个尺度一个 [B, 1, H, W] 的密度图
        """
        batch_size, nb_feat, num_points = tokens.shape

        # ⭐ 正确调用：拿到投影矩阵和密度图
        sp_mat_list, density_maps = get_all_projections(
            cell_ind, nb_feat, batch_size, num_points,
            occupied_cell, tokens.device, self.grids_shape, tokens.dtype,
        )
        # 这里约定：
        #   len(sp_mat_list) == len(density_maps) == len(self.grids_shape)
        # 如果 depth > num_scales，则通过 % 进行循环使用不同尺度

        skip_features = []  # 存储浅层特征，供后面的融合使用

        for d, (smix, cmix) in enumerate(
            zip(self.spatial_mix, self.channel_mix)
        ):
            # 根据层数选择对应尺度的投影矩阵和密度图
            scale_idx = d % len(sp_mat_list)
            sp_mat_d = sp_mat_list[scale_idx]         # dict: {"inflate", "mask_zero_padding"}
            density_d = density_maps[scale_idx]       # [B, 1, H, W]，与 smix.H/W 对应

            # 先做空间混合（包含 3D->2D 投影 + gridAttn + 2D->3D）
            tokens = smix(tokens, sp_mat_d, density_d)

            # 再做通道混合
            tokens = cmix(tokens)


        return tokens


