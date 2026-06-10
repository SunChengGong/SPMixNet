

import torch
import numpy as np
from torch import autocast


# ============================================================
# =========          基础投影函数（scatter）         =========
# ============================================================

def projection_3d_to_2d_scatter_reduce(feat, sp_mat, B, C, H, W):
    """
    将点云特征累加到 2D 网格单元中，使用 scatter_reduce 实现

    feat: [B, C, N] 点特征
    sp_mat["inflate"]: [B, 1, N] 每个点对应的网格索引（flatten）
    sp_mat["mask_zero_padding"]: [B, 1, N] 是否为有效点（mask）
    返回: [B, C, H*W]
    """
    residual = torch.zeros((B, C, H * W), device=feat.device, dtype=feat.dtype)
    residual.scatter_reduce_(
        2,
        sp_mat["inflate"],
        feat * sp_mat["mask_zero_padding"],
        reduce="sum",
        include_self=False
    )
    return residual


# ============================================================
# =========     稀疏矩阵投影（batch matmul方式）     =========
# ============================================================

def projection_3d_to_2d_sparse_matrix(feat, sp_mat, *args, **kwargs):
    """
    使用稀疏矩阵 flatten 实现点云投影

    feat: [B, C, N]
    sp_mat["flatten"]: [B, H*W, N] 稀疏投影矩阵
    返回: [B, C, H*W]
    """
    with autocast("cuda", enabled=False):
        residual = torch.bmm(
            sp_mat["flatten"], feat.transpose(1, 2).float()
        ).transpose(1, 2)
    return residual


# ============================================================
# =========     构建投影矩阵 + 计算密度图（scatter）  =========
# ============================================================

def get_all_projections_scatter_reduce_with_density(
    cell_ind, nb_feat, batch_size, num_points, occupied_cell,
    device, grids_shape, dtype
):
    """
    构建 sp_mat 和 density_map（归一化点密度图），用于 GridAttn 输入

    返回：
        sp_mat_list: 投影信息 [{inflate, mask_zero_padding}]
        density_maps: 每个尺度的密度图 [B, 1, H, W]
    """
    sp_mat_list = []
    density_maps = []

    B, C = batch_size, nb_feat
    occupied_cell = occupied_cell.unsqueeze(1).to(dtype)  # [B,1,N]
    temp_mask = torch.ones_like(occupied_cell)            # [B,1,N]

    for i in range(cell_ind.shape[1]):
        H, W = grids_shape[i]
        temp_sp_mat = {
            "inflate": cell_ind[:, i:i+1],  # [B,1,N]
            "mask_zero_padding": temp_mask
        }

        # 点数量统计 [B, 1, H*W]
        num_points_per_cell = projection_3d_to_2d_scatter_reduce(
            occupied_cell, temp_sp_mat, B, 1, H, W
        )

        # reshape → [B, 1, H, W]
        density_map = num_points_per_cell.reshape(B, 1, H, W)

        # 归一化（按每张图最大值）
        density_map = density_map / (density_map.amax(dim=(2, 3), keepdim=True) + 1e-6)
        density_maps.append(density_map)

        # 每个点所在 cell 的密度
        point_density = torch.gather(
            num_points_per_cell, 2, temp_sp_mat["inflate"]
        )

        sp_mat = dict()
        sp_mat["mask_zero_padding"] = occupied_cell / (point_density + 1e-6)
        sp_mat["inflate"] = cell_ind[:, i:i+1].expand(-1, C, -1)

        sp_mat_list.append(sp_mat)

    return sp_mat_list, density_maps


# ============================================================
# =========     构建投影矩阵（稀疏矩阵版本）         =========
# ============================================================

def get_all_projections_sparse_matrices(
    cell_ind, nb_feat, batch_size, num_points, occupied_cell, device, grids_shape,
    *args, **kwargs
):
    point_ind = (
        torch.arange(num_points, device=device)
        .unsqueeze(0)
        .expand(batch_size, -1)
        .reshape(1, -1)
    )
    batch_ind = (
        torch.arange(batch_size, device=device)
        .unsqueeze(1)
        .expand(-1, num_points)
        .reshape(1, -1)
    )
    non_zeros_ind = []
    for i in range(cell_ind.shape[1]):
        non_zeros_ind.append(
            torch.cat((batch_ind, cell_ind[:, i].reshape(1, -1), point_ind), axis=0)
        )
    sp_mat = [
        build_proj_matrix(
            id,
            occupied_cell,
            batch_size,
            np.prod(sh),
            cell_ind[:, i],
            nb_feat,
        )
        for i, (id, sh) in enumerate(zip(non_zeros_ind, grids_shape))
    ]

    return sp_mat


def build_proj_matrix(
    indices_non_zeros, occupied_cell, batch_size, num_2d_cells, inflate_ind, channels,
):
    """Build sparse matrix for 3D to 2D projection"""
    num_points = indices_non_zeros.shape[1] // batch_size
    matrix_shape = (batch_size, num_2d_cells, num_points)

    # Inflate step: 点投影到网格
    inflate = torch.sparse_coo_tensor(
        indices_non_zeros, occupied_cell.reshape(-1), matrix_shape
    ).transpose(1, 2)
    inflate_ind = inflate_ind.unsqueeze(1).expand(-1, channels, -1)

    # Flatten step: 统计每个网格点数量，用于平均池化
    with autocast("cuda", enabled=False):
        num_points_per_cells = torch.bmm(
            inflate, torch.bmm(inflate.transpose(1, 2), occupied_cell.unsqueeze(-1))
        )

    # Flatten 矩阵（特征平均）
    weight_per_point = 1.0 / (num_points_per_cells.reshape(-1) + 1e-6)
    weight_per_point *= occupied_cell.reshape(-1)
    flatten = torch.sparse_coo_tensor(indices_non_zeros, weight_per_point, matrix_shape)

    return {"flatten": flatten, "inflate": inflate_ind}


# ============================================================
# =========        示例辅助函数：构建投影索引        =========
# ============================================================

def get_projection_matrix(cell_ind, grid_shape, point_coords):
    """
    简化版本：根据网格形状构建稀疏投影矩阵

    cell_ind: [N]
    point_coords: [N, 3]，使用 x,y 投影
    """
    H, W = grid_shape
    min_x = point_coords[:, 0].min()
    max_x = point_coords[:, 0].max()
    min_y = point_coords[:, 1].min()
    max_y = point_coords[:, 1].max()

    step_x = (max_x - min_x) / H
    step_y = (max_y - min_y) / W

    quant_x = ((point_coords[:, 0] - min_x) / step_x).long()
    quant_y = ((point_coords[:, 1] - min_y) / step_y).long()
    cell_indices = quant_x * W + quant_y

    indices = torch.stack([
        torch.zeros_like(cell_indices),
        cell_indices,
        torch.arange(len(cell_indices))
    ])
    values = torch.ones(len(cell_indices))

    sp_mat = torch.sparse_coo_tensor(indices, values, (1, H * W, len(cell_indices)))
    return {
        "flatten": sp_mat,
        "inflate": sp_mat.transpose(1, 2)
    }
