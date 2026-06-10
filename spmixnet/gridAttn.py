import torch
import torch.nn as nn

# ======================
# 通道注意力模块（加密度加权）
# ======================
class GeoChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc1 = nn.Conv2d(in_channels, in_channels // reduction_ratio, 1, bias=False)
        self.relu = nn.ReLU()
        self.fc2 = nn.Conv2d(in_channels // reduction_ratio, in_channels, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, density_map):
        B, C, H, W = x.shape

        # Step 1: 全局池化
        avg_pool = self.avg_pool(x)  # [B, C, 1, 1]
        max_pool = self.max_pool(x)  # [B, C, 1, 1]

        # Step 2: 计算密度加权，利用密度图
        density_weight = density_map.mean(dim=(2, 3), keepdim=True)  # [B, 1, 1, 1]
        density_weight = density_weight.expand(B, C, 1, 1)           # [B, C, 1, 1]

        # Step 3: 先乘密度，再送入 MLP
        avg_geo = avg_pool * density_weight
        max_geo = max_pool * density_weight

        avg_out = self.fc2(self.relu(self.fc1(avg_geo)))
        max_out = self.fc2(self.relu(self.fc1(max_geo)))

        # Step 4: 相加 + sigmoid
        out = avg_out + max_out
        return self.sigmoid(out)


# ======================
# 空间注意力模块（加几何嵌入 + 密度）
# ======================
class GeoSpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        # 原本是 2 输入通道（avg + max），现在变成 5 通道（avg + max + x + y + density）
        self.conv = nn.Conv2d(5, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, density_map):
        B, C, H, W = x.shape
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)

        # === 几何嵌入 (x, y 坐标) ===
        i = torch.linspace(-1, 1, H, device=x.device).view(1, 1, H, 1).expand(B, 1, H, W)
        j = torch.linspace(-1, 1, W, device=x.device).view(1, 1, 1, W).expand(B, 1, H, W)

        geo_emb = torch.cat([i, j, density_map], dim=1)  # [B, 3, H, W]

        # === 拼接输入 ===
        spatial_input = torch.cat([avg_out, max_out, geo_emb], dim=1)  # [B,5,H,W]
        out = self.conv(spatial_input)
        return self.sigmoid(out)


# ======================
# 主模块（GridAttn）
# ======================
class GridAttn(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16, kernel_size=7):
        super().__init__()
        self.channel_attention = GeoChannelAttention(in_channels, reduction_ratio)
        self.spatial_attention = GeoSpatialAttention(kernel_size)

    def forward(self, x, density_map):
        # 通道注意力
        x = x * self.channel_attention(x, density_map)

        # 空间注意力
        x = x * self.spatial_attention(x, density_map)
        return x
