import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from core.utils.utils import coords_grid
from torch import nn, einsum
from einops import rearrange
import math

#光流滤波器
def PatchExtra(x, size):#逐像素给窗口
    B, C, H, W = x.shape
    x = F.pad(x, (size // 2, size // 2, size // 2, size // 2), 'replicate')#边缘填充
    return F.unfold(x, [size, size], stride=1, padding=0).reshape(B, C, size * size, H, W)#size大小窗口

#分别用fmap1和flow赋权重
class flow_attn_fmap1(nn.Module):
    def __init__(
            self,
            args,
            dim=128,
            heads=1,
            size=5,
            dim_flow=10,
    ):
        super().__init__()
        self.args = args
        self.dim = dim
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.size = size

        self.fmap1_attn = fmap1_attn(args=self.args, dim=128, size=7)
        self.to_qk_flow = nn.Conv2d(2, dim_flow * 2, 1, bias=False)
        self.to_v_flow = nn.Conv2d(2, dim_flow, 1, bias=False)
        self.to_flow = nn.Conv2d(heads * dim_flow, 2, 1, bias=False)

        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, flow, fmap1, q_fmap, aggregate_k_fmap):
        heads, b, c, h, w = self.heads, *fmap1.shape


        # fmap1 的 Q 和 K


        #q_fmap, k_fmap, aggregate_k_fmap = self.fmap1_attn(fmap1)#q,k,b c 7*7 h w
        q_fmap = rearrange(q_fmap, 'b (h d) x y -> b h x y d', h=heads)
        aggregate_k_fmap = rearrange(aggregate_k_fmap, 'b (h d) l x y -> b h x y d l', h=heads)

        # fmap1 的自相关
        sim_fmap = einsum('b h x y d, b h x y d l -> b h x y l', q_fmap, aggregate_k_fmap)
        sim_fmap = rearrange(sim_fmap, 'b h x y l -> b h (x y) l')


        weights = sim_fmap.sigmoid()
        # 使用 sigmoid 激活生成权重
        weights = weights.unsqueeze(-2)  # 新形状为 (b, h, n, 1, l)

        # flow 的 Q 和 K
        q_flow, k_flow = self.to_qk_flow(flow).chunk(2, dim=1)  # (b, c, h, w)
        q_flow = rearrange(q_flow, 'b (h d) x y -> b h x y d', h=heads)
        k_flow = PatchExtra(k_flow, self.size)  # (b, c, l, h, w)
        k_flow = rearrange(k_flow, 'b (h d) l x y -> b h x y d l', h=heads)


        # 使用权重调整 K
        k_flow = einsum('b h n i l, b h x y d l -> b h x y d l', weights, k_flow)  # 仅保留有权重的光流

        # flow 的 V
        v_flow = self.to_v_flow(flow)
        v_flow = PatchExtra(v_flow, self.size)  # (b, c, l, h, w)
        v_flow = rearrange(v_flow, 'b (h d) l x y -> b h (x y) d l', h=heads)

        # flow 的自相关
        sim_flow = einsum('b h x y d, b h x y d l -> b h x y l', q_flow, k_flow)
        sim_flow = rearrange(sim_flow, 'b h x y l -> b h (x y) l')  # Flatten spatial dimensions
        attn_flow = sim_flow.softmax(dim=-1)  # 使用 softmax 激活生成注意力分布

        # 加权 V
        updated_flow = einsum('b h n l, b h n d l -> b h n d', attn_flow, v_flow)
        updated_flow = rearrange(updated_flow, 'b h (x y) d -> b (h d) x y', x=h, y=w)

        updated_flow = self.to_flow(updated_flow)
        out = flow + self.gamma * updated_flow

        return out

#无fmap1版本
class   flow_attn(nn.Module):
    def __init__(
            self,
            args,
            dim=128,
            heads=1,
            size=5,
            dim_flow=10,
    ):
        super().__init__()
        self.args = args
        self.heads = heads
        self.size = size

        self.to_qk_flow = nn.Conv2d(2, dim_flow * 2, 1, bias=False)
        self.to_v_flow = nn.Conv2d(2, dim_flow, 1, bias=False)
        self.to_flow = nn.Conv2d(heads * dim_flow, 2, 1, bias=False)

        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, flow):
        heads, b, c, h, w = self.heads, *flow.shape

        # flow 的 Q 和 K
        q_flow, k_flow = self.to_qk_flow(flow).chunk(2, dim=1)  # (b, c, h, w)
        q_flow = rearrange(q_flow, 'b (h d) x y -> b h x y d', h=heads)
        k_flow_agg = PatchExtra(k_flow, self.size)  # (b, c, l, h, w)
        k_flow_agg = rearrange(k_flow_agg, 'b (h d) l x y -> b h x y d l', h=heads)

        # flow 的 V
        v_flow = self.to_v_flow(flow)
        v_flow = PatchExtra(v_flow, self.size)  # (b, c, l, h, w)
        v_flow = rearrange(v_flow, 'b (h d) l x y -> b h (x y) d l', h=heads)


        # flow 的自相关
        sim_flow = einsum('b h x y d, b h x y d l -> b h x y l', q_flow, k_flow_agg)
        sim_flow = rearrange(sim_flow, 'b h x y l -> b h (x y) l')  # Flatten spatial dimensions
        attn_flow = sim_flow.softmax(dim=-1)  # 使用 softmax 激活生成注意力分布

        # 加权 V
        updated_flow = einsum('b h n l, b h n d l -> b h n d', attn_flow, v_flow)
        updated_flow = rearrange(updated_flow, 'b h (x y) d -> b (h d) x y', x=h, y=w)

        updated_flow = self.to_flow(updated_flow)
        out = flow + self.gamma * updated_flow

        #print(self.gamma)  # 打印整个 Parameter 对象，包括张量的值、形状和设备信息
        #print(self.gamma.grad)  # 检查 gamma 的梯度

        return out


#动态邻域传播
#fmap1特征生成
class fmap1_attn(nn.Module):#输入fmap1，输出fmap1的q,k,聚合k
        def __init__(
                self,
                args,
                dim=128,
                size=7,
        ):
            super().__init__()
            self.args = args
            self.size = size
            self.to_qk = nn.Conv2d(dim, dim * 2, 1, bias=False)

        def forward(self, fmap1):
            N, C, H, W = fmap1.shape
            pad = self.size // 2

            q, k = self.to_qk(fmap1).chunk(2, dim=1)

            # 求聚合k
            aggregate_k = F.pad(fmap1, (pad, pad, pad, pad), mode='replicate')
            aggregate_k = F.unfold(aggregate_k, kernel_size=self.size)
            aggregate_k = aggregate_k.view(N, C, self.size ** 2, H, W)


            return q, aggregate_k  # n 2, filter_size**2,h,w