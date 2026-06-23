from lib2to3.pgen2.token import NUMBER

import torch
import torch.nn.functional as F
import torch.nn as nn
from utils.utils import bilinear_sampler, coords_grid
from addtional import fmap1_attn

try:
    import alt_cuda_corr
except:
    # alt_cuda_corr is not compiled
    pass


class CorrBlock:  # 4D correlation volume
    def __init__(self, fmap1, fmap2, num_levels=4, radius=4,args=None):
        self.num_levels = num_levels
        self.radius = radius
        self.corr_pyramid = []

        device = fmap2.device
        self.args = args


        # all pairs correlation
        corr = CorrBlock.corr(fmap1, fmap2)

        batch, h1, w1, dim, h2, w2 = corr.shape
        corr = corr.reshape(batch * h1 * w1, dim, h2, w2)

        self.corr_pyramid.append(corr)  # 创建4D相关金字塔
        for i in range(self.num_levels - 1):
            corr = F.avg_pool2d(corr, 2, stride=2)
            self.corr_pyramid.append(corr)

    def __call__(self, coords, flow=None, q_fmap=None, aggregate_k_fmap=None, gamma=None, filter_size=None):  # 类的实例可以像函数一样被直接调用#
        # def __call__(self, coords, flow=None, q_fmap=None, aggregate_k_fmap=None, gamma=None, filter_size=None):
        if filter_size is not None:
            return self.filter_sampling_fmap1(coords, flow, q_fmap, aggregate_k_fmap, gamma, filter_size)#调用动态邻域光流传播
            #return self.filter_sampling(coords, flow, gamma, filter_size)  ##调用邻域光流传播
        else:  # 调用raft的默认
            return self.default_sampling(coords)  # 调用邻域光流传播

    # 默认局部多尺度corr
    def default_sampling(self, coords):  # 在4D金字塔上某点范围多尺度范围采样  L
        r = self.radius
        coords = coords.permute(0, 2, 3, 1)
        batch, h1, w1, _ = coords.shape

        out_pyramid = []
        for i in range(self.num_levels):
            corr = self.corr_pyramid[i]
            dx = torch.linspace(-r, r, 2 * r + 1, device=coords.device)
            dy = torch.linspace(-r, r, 2 * r + 1, device=coords.device)
            delta = torch.stack(torch.meshgrid(dy, dx), axis=-1)  # 先定义二维网格的相关位置，再堆叠为张量，表示偏移量

            centroid_lvl = coords.reshape(batch * h1 * w1, 1, 1, 2) / 2 ** i  # 重塑坐标网格，每个单位两个值xy
            delta_lvl = delta.view(1, 2 * r + 1, 2 * r + 1, 2)
            coords_lvl = centroid_lvl + delta_lvl

            corr = bilinear_sampler(corr, coords_lvl)  # 双线性采样 corr b*h*w, dim, h, w ;coords_lvl
            corr = corr.view(batch, h1, w1, -1)
            out_pyramid.append(corr)

        out = torch.cat(out_pyramid, dim=-1)
        return out.permute(0, 3, 1, 2).contiguous().float()

    # 邻域传播光流corr
    def filter_sampling(self, coords, flow, gamma, filter_size):
        self.filter_size = filter_size
        coords0 = coords.permute(0, 2, 3, 1)  # (B, H1, W1, C)
        batch, h1, w1, _ = coords0.shape

        corr = self.corr_pyramid[0]  # (B*h1*w1, 1,H1, W1)

        aggrate_flow = CorrBlock.aggregate(flow, self.filter_size)  # (B, 25, 2, H, W)
        aggrate_flow = aggrate_flow.permute(0, 3, 4, 1, 2)  # (B, H1, W1, 25, 2)

        coords_flow = coords0.unsqueeze(-2) + aggrate_flow  # (B, H1, W1, 25, 2)
        coords_flow = coords_flow.reshape(batch * h1 * w1, self.filter_size, self.filter_size, 2)  # b*h*w,5,5,2

        corr_filter = bilinear_sampler(corr, coords_flow)  # b*h*w, 1, h, w; b*h*w, 25, 2  输出b*h*w, 1, 5, 5

        corr_filter = corr_filter.view(batch, h1, w1, 1, self.filter_size, self.filter_size)  # (B, H, W, 1, 5, 5)
        corr_filter = corr_filter.permute(0, 3, 4, 5, 1, 2).reshape(batch, self.filter_size * self.filter_size, h1,
                                                                    w1)  # 调整为 (B, 5*5, H, W)

        # 对每个位置的相似度进行 softmax 归一化
        weights = torch.softmax(corr_filter, dim=1)  # (N, 25, H, W)
        weights = weights.unsqueeze(2)  # (N, 25, 1, H, W)
        new_flow = torch.sum(weights * aggrate_flow.permute(0, 3, 4, 1, 2), dim=1)  # (N, 2, H, W)

        flow_p = flow + gamma * new_flow  # 先和fmap1本地相似度加权，再和邻居flow相似度加权

        #return new_flow  # n2hw
        return flow_p

    # 动态邻域传播光流corr
    def filter_sampling_fmap1(self, coords, flow, q_fmap, aggregate_k_fmap, gamma, filter_size):
        self.filter_size = filter_size
        coords0 = coords.permute(0, 2, 3, 1)  # (B, H1, W1, C)
        batch, h1, w1, _ = coords0.shape

        corr = self.corr_pyramid[0]  # (B*h1*w1, 1,H1, W1)

        aggrate_flow = CorrBlock.aggregate(flow, self.filter_size)  # (B, 25, 2, H, W)
        aggrate_flow = aggrate_flow.permute(0, 3, 4, 1, 2)  # (B, H1, W1, 25, 2)

        coords_flow = coords0.unsqueeze(-2) + aggrate_flow  # (B, H1, W1, 25, 2)
        coords_flow = coords_flow.reshape(batch * h1 * w1, self.filter_size, self.filter_size, 2)  # b*h*w,5,5,2

        corr_filter = bilinear_sampler(corr, coords_flow)  # b*h*w, 1, h, w; b*h*w, 25, 2  输出b*h*w, 1, 5, 5

        corr_filter = corr_filter.view(batch, h1, w1, 1, self.filter_size, self.filter_size)  # (B, H, W, 1, 5, 5)
        corr_filter = corr_filter.permute(0, 3, 4, 5, 1, 2).reshape(batch, self.filter_size * self.filter_size, h1,
                                                                    w1)  # 调整为 (B, 5*5, H, W)

        # fmap1自相关操作
        # ①fmap1初始化中心q，7*7范围k；②自相关得到7*7范围权重(qk)；③sigmoid激活权重；④权重乘给corr_filter

        #q_fmap, k_fmap, aggregate_k_fmap = self.fmap1_attn(inp)#q,k,b c 7*7 h w

        fmap1_attention = torch.einsum('bchw,bcnhw->bnhw', q_fmap, aggregate_k_fmap)  # (B, filter_size**2, H, W),einsum实现
        # 等价  fmap1_attention = (q.unsqueeze(2) * k).sum(dim=1)  # 等价于 einsum

        fmap1_weights = torch.sigmoid(fmap1_attention)  # (B, filter_size**2, H, W)

        corr_filter = corr_filter * fmap1_weights.squeeze(1)  # 广播到 (B, filter_size**2, H, W)v


        # 对每个位置的相似度进行 softmax 归一化
        weights = torch.softmax(corr_filter, dim=1)  # (N, 25, H, W)
        weights = weights.unsqueeze(2)  # (N, 25, 1, H, W)
        new_flow = torch.sum(weights * aggrate_flow.permute(0, 3, 4, 1, 2), dim=1)  # (N, 2, H, W)

        flow_p = flow + gamma * new_flow  # 先和fmap1本地相似度加权，再和邻居flow相似度加权

        return flow_p
        #return flow
        # n2hw


    @staticmethod
    def aggregate(flow, filter_size=7):
        N, C, H, W = flow.shape
        pad = filter_size // 2

        # 对 flow 进行 padding
        flow_padded = F.pad(flow, (pad, pad, pad, pad), mode='replicate')

        # 使用 unfold 将每个位置的 3x3 邻域展平
        unfolded_flow = F.unfold(flow_padded, kernel_size=filter_size)
        unfolded_flow = unfolded_flow.view(N, filter_size ** 2, C, H, W)

        return unfolded_flow  # n filter_size**2,2,h,w

    @staticmethod
    def corr(fmap1, fmap2):  # 点乘
        batch, dim, ht, wd = fmap1.shape
        fmap1 = fmap1.view(batch, dim, ht * wd)
        fmap2 = fmap2.view(batch, dim, ht * wd)

        corr = torch.matmul(fmap1.transpose(1, 2), fmap2)
        corr = corr.view(batch, ht, wd, 1, ht, wd)
        return corr / torch.sqrt(torch.tensor(dim).float())


class AlternateCorrBlock:  # do what疑似另一个生成correlation volume的层
    def __init__(self, fmap1, fmap2, num_levels=4, radius=4):
        self.num_levels = num_levels
        self.radius = radius

        self.pyramid = [(fmap1, fmap2)]
        for i in range(self.num_levels):
            fmap1 = F.avg_pool2d(fmap1, 2, stride=2)
            fmap2 = F.avg_pool2d(fmap2, 2, stride=2)
            self.pyramid.append((fmap1, fmap2))

    def __call__(self, coords):
        coords = coords.permute(0, 2, 3, 1)
        B, H, W, _ = coords.shape
        dim = self.pyramid[0][0].shape[1]

        corr_list = []
        for i in range(self.num_levels):
            r = self.radius
            fmap1_i = self.pyramid[0][0].permute(0, 2, 3, 1).contiguous()
            fmap2_i = self.pyramid[i][1].permute(0, 2, 3, 1).contiguous()

            coords_i = (coords / 2 ** i).reshape(B, 1, H, W, 2).contiguous()
            corr, = alt_cuda_corr.forward(fmap1_i, fmap2_i, coords_i, r)
            corr_list.append(corr.squeeze(1))

        corr = torch.stack(corr_list, dim=1)
        corr = corr.reshape(B, -1, H, W)
        return corr / torch.sqrt(torch.tensor(dim).float())
