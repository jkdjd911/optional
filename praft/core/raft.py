import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from update import BasicUpdateBlock, SmallUpdateBlock, FlowHead, BasicUpdateBlock_p
from extractor import BasicEncoder, SmallEncoder
from corr import CorrBlock, AlternateCorrBlock
from utils.utils import bilinear_sampler, coords_grid, upflow8
from addtional import flow_attn_fmap1, fmap1_attn

try:
    autocast = torch.cuda.amp.autocast
except:
    # dummy autocast for PyTorch < 1.6
    class autocast:  # 自动混合精度（AMP）保持几乎相同的模型精度的同时提高性能和减少内存使用量。
        def __init__(self, enabled):
            pass

        def __enter__(self):
            pass

        def __exit__(self, *args):
            pass


class RAFT(nn.Module):
    def __init__(self, args):
        super(RAFT, self).__init__()
        self.args = args

        self.hidden_dim = hdim = 128
        self.context_dim = cdim = 128
        args.corr_levels = 4
        args.corr_radius = 4

        if 'dropout' not in self.args:
            self.args.dropout = 0

        if 'alternate_corr' not in self.args:
            self.args.alternate_corr = False

        # feature network, context network, and update block

        # 初始化主干网络
        self.fnet = BasicEncoder(output_dim=256, norm_fn='instance', dropout=args.dropout)
        self.cnet = BasicEncoder(output_dim=hdim + cdim, norm_fn='batch', dropout=args.dropout)
        # self.update_block = BasicUpdateBlock(self.args, hidden_dim=hdim)
        # self.update_block_s = SmallUpdateBlock(self.args, hidden_dim=hdim)
        self.update_block_p = BasicUpdateBlock_p(self.args, hidden_dim=hdim)

        # 类gma模块
        # self.flow_attn = flow_attn(args=self.args, dim=10, heads=1, size=5)
        self.flow_attn_fmap1 = flow_attn_fmap1(args=self.args, dim=128, heads=1, size=7)
        self.fmap1_attn = fmap1_attn(args=self.args, dim=128, size=7)

        self.gamma = nn.Parameter(torch.tensor([0.]))#邻域传播

    def freeze_bn(self):  # 冻结模型中所有批量归一化
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()

    def initialize_flow(self, img):
        """ Flow is represented as difference between two coordinate grids flow = coords1 - coords0"""
        N, C, H, W = img.shape
        coords0 = coords_grid(N, H // 8, W // 8, device=img.device)  # 返回二维特征网格
        coords1 = coords_grid(N, H // 8, W // 8, device=img.device)

        # optical flow computed as difference: flow = coords1 - coords0
        return coords0, coords1

    def upsample_flow(self, flow, mask):
        """ Upsample flow field [H/8, W/8, 2] -> [H, W, 2] using convex combination """
        N, _, H, W = flow.shape
        mask = mask.view(N, 1, 9, 8, 8, H, W)
        mask = torch.softmax(mask, dim=2)

        up_flow = F.unfold(8 * flow, [3, 3], padding=1)
        up_flow = up_flow.view(N, 2, 9, 1, 1, H, W)

        up_flow = torch.sum(mask * up_flow, dim=2)
        up_flow = up_flow.permute(0, 1, 4, 2, 5, 3)
        return up_flow.reshape(N, 2, 8 * H, 8 * W)

    def forward(self, image1, image2, iters=12, flow_init=None, upsample=True, test_mode=False):
        """ Estimate optical flow between pair of frames """

        image1 = 2 * (image1 / 255.0) - 1.0
        image2 = 2 * (image2 / 255.0) - 1.0

        image1 = image1.contiguous()
        image2 = image2.contiguous()

        hdim = self.hidden_dim
        cdim = self.context_dim

        # run the feature network3

        with autocast(enabled=self.args.mixed_precision):
            fmap1, fmap2 = self.fnet([image1, image2])  # 图片到特征

        fmap1 = fmap1.float()
        fmap2 = fmap2.float()

        # corr
        corr_fn = CorrBlock(fmap1, fmap2, radius=self.args.corr_radius)

        # run the context network
        with autocast(enabled=self.args.mixed_precision):
            cnet = self.cnet(image1)  # context
            net, inp = torch.split(cnet, [hdim, cdim], dim=1)
            net = torch.tanh(net)
            inp = torch.relu(inp)

        coords0, coords1 = self.initialize_flow(image1)

        # 初始光流

        flow_predictions = []
        for itr in range(iters):  # 迭代
            coords1 = coords1.detach()
            corr = corr_fn(coords1)  # index correlation volume
            flow = coords1 - coords0

            #fmap1
            q_fmap, aggregate_k_fmap = self.fmap1_attn(inp)  # q,k,b c 7*7 h w

            #邻域flow
            flow_p1 = corr_fn(coords0, flow, q_fmap, aggregate_k_fmap, self.gamma, filter_size=7)#提供版本有fmap1版本
            #flow_p1 = corr_fn(coords0, flow, self.gamma, filter_size=7) #无fmap1版本
            #滤波器flow
            flow_p2 = self.flow_attn_fmap1(flow, inp, q_fmap, aggregate_k_fmap)#inp提供fmap1操作维度


            #邻域corr
            coords1_p1 = flow_p1 + coords0
            corr_p1 = corr_fn(coords1_p1)  # 流传播采点范围

            # 滤波器corr
            coords1_p2 = flow_p2 + coords0
            corr_p2 = corr_fn(coords1_p2)  # 流传播采点范围

            # 流传播gru
            with autocast(enabled=self.args.mixed_precision):
                net, up_mask, delta_flow = self.update_block_p(net, inp, corr, flow, corr_p1, flow_p1, corr_p2, flow_p2)  # gru_p

            # with autocast(enabled=self.args.mixed_precision):
            # net, up_mask, delta_flow = self.update_block(net, inp, corr, flow)#gru

            # F(t+1) = F(t) + \Delta(t)
            coords1 = coords1 + delta_flow

            # upsample predictions
            if up_mask is None:
                flow_up = upflow8(coords1 - coords0)
            else:
                flow_up = self.upsample_flow(coords1 - coords0, up_mask)

            flow_predictions.append(flow_up)

        if test_mode:
            return coords1 - coords0, flow_up

        return flow_predictions
