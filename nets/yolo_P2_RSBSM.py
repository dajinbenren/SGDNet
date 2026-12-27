import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
from matplotlib import pyplot as plt
import time
import torchvision.transforms as transforms

from nets.backbone import Backbone, C2f, Conv
from nets.yolo_training import weights_init
from utils.utils_bbox import make_anchors
from nets.CreativePoints import *
from nets.fusion import RSBSM

def fuse_conv_and_bn(conv, bn):
    fusedconv = nn.Conv2d(conv.in_channels,
                          conv.out_channels,
                          kernel_size=conv.kernel_size,
                          stride=conv.stride,
                          padding=conv.padding,
                          dilation=conv.dilation,
                          groups=conv.groups,
                          bias=True).requires_grad_(False).to(conv.weight.device)
    w_conv = conv.weight.clone().view(conv.out_channels, -1)
    w_bn = torch.diag(bn.weight.div(torch.sqrt(bn.eps + bn.running_var)))
    fusedconv.weight.copy_(torch.mm(w_bn, w_conv).view(fusedconv.weight.shape))
    b_conv = torch.zeros(conv.weight.size(0), device=conv.weight.device) if conv.bias is None else conv.bias
    b_bn = bn.bias - bn.weight.mul(bn.running_mean).div(torch.sqrt(bn.running_var + bn.eps))
    fusedconv.bias.copy_(torch.mm(w_bn, b_conv.reshape(-1, 1)).reshape(-1) + b_bn)
    return fusedconv


class DFL(nn.Module):
    def __init__(self, c1=16):
        super().__init__()
        self.conv = nn.Conv2d(c1, 1, 1, bias=False).requires_grad_(False)
        x = torch.arange(c1, dtype=torch.float)
        self.conv.weight.data[:] = nn.Parameter(x.view(1, c1, 1, 1))
        self.c1 = c1

    def forward(self, x):
        b, c, a = x.shape
        return self.conv(x.view(b, 4, self.c1, a).transpose(2, 1).softmax(1)).view(b, 4, a)


# ---------------------------------------------------#
#   YoloBody - 消融实验 Model C: Baseline + P2 + RSBSM
# ---------------------------------------------------#
class YoloBody(nn.Module):
    def __init__(self, input_shape, num_classes, phi, pretrained=False):
        super(YoloBody, self).__init__()
        depth_dict = {'n': 0.33, 's': 0.33, 'm': 0.67, 'l': 1.00, 'x': 1.00, }
        width_dict = {'n': 0.25, 's': 0.50, 'm': 0.75, 'l': 1.00, 'x': 1.25, }
        deep_width_dict = {'n': 1.00, 's': 1.00, 'm': 0.75, 'l': 0.50, 'x': 0.50, }
        dep_mul, wid_mul, deep_mul = depth_dict[phi], width_dict[phi], deep_width_dict[phi]

        base_channels = int(wid_mul * 64)
        self.base_channels = int(wid_mul * 64)
        base_depth = max(round(dep_mul * 3), 1)
        self.backbone = Backbone(base_channels, base_depth, deep_mul, phi, pretrained=pretrained)

        # ========== 1. 定义 4 个尺度的通道数 ==========
        self.c2 = base_channels * 2                 # P2
        self.c3 = base_channels * 4                 # P3
        self.c4 = base_channels * 8                 # P4
        self.c5 = int(base_channels * 16 * deep_mul)# P5

        # ---------------- 上采样 ----------------
        self.upsample_p5 = CARAFE(self.c5, self.c5)
        self.upsample_p4 = CARAFE(self.c4, self.c4)
        self.upsample_p3 = CARAFE(self.c3, self.c3)

        # ====================  RSBSM 语义引导背景抑制 ====================
        # P3 被 P4 上采样特征引导 (P4 包含了 P5 的语义，且分辨率对齐 P3)
        self.rsbsm_p3 = RSBSM(c_shallow=self.c3, c_deep=self.c4)
        # P2 被 P3 上采样特征引导 (P3 包含了 P4/P5 的语义，且分辨率对齐 P2)
        self.rsbsm_p2 = RSBSM(c_shallow=self.c2, c_deep=self.c3)
        # =================================================================

        # ---------------- FPN 自顶向下融合 ----------------
        self.conv3_for_upsample1 = ACmix(self.c5 + self.c4, self.c4)
        self.conv3_for_upsample2 = ACmix(self.c4 + self.c3, self.c3)
        self.conv3_for_upsample3 = ACmix(self.c3 + self.c2, self.c2)

        # ---------------- PAN 自底向上融合 ----------------
        self.down_sample0 = Conv(self.c2, self.c2, 3, 2)
        self.conv3_for_downsample0 = ACmix(self.c2 + self.c3 + self.c3, self.c3)

        self.down_sample1 = Conv(self.c3, self.c3, 3, 2)
        self.conv3_for_downsample1 = ACmix(self.c3 + self.c4 + self.c4, self.c4)

        self.down_sample2 = Conv(self.c4, self.c4, 3, 2)
        self.conv3_for_downsample2 = ACmix(self.c4 + self.c5, self.c5)

        # ========== 2. 头部输出配置 (4个检测头) ==========
        ch = [self.c2, self.c3, self.c4, self.c5]
        self.shape = None
        self.nl = len(ch)

        self.stride = torch.tensor([256 / x.shape[-2] for x in self.backbone.forward(torch.zeros(1, 3, 256, 256))])
        self.reg_max = 16
        self.no = num_classes + self.reg_max * 4
        self.num_classes = num_classes

        c2, c3 = max((16, ch[0] // 4, self.reg_max * 4)), max(ch[0], num_classes)
        self.cv2 = nn.ModuleList(nn.Sequential(Conv(x, c2, 3), Conv(c2, c2, 3), nn.Conv2d(c2, 4 * self.reg_max, 1)) for x in ch)
        self.cv3 = nn.ModuleList(nn.Sequential(Conv(x, c3, 3), Conv(c3, c3, 3), nn.Conv2d(c3, num_classes, 1)) for x in ch)

        if not pretrained:
            weights_init(self)
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()

    def fuse(self):
        print('Fusing layers... ')
        for m in self.modules():
            if type(m) is Conv and hasattr(m, 'bn'):
                m.conv = fuse_conv_and_bn(m.conv, m.bn)
                delattr(m, 'bn')
                m.forward = m.forward_fuse
        return self

    def parallel_fpn(self, feat0, feat1, feat2, feat3):
        # ================ 自顶向下 ================
        # P5 -> P4
        P5_upsample = self.upsample_p5(feat3)
        P4 = torch.cat([P5_upsample, feat2], 1)
        P4 = self.conv3_for_upsample1(P4)

        # P4 -> P3
        P4_upsample = self.upsample_p4(P4)

        # 传入 P4_upsample，分辨率完全对齐 P3
        feat1_clean = self.rsbsm_p3(feat1, P4_upsample)
        P3 = torch.cat([P4_upsample, feat1_clean], 1)
        P3 = self.conv3_for_upsample2(P3)

        # P3 -> P2
        P3_upsample = self.upsample_p3(P3)

        # 传入 P3_upsample，分辨率完全对齐 P2
        feat0_clean = self.rsbsm_p2(feat0, P3_upsample)
        P2 = torch.cat([P3_upsample, feat0_clean], 1)
        P2 = self.conv3_for_upsample3(P2)

        # ================ 自底向上 ================
        P2_downsample = self.down_sample0(P2)
        P3_out = torch.cat([P2_downsample, P3], 1)
        P3_out = torch.cat([P3_out, feat1], 1)
        P3_out = self.conv3_for_downsample0(P3_out)

        P3_downsample = self.down_sample1(P3_out)
        P4_out = torch.cat([P3_downsample, P4], 1)
        P4_out = torch.cat([P4_out, feat2], 1)
        P4_out = self.conv3_for_downsample1(P4_out)

        P4_downsample = self.down_sample2(P4_out)
        P5_out = torch.cat([P4_downsample, feat3], 1)
        P5_out = self.conv3_for_downsample2(P5_out)

        shape = P2.shape
        return [P2, P3_out, P4_out, P5_out, shape]

    def forward(self, x):
        feat0, feat1, feat2, feat3 = self.backbone.forward(x)

        x = self.parallel_fpn(feat0, feat1, feat2, feat3)
        shape = x[-1]
        x = x[:-1]  # x 此时是 [P2, P3_out, P4_out, P5_out] 的列表


        # 为 4 个检测头分配卷积
        for i in range(self.nl):
            x[i] = torch.cat((self.cv2[i](x[i]), self.cv3[i](x[i])), 1)

        if self.shape != shape:
            self.anchors, self.strides = (x.transpose(0, 1) for x in make_anchors(x, self.stride, 0.5))
            self.shape = shape

        box, cls = torch.cat([xi.view(shape[0], self.no, -1) for xi in x], 2).split(
            (self.reg_max * 4, self.num_classes), 1)
        dbox = self.dfl(box)
        return dbox, cls, x, self.anchors.to(dbox.device), self.strides.to(dbox.device)