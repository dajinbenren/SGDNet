# nets/fusion.py
import torch
import torch.nn as nn
from nets.backbone import Conv


class RSBSM(nn.Module):
    """
    Remote Sensing Background Suppression Module (遥感背景抑制模块)
    用深层语义反向引导浅层特征，压制背景纹理，增强小目标显著性
    """

    def __init__(self, c_shallow, c_deep):
        super(RSBSM, self).__init__()
        # 1. 浅层分支：局部纹理增强 (使用 DW 空洞卷积，感受野大但参数极少)
        self.texture_enhance = nn.Sequential(
            nn.Conv2d(c_shallow, c_shallow, 3, padding=2, dilation=2, groups=c_shallow, bias=False),
            nn.GroupNorm(32, c_shallow),
            nn.SiLU()
        )

        # 2. 深层分支：语义提取与通道对齐
        self.deep_align = nn.Sequential(
            nn.Conv2d(c_deep, c_shallow, 1, bias=False),
            nn.GroupNorm(32, c_shallow)
        )

        # 3. 语义引导门控
        # 将深层和浅层特征 concat，生成空间-通道联合注意力掩码
        self.gate = nn.Sequential(
            nn.Conv2d(c_shallow * 2, c_shallow // 4, 1, bias=False),
            nn.GroupNorm(8, c_shallow // 4),
            nn.SiLU(),
            nn.Conv2d(c_shallow // 4, c_shallow, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x_shallow, x_deep):
        """
        x_shallow: P2 或 P3 特征
        x_deep: 对齐分辨率的 P4 或 P5 特征 (需在上采样后传入)
        """
        # a. 增强浅层局部纹理
        shallow_tex = self.texture_enhance(x_shallow)

        # b. 提取深层语义
        deep_sem = self.deep_align(x_deep)

        # c. 计算联合门控权重
        # 深层语义告诉网络"哪里有目标"，浅层纹理告诉网络"边缘在哪里"
        joint_feat = torch.cat([shallow_tex, deep_sem], dim=1)
        attention_mask = self.gate(joint_feat)  # 值域在 [0, 1]

        # d. 自适应加权与残差连接
        # attention_mask 会压制背景(0)，放大目标(1)
        out = shallow_tex * attention_mask

        # 原浅层特征加上被语义"清洗"过的细节特征
        return x_shallow + out


class LightHead(nn.Module):
    """
    轻量检测头：通道压缩 + 标准卷积

    不改卷积类型，只压通道数
    回归精度不受影响，参数量大幅下降
    """
    def __init__(self, channels, num_classes, reg_max=16, compress_ratio=2, use_gn=False):
        super().__init__()
        mid = channels // compress_ratio  # 通道减半

        # 共享压缩层：1×1 Conv 压通道
        self.squeeze = nn.Conv2d(channels, mid, 1, bias=False)

        # 回归分支：标准 3×3 Conv（保留回归精度）
        self.reg = nn.Sequential(
            nn.Conv2d(mid, mid, 3, padding=1, bias=False),
            nn.GroupNorm(32, mid) if use_gn else nn.BatchNorm2d(mid),
            nn.SiLU(),
            nn.Conv2d(mid, 4 * reg_max, 1)
        )

        # 分类分支
        self.cls = nn.Sequential(
            nn.Conv2d(mid, mid, 3, padding=1, bias=False),
            nn.GroupNorm(32, mid) if use_gn else nn.BatchNorm2d(mid),
            nn.SiLU(),
            nn.Conv2d(mid, num_classes, 1)
        )

    def forward(self, x):
        x = self.squeeze(x)
        return torch.cat([self.reg(x), self.cls(x)], dim=1)

class RepLightHead(nn.Module):
    """
    轻量化解耦检测头
    使用深度可分离卷积，大幅削减 P2 庞大分辨率带来的参数量与过拟合风险
    """
    def __init__(self, channels, num_classes, reg_max=16):
        super(RepLightHead, self).__init__()
        # 回归分支 (DW + PW)
        self.reg = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False), # DW
            nn.Conv2d(channels, channels, 1, bias=False), # PW
            nn.GroupNorm(32, channels),
            nn.SiLU(),
            nn.Conv2d(channels, 4 * reg_max, 1)
        )
        # 分类分支 (DW + PW)
        self.cls = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False), # DW
            nn.Conv2d(channels, channels, 1, bias=False), # PW
            nn.GroupNorm(32, channels),
            nn.SiLU(),
            nn.Conv2d(channels, num_classes, 1)
        )

    def forward(self, x):
        return torch.cat([self.reg(x), self.cls(x)], dim=1)