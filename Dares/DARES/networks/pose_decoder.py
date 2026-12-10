from __future__ import absolute_import, division, print_function

import torch
import torch.nn as nn
from collections import OrderedDict


class PoseDecoder(nn.Module):
    def __init__(self, num_ch_enc, num_input_features, num_frames_to_predict_for=None, stride=1):
        super(PoseDecoder, self).__init__()

        self.num_ch_enc = num_ch_enc
        self.num_input_features = num_input_features

        if num_frames_to_predict_for is None:
            num_frames_to_predict_for = num_input_features - 1
        self.num_frames_to_predict_for = num_frames_to_predict_for

        self.convs = OrderedDict()
        self.convs[("squeeze")] = nn.Conv2d(self.num_ch_enc[-1], 256, 1)
        self.convs[("pose", 0)] = nn.Conv2d(num_input_features * 256, 256, 3, stride, 1)
        self.convs[("pose", 1)] = nn.Conv2d(256, 256, 3, stride, 1)
        self.convs[("pose", 2)] = nn.Conv2d(256, 6 * num_frames_to_predict_for, 1)

        self.relu = nn.ReLU()

        self.net = nn.ModuleList(list(self.convs.values()))

    def forward(self, input_features):
        last_features = [f[-1] for f in input_features] #取编码器最高层特征

        cat_features = [self.relu(self.convs["squeeze"](f)) for f in last_features] # 将编码器最高层特征通过squeeze卷积层处理,squeeze卷积压到256通道,再两个3*3卷积
        cat_features = torch.cat(cat_features, 1)

        out = cat_features
        for i in range(3):
            out = self.convs[("pose", i)](out)
            if i != 2:
                out = self.relu(out)

        out = out.mean(3).mean(2) #全局平均池化--把H,W两个空间维各自求平均,丢弃位置细节,得到"整张图概括"

        out = 0.001*out.view(-1, self.num_frames_to_predict_for, 1, 6) # 0.001是缩放因子,把输出的6维运动参数缩小,防止训练初期梯度爆炸,view(-1, self.num_frames_to_predict_for, 1, 6)把out变成(batch_size,num_frames_to_predict_for,1,6),其中1是为了和后续的pose网络输出维度一致,缩放并整形
        #0.001的作用:让初始输出接近 0，也就是初始位姿近似 “相机没动”（单位阵），训练起步稳定
        axisangle = out[..., :3]  #前3个:旋转,轴角表示
        translation = out[..., 3:] # 后3个:平移,位移向量

        return axisangle, translation
