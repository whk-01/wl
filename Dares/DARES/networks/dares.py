from transformers import AutoImageProcessor, AutoModelForDepthEstimation, DepthAnythingForDepthEstimation
import torch
from torchvision import transforms
import numpy as np
from PIL import Image
import requests
import matplotlib.pyplot as plt
import os
import torch.nn as nn
import math
from torch.nn.parameter import Parameter

class _LoRA_qkv(nn.Module):
    """In Dinov2 it is implemented as
    self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
    B, N, C = x.shape
    qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    """

    def __init__(
            self,
            w: nn.Module,
            linear_a: nn.Module,
            linear_b: nn.Module
    ):
        super().__init__()
        self.w = w
        self.linear_a = linear_a
        self.linear_b = linear_b
        self.dim = w.in_features #384

    def forward(self, x):
        W = self.w(x) #原始输出(B,N,384)
        residual = W.clone()
        deltaW = self.linear_b(self.linear_a(x)) #旁路增量(B,N,384)

        W += deltaW
        return W

class DepthAnythingDepthEstimationHead(nn.Module):

    def __init__(self, model_head):
        super().__init__()
        self.conv1 = model_head.conv1
        self.conv2 = model_head.conv2
        self.activation1 = nn.ReLU()
        self.conv3 = model_head.conv3
        self.activation2 = nn.Sigmoid()

    def forward(self, hidden_states, height, width):
        predicted_depth = self.conv1(hidden_states) #降到一半通道
        predicted_depth = nn.functional.interpolate(
            predicted_depth,
            (int(height), int(width)),
            mode="bilinear",
            align_corners=True,
        )
        predicted_depth = self.conv2(predicted_depth)
        predicted_depth = self.activation1(predicted_depth) #ReLU
        predicted_depth = self.conv3(predicted_depth) #->1通道
        predicted_depth = self.activation2(predicted_depth)#Sigmoid
        return predicted_depth
        #关键设计:先降通道->再插值到目标尺寸->再卷积->Sigmoid,这样可以让网络先学习到全局特征,再恢复到原始尺寸,最后输出深度图,而不是直接输出深度图,这样可以提高深度估计的准确性和鲁棒性
class LoRAInitializer:
    def __init__(self, model, r=[14,14,12,12,10,10,8,8,8,8,8,8], lora=['q', 'v']):
        self.model = model
        self.r = r
        self.lora = lora
        self.w_As = []
        self.w_Bs = []
        self.initialize_lora()

    def initialize_lora(self):
        for param in self.model.backbone.parameters():
            param.requires_grad = False

        for t_layer_i, blk in enumerate(self.model.backbone.encoder.layer):
            dim = blk.attention.attention.query.in_features

            if 'q' in self.lora:
                w_q = blk.attention.attention.query
                w_a_linear_q = nn.Linear(dim, self.r[t_layer_i], bias=False)
                w_b_linear_q = nn.Linear(self.r[t_layer_i], dim, bias=False)
                self.w_As.append(w_a_linear_q)
                self.w_Bs.append(w_b_linear_q)
                blk.attention.attention.query = _LoRA_qkv(w_q, w_a_linear_q, w_b_linear_q)

            if 'v' in self.lora:
                w_v = blk.attention.attention.value
                w_a_linear_v = nn.Linear(dim, self.r[t_layer_i], bias=False)
                w_b_linear_v = nn.Linear(self.r[t_layer_i], dim, bias=False)
                self.w_As.append(w_a_linear_v)
                self.w_Bs.append(w_b_linear_v)
                blk.attention.attention.value = _LoRA_qkv(w_v, w_a_linear_v, w_b_linear_v)

            if 'k' in self.lora:
                w_k = blk.attention.attention.key
                w_a_linear_k = nn.Linear(dim, self.r[t_layer_i], bias=False)
                w_b_linear_k = nn.Linear(self.r[t_layer_i], dim, bias=False)
                self.w_As.append(w_a_linear_k)
                self.w_Bs.append(w_b_linear_k)
                blk.attention.attention.key = _LoRA_qkv(w_k, w_a_linear_k, w_b_linear_k)

        self.reset_parameters()
        print("LoRA params initialized!")

    def reset_parameters(self):
        for w_A in self.w_As:
            nn.init.kaiming_uniform_(w_A.weight, a=math.sqrt(5))# A用Kaiming初始化,用于卷积层和全连接层的权重初始化,可以帮助网络更快地收敛,避免梯度消失或爆炸的问题
        for w_B in self.w_Bs:
            nn.init.zeros_(w_B.weight)


class DARES(nn.Module):
    def __init__(self, r = [14,14,12,12,10,10,8,8,8,8,8,8], lora = ['q', 'v']):
        super(DARES, self).__init__()
        model = DepthAnythingForDepthEstimation.from_pretrained(
            "/media/ubuntu/cdb918a9-e3b3-40a1-bf0e-97b8b44001ca/WL/Dares/weights/Depth-Anything-V2-Small-hf",
            local_files_only=True,
        )
        self.r = r
        self.lora = lora
        self.config = model.config
        self.backbone = model.backbone #DINOV2 ViT-S/14

        # Initialize LoRA parameters
        self.lora_initializer = LoRAInitializer(model, r, lora)

        self.neck = model.neck #DPT式重采样+特征融合
        model_head = model.head
        self.head = DepthAnythingDepthEstimationHead(model_head)
        model.post_init()

    def save_parameters(self, filename: str) -> None:
        r"""Only safetensors is supported now.

        pip install safetensor if you do not have one installed yet.

        save both lora and fc parameters.
        """

        assert filename.endswith(".pt") or filename.endswith('.pth')

        num_layer = len(self.w_As)  # actually, it is half
        a_tensors = {f"w_a_{i:03d}": self.w_As[i].weight for i in range(num_layer)}
        b_tensors = {f"w_b_{i:03d}": self.w_Bs[i].weight for i in range(num_layer)}
        decode_head_tensors = {}

        # save prompt encoder, only `state_dict`, the `named_parameter` is not permitted
        if isinstance(self.decode_head, torch.nn.DataParallel) or isinstance(self.decode_head, torch.nn.parallel.DistributedDataParallel):
            state_dict = self.decode_head.module.state_dict()
        else:
            state_dict = self.decode_head.state_dict()
        for key, value in state_dict.items():
            decode_head_tensors[key] = value

        merged_dict = {**a_tensors, **b_tensors, **decode_head_tensors}
        torch.save(merged_dict, filename)

        print('saved lora parameters to %s.' % filename)

    def load_parameters(self, filename: str, device: str) -> None:
        r"""Only safetensors is supported now.

        pip install safetensor if you do not have one installed yet.\

        load both lora and fc parameters.
        """

        assert filename.endswith(".pt") or filename.endswith('.pth')

        state_dict = torch.load(filename, map_location=device)

        for i, w_A_linear in enumerate(self.w_As): # 这个循环遍历了所有的w_A线性层，并将它们的权重从state_dict中加载到模型中。具体来说，对于每个w_A线性层，它会根据索引i构建一个键名saved_key，然后从state_dict中获取对应的权重张量saved_tensor，最后将这个张量赋值给w_A线性层的权重。
            saved_key = f"w_a_{i:03d}"
            saved_tensor = state_dict[saved_key]
            w_A_linear.weight = Parameter(saved_tensor)

        for i, w_B_linear in enumerate(self.w_Bs):
            saved_key = f"w_b_{i:03d}"
            saved_tensor = state_dict[saved_key]
            w_B_linear.weight = Parameter(saved_tensor)

        decode_head_dict = self.decode_head.state_dict()
        decode_head_keys = decode_head_dict.keys()

        # load decode head
        decode_head_keys = [k for k in decode_head_keys]
        decode_head_values = [state_dict[k] for k in decode_head_keys]
        decode_head_new_state_dict = {k: v for k, v in zip(decode_head_keys, decode_head_values)}
        decode_head_dict.update(decode_head_new_state_dict)

        self.decode_head.load_state_dict(decode_head_dict)

        print('loaded lora parameters from %s.' % filename)

    def forward(self, pixel_values):
        outputs = self.backbone.forward_with_filtered_kwargs(
            pixel_values, output_hidden_states=None, output_attentions=None
        )
        hidden_states = outputs.feature_maps
        _, _, height, width = pixel_values.shape #256,320
        patch_size = self.config.patch_size #14
        patch_height = height // patch_size #256//14=18
        patch_width = width // patch_size #320//14=22
        hidden_states = self.neck(hidden_states, patch_height, patch_width)
        outputs = {}
        outputs[("disp", 0)] = self.head(hidden_states[3], height, width)
        outputs[("disp", 1)] = self.head(hidden_states[2], height/2, width/2)
        outputs[("disp", 2)] = self.head(hidden_states[1], height/4, width/4)
        outputs[("disp", 3)] = self.head(hidden_states[0], height/8, width/8)
        return outputs


#总结:head主要实现的是将backbone输出的特征图进行卷积和插值操作，最终输出深度图。head的设计包括以下几个关键步骤：
#1. 卷积操作：head包含三个卷积层，分别是conv1、conv2和conv3。conv1用于将输入的特征图通道数降低到一半，conv2用于进一步处理特征图，conv3用于将特征图的通道数降到1，以便输出深度图。
#2. 插值操作：在conv1之后，head会对特征图进行插值操作，将其调整到与输入图像相同的空间尺寸。这是通过使用双线性插值实现的，确保输出深度图与输入图像具有相同的分辨率。
#3. 激活函数：head使用ReLU激活函数对conv2的输出进行非线性变换，以增加模型的表达能力。最后，使用Sigmoid激活函数对conv3的输出进行归一化，将深度值限制在0到1之间。
# neck主要实现的是将backbone输出的多尺度特征图进行融合和重采样，最终输出统一尺寸的特征图。neck的设计包括以下几个关键步骤：
#1. 多尺度特征融合：neck接收来自backbone的多尺度特征图，并通过卷积操作将它们融合在一起。这有助于捕捉不同尺度的上下文信息，从而提高深度估计的准确性。
#2. 重采样操作：neck对融合后的特征图进行重采样，使其具有统一的空间尺寸。这是通过使用上采样和下采样操作实现的，确保输出特征图在空间上与输入图像对齐。
#3. 输出特征图：neck最终输出一个统一尺寸的特征图，该特征图将被传递给head进行深度估计。通过融合多尺度特征和重采样操作，neck能够提供丰富的上下文信息，从而提高深度估计的性能。
#backbone主要实现的是从输入图像中提取多尺度特征图，这些特征图包含了丰富的上下文信息，有助于后续的深度估计。backbone的设计包括以下几个关键步骤：
#1. 特征提取：backbone使用卷积神经网络（CNN）或视觉变换器（ViT）等架构，从输入图像中提取多尺度特征图。这些特征图在不同的空间尺度上捕捉了图像的局部和全局信息，有助于深度估计任务。
#2. 多尺度特征输出：backbone输出多个尺度的特征图，这些特征图被传递给neck进行融合和重采样。通过提供多尺度特征，backbone能够捕捉不同尺度的上下文信息，从而提高深度估计的准确性。
#3. 预训练权重：backbone通常使用在大规模数据集上预训练的权重，以便在深度估计任务中获得更好的性能。  
