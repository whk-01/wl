from __future__ import absolute_import, division, print_function

import time
import json
import datasets
import networks
from networks import DARES
import numpy as np
import torch.optim as optim
import torch.nn as nn

from utils import *
from layers import *
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
from torchmetrics.image import MultiScaleStructuralSimilarityIndexMeasure
import os

script_path = os.path.abspath(__file__)

root_dir = os.path.dirname(script_path)


class Trainer:
    def __init__(self, options):
        self.opt = options
        self.log_path = os.path.join(self.opt.log_dir, self.opt.model_name)

        # checking height and width are multiples of 32
        assert self.opt.height % 32 == 0, "'height' must be a multiple of 32"
        assert self.opt.width % 32 == 0, "'width' must be a multiple of 32"

        self.models = {}  
        self.parameters_to_train = []  
        self.parameters_to_train_0 = []

        self.device = torch.device("cpu" if self.opt.no_cuda else "cuda")

        self.num_scales = len(self.opt.scales)  # 4
        self.num_input_frames = len(self.opt.frame_ids)  # 3
        self.num_pose_frames = 2 if self.opt.pose_model_input == "pairs" else self.num_input_frames  # 2

        assert self.opt.frame_ids[0] == 0, "frame_ids must start with 0"

        self.use_pose_net = not (self.opt.use_stereo and self.opt.frame_ids == [0])

        if self.opt.use_stereo:
            self.opt.frame_ids.append("s")

        self.models["depth_model"] = DARES()
        
        self.models["depth_model"].to(self.device)
        self.parameters_to_train += list(filter(lambda p: p.requires_grad, self.models["depth_model"].parameters()))

        self.models["position_encoder"] = networks.ResnetEncoder(
            self.opt.num_layers, self.opt.weights_init == "pretrained", num_input_images=2)  # 18
        
        self.models["position_encoder"].load_state_dict(torch.load(os.path.join(root_dir ,"af_sfmlearner_weights" ,"position_encoder.pth")))
        self.models["position_encoder"].to(self.device)
        self.parameters_to_train_0 += list(self.models["position_encoder"].parameters())

        self.models["position"] = networks.PositionDecoder(
            self.models["position_encoder"].num_ch_enc, self.opt.scales)
        self.models["position"].load_state_dict(torch.load(os.path.join(root_dir ,"af_sfmlearner_weights" ,"position.pth")))
        
        self.models["position"].to(self.device)
        self.parameters_to_train_0 += list(self.models["position"].parameters())

        self.models["transform_encoder"] = networks.ResnetEncoder(
            self.opt.num_layers, self.opt.weights_init == "pretrained", num_input_images=2)  # 18
        self.models["transform_encoder"].load_state_dict(torch.load(os.path.join(root_dir ,"af_sfmlearner_weights" ,"transform_encoder.pth")))
        self.models["transform_encoder"].to(self.device)
        self.parameters_to_train += list(self.models["transform_encoder"].parameters())

        self.models["transform"] = networks.TransformDecoder(
            self.models["transform_encoder"].num_ch_enc, self.opt.scales)
        self.models["transform"].load_state_dict(torch.load(os.path.join(root_dir ,"af_sfmlearner_weights" ,"transform.pth")))
        self.models["transform"].to(self.device)
        self.parameters_to_train += list(self.models["transform"].parameters())

        if self.use_pose_net:

            if self.opt.pose_model_type == "separate_resnet":
                pose_encoder_path = os.path.join(root_dir, "af_sfmlearner_weights", "pose_encoder.pth")
                pose_decoder_path = os.path.join(root_dir, "af_sfmlearner_weights", "pose.pth")
                self.models["pose_encoder"] = networks.ResnetEncoder(
                    self.opt.num_layers,
                    self.opt.weights_init == "pretrained",
                    num_input_images=self.num_pose_frames)
                self.models["pose_encoder"].load_state_dict(torch.load(pose_encoder_path))
                self.models["pose_encoder"].to(self.device)
                self.parameters_to_train += list(self.models["pose_encoder"].parameters())

                self.models["pose"] = networks.PoseDecoder(
                    self.models["pose_encoder"].num_ch_enc,
                    num_input_features=1,
                    num_frames_to_predict_for=2)
                
                self.models["pose"].load_state_dict(torch.load(pose_decoder_path))
            elif self.opt.pose_model_type == "shared":
                self.models["pose"] = networks.PoseDecoder(
                    self.models["encoder"].num_ch_enc, self.num_pose_frames)
                self.models["pose"].load_state_dict(torch.load(pose_decoder_path))

            elif self.opt.pose_model_type == "posecnn":
                self.models["pose"] = networks.PoseCNN(
                    self.num_input_frames if self.opt.pose_model_input == "all" else 2)
                self.models["pose"].load_state_dict(torch.load(pose_decoder_path))

            self.models["pose"].to(self.device)
            self.parameters_to_train += list(self.models["pose"].parameters())

        if self.opt.predictive_mask:
            assert self.opt.disable_automasking, \
                "When using predictive_mask, please disable automasking with --disable_automasking"

            # Our implementation of the predictive masking baseline has the the same architecture
            # as our depth decoder. We predict a separate mask for each source frame.
            print('CHECK: self.opt.predictive_mask')
            self.models["predictive_mask"] = networks.DepthDecoder(
                self.models["encoder"].num_ch_enc, self.opt.scales,
                num_output_channels=(len(self.opt.frame_ids) - 1))
            self.models["predictive_mask"].to(self.device)
            self.parameters_to_train += list(self.models["predictive_mask"].parameters())
        else:
            print('CHECK: NO self.opt.predictive_mask')

        self.model_optimizer = optim.Adam(self.parameters_to_train, self.opt.learning_rate)
        self.model_lr_scheduler = optim.lr_scheduler.StepLR(
            self.model_optimizer, self.opt.scheduler_step_size, 0.1)
        self.model_optimizer_0 = optim.Adam(self.parameters_to_train_0, 1e-4)
        self.model_lr_scheduler_0 = optim.lr_scheduler.StepLR(
            self.model_optimizer_0, self.opt.scheduler_step_size, 0.1)

        if self.opt.load_weights_folder is not None:
            self.load_model()

        print("Training model named:\n  ", self.opt.model_name)
        print("Models and tensorboard events files are saved to:\n  ", self.opt.log_dir)
        print("Training is using:\n  ", self.device)

        # data
        datasets_dict = {"endovis": datasets.SCAREDRAWDataset}
        self.dataset = datasets_dict[self.opt.dataset]

        fpath = os.path.join(os.path.dirname(__file__), "splits", self.opt.split, "{}_files.txt")
        train_filenames = readlines(fpath.format("train"))
        val_filenames = readlines(fpath.format("val"))
        img_ext = '.png'  

        num_train_samples = len(train_filenames)
        self.num_total_steps = num_train_samples // self.opt.batch_size * self.opt.num_epochs

        train_dataset = self.dataset(
            self.opt.data_path, train_filenames, self.opt.height, self.opt.width,
            self.opt.frame_ids, 4, is_train=True, img_ext=img_ext)
        self.train_loader = DataLoader(
            train_dataset, self.opt.batch_size, True,
            num_workers=self.opt.num_workers, pin_memory=True, drop_last=True)
        val_dataset = self.dataset(
            self.opt.data_path, val_filenames, self.opt.height, self.opt.width,
            self.opt.frame_ids, 4, is_train=False, img_ext=img_ext)
        self.val_loader = DataLoader(
            val_dataset, self.opt.batch_size, False,
            num_workers=1, pin_memory=True, drop_last=True)
        self.val_iter = iter(self.val_loader)

        self.writers = {}
        for mode in ["train", "val"]:
            self.writers[mode] = SummaryWriter(os.path.join(self.log_path, mode))

        if not self.opt.no_ssim:
            self.ms_ssim = MultiScaleStructuralSimilarityIndexMeasure(data_range=1.0)
            self.ms_ssim.to(self.device)

        self.spatial_transform = SpatialTransformer((self.opt.height, self.opt.width))
        self.spatial_transform.to(self.device)

        self.get_occu_mask_backward = get_occu_mask_backward((self.opt.height, self.opt.width))
        self.get_occu_mask_backward.to(self.device)

        self.get_occu_mask_bidirection = get_occu_mask_bidirection((self.opt.height, self.opt.width))
        self.get_occu_mask_bidirection.to(self.device)

        self.backproject_depth = {}
        self.project_3d = {}
        self.position_depth = {}
        
        for scale in self.opt.scales:
            h = self.opt.height // (2 ** scale)
            w = self.opt.width // (2 ** scale)

            self.backproject_depth[scale] = BackprojectDepth(self.opt.batch_size, h, w)
            self.backproject_depth[scale].to(self.device)

            self.project_3d[scale] = Project3D(self.opt.batch_size, h, w)
            self.project_3d[scale].to(self.device)

            self.position_depth[scale] = optical_flow((h, w), self.opt.batch_size, h, w)
            self.position_depth[scale].to(self.device)

        self.depth_metric_names = [
            "de/abs_rel", "de/sq_rel", "de/rms", "de/log_rms", "da/a1", "da/a2", "da/a3"]

        print("Using split:\n  ", self.opt.split)
        print("There are {:d} training items and {:d} validation items\n".format(
            len(train_dataset), len(val_dataset)))

        self.save_opts()

    def set_train_0(self):
        """Convert all models to training mode
        """
        for param in self.models["position_encoder"].parameters():
            param.requires_grad = True
        for param in self.models["position"].parameters():
            param.requires_grad = True

        for param in self.models["depth_model"].parameters():
            param.requires_grad = False
        for param in self.models["pose_encoder"].parameters():
            param.requires_grad = False
        for param in self.models["pose"].parameters():
            param.requires_grad = False
        for param in self.models["transform_encoder"].parameters():
            param.requires_grad = False
        for param in self.models["transform"].parameters():
            param.requires_grad = False

        self.models["position_encoder"].train()
        self.models["position"].train()

        self.models["depth_model"].eval()
        self.models["pose_encoder"].eval()
        self.models["pose"].eval()
        self.models["transform_encoder"].eval()
        self.models["transform"].eval()

    def set_train(self):
        """Convert all models to training mode
        """
        for param in self.models["position_encoder"].parameters():
            param.requires_grad = False
        for param in self.models["position"].parameters():
            param.requires_grad = False

        # for param in self.models["encoder"].parameters():
            # param.requires_grad = True
        for param in self.models["depth_model"].parameters():
            param.requires_grad = True
        for param in self.models["pose_encoder"].parameters():
            param.requires_grad = True
        for param in self.models["pose"].parameters():
            param.requires_grad = True
        for param in self.models["transform_encoder"].parameters():
            param.requires_grad = True
        for param in self.models["transform"].parameters():
            param.requires_grad = True

        self.models["position_encoder"].eval()
        self.models["position"].eval()

        self.models["depth_model"].train()
        self.models["pose_encoder"].train()
        self.models["pose"].train()
        self.models["transform_encoder"].train()
        self.models["transform"].train()
    
    def set_eval(self):
        """Convert all models to testing/evaluation mode
        """
        self.models["depth_model"].eval()
        self.models["transform_encoder"].eval()
        self.models["transform"].eval()
        self.models["pose_encoder"].eval()
        self.models["pose"].eval()

    def train(self):
        """Run the entire training pipeline
        """
        self.epoch = 0
        self.step = 0
        self.start_time = time.time()
        for self.epoch in range(self.opt.num_epochs):
            self.run_epoch()
            if (self.epoch + 1) % self.opt.save_frequency == 0:
                self.save_model()

    def run_epoch(self):
        """Run a single epoch of training and validation
        """

        print("Training")

        for batch_idx, inputs in enumerate(self.train_loader):

            before_op_time = time.time()

            # position
            self.set_train_0()
            _, losses_0 = self.process_batch_0(inputs) # 损失计算
            self.model_optimizer_0.zero_grad()# 梯度清零
            losses_0["loss"].backward()# 反向传播计算梯度
            self.model_optimizer_0.step()# 更新参数

            # depth, pose, transform
            self.set_train()
            outputs, losses = self.process_batch(inputs)
            self.model_optimizer.zero_grad()
            losses["loss"].backward()
            self.model_optimizer.step()

            duration = time.time() - before_op_time

            phase = batch_idx % self.opt.log_frequency == 0

            if phase:

                self.log_time(batch_idx, duration, losses["loss"].cpu().data)
                self.log("train", inputs, outputs, losses)
                # self.val()

            self.step += 1
            
        self.model_lr_scheduler.step()
        self.model_lr_scheduler_0.step()

    def process_batch_0(self, inputs):
        """Pass a minibatch through the network and generate images and losses 将一个小批量通过网络并生成图像和损失
        """
        for key, ipt in inputs.items():
            inputs[key] = ipt.to(self.device)
        #inputs: color_aug, inv_K, K, color, stereo_T
        outputs = {}
        outputs.update(self.predict_poses_0(inputs)) # 输出更新为预测的位姿
        losses = self.compute_losses_0(inputs, outputs)# 将预测的位姿和输入传入计算损失函数

        return outputs, losses

    def predict_poses_0(self, inputs):
        """Predict poses between input frames for monocular sequences.
        """
        outputs = {}
        if self.num_pose_frames == 2:
            pose_feats = {f_i: inputs["color_aug", f_i, 0] for f_i in self.opt.frame_ids} # pose_feats是一个字典，键是frame_ids中的每个帧id，值是对应的增强后的彩色图像张量

            for f_i in self.opt.frame_ids[1:]: # 循环遍历frame_ids中的每个帧id，除了第一个帧id(0)，即[-1, +1]，表示前一帧和后一帧

                if f_i != "s":

                    inputs_all = [pose_feats[f_i], pose_feats[0]]
                    inputs_all_reverse = [pose_feats[0], pose_feats[f_i]]

                    # position
                    position_inputs = self.models["position_encoder"](torch.cat(inputs_all, 1))# 将前一帧和当前帧的图像拼接在一起(把这两个张量沿通道维合并成一个张量)，作为输入传入位置编码器
                    position_inputs_reverse = self.models["position_encoder"](torch.cat(inputs_all_reverse, 1))
                    outputs_0 = self.models["position"](position_inputs)# 将位置编码器的输出传入位置解码器，得到当前帧相对于前一帧的位姿变换
                    outputs_1 = self.models["position"](position_inputs_reverse)# 将位置编码器的输出传入位置解码器，得到前一帧相对于当前帧的位姿变换,这样做是为了计算双向遮挡mask,即当前帧相对于前一帧的位姿变换和前一帧相对于当前帧的位姿变换,可以用来判断哪些像素是可见的,哪些像素是被遮挡的

                    for scale in self.opt.scales:# scale=0,1,2,3 不同fental尺度下的位姿变换,因为位置解码器输出的是多尺度的位姿变换,所以需要对每个尺度的位姿变换进行处理
                        outputs[("position", scale, f_i)] = outputs_0[("position", scale)] # 将位置解码器的输出存储在outputs字典中，键为("position", scale, f_i)，值为当前帧相对于前一帧的位姿变换
                        outputs[("position", "high", scale, f_i)] = F.interpolate(
                            outputs[("position", scale, f_i)], [self.opt.height, self.opt.width], mode="bilinear",
                            align_corners=True)# 将位姿变换上采样到原始图像大小(低分辨率位姿图拉伸到全分辨率,便于统一做几何warp)
                        outputs[("registration", scale, f_i)] = self.spatial_transform(inputs[("color", f_i, 0)],
                                                                                       outputs[(
                                                                                       "position", "high", scale, f_i)])# 将当前帧的图像和上采样后的位姿变换传入空间变换器，得到当前帧在前一帧坐标系下的重投影图像,这里的当前帧是指frame_id为f_i的帧,前一帧是指frame_id为0的帧

                        outputs[("position_reverse", scale, f_i)] = outputs_1[("position", scale)]# 将位置解码器的输出存储在outputs字典中，键为("position_reverse", scale, f_i)，值为前一帧相对于当前帧的位姿变换
                        outputs[("position_reverse", "high", scale, f_i)] = F.interpolate(
                            outputs[("position_reverse", scale, f_i)], [self.opt.height, self.opt.width],
                            mode="bilinear", align_corners=True)# 位姿变换上采样到原始图像大小(低分辨率位姿图拉伸到全分辨率,便于统一做几何warp)
                        outputs[("occu_mask_backward", scale, f_i)], _ = self.get_occu_mask_backward(
                            outputs[("position_reverse", "high", scale, f_i)])# 将前一帧相对于当前帧的位姿变换传入遮挡mask计算器，得到当前帧在前一帧坐标系下的遮挡mask,这里的当前帧是指frame_id为f_i的帧,前一帧是指frame_id为0的帧
                        outputs[("occu_map_bidirection", scale, f_i)] = self.get_occu_mask_bidirection(
                            outputs[("position", "high", scale, f_i)],
                            outputs[("position_reverse", "high", scale, f_i)])# 将当前帧相对于前一帧的位姿变换和前一帧相对于当前帧的位姿变换传入双向遮挡mask计算器，得到当前帧在前一帧坐标系下的双向遮挡mask,这里的当前帧是指frame_id为f_i的帧,前一帧是指frame_id为0的帧

                    # transform
                    transform_input = [outputs[("registration", 0, f_i)], inputs[("color", 0, 0)]]# 将当前帧在前一帧坐标系下的重投影图像和当前帧的原始图像拼接在一起(把这两个张量沿通道维合并成一个张量)，作为输入传入transform编码器
                    transform_inputs = self.models["transform_encoder"](torch.cat(transform_input, 1)) # 将拼接后的图像传入transform编码器，得到transform特征
                    outputs_2 = self.models["transform"](transform_inputs)# 将transform特征传入transform解码器，得到当前帧在前一帧坐标系下的外观变换图像,这里的当前帧是指frame_id为f_i的帧,前一帧是指frame_id为0的帧

                    for scale in self.opt.scales:
                        outputs[("transform", scale, f_i)] = outputs_2[("transform", scale)]# 将transform解码器的输出存储在outputs字典中，键为("transform", scale, f_i)，值为当前帧在前一帧坐标系下的外观变换图像
                        outputs[("transform", "high", scale, f_i)] = F.interpolate(
                            outputs[("transform", scale, f_i)], [self.opt.height, self.opt.width], mode="bilinear",
                            align_corners=True)# 将外观变换图像上采样到原始图像大小(低分辨率外观变换图拉伸到全分辨率,便于统一做几何warp)
                        outputs[("refined", scale, f_i)] = (outputs[("transform", "high", scale, f_i)] * outputs[
                            ("occu_mask_backward", 0, f_i)].detach() + inputs[("color", 0, 0)])# 将上采样后的外观变换图像和当前帧的原始图像按遮挡mask进行融合，得到当前帧在前一帧坐标系下的最终重投影图像,这里的当前帧是指frame_id为f_i的帧,前一帧是指frame_id为0的帧
                        outputs[("refined", scale, f_i)] = torch.clamp(outputs[("refined", scale, f_i)], min=0.0,
                                                                       max=1.0)# 将最终重投影图像的像素值限制在[0,1]范围内，避免出现负值或大于1的值
        return outputs #outputs字典中包含了当前帧相对于前一帧的位姿变换、前一帧相对于当前帧的位姿变换、当前帧在前一帧坐标系下的重投影图像、当前帧在前一帧坐标系下的外观变换图像、当前帧在前一帧坐标系下的最终重投影图像等信息

    def compute_losses_0(self, inputs, outputs):

        losses = {}
        total_loss = 0

        for scale in self.opt.scales:

            loss = 0
            loss_smooth_registration = 0 # 平滑约束损失
            loss_registration = 0 # 重投影损失

            if self.opt.v1_multiscale: # 如果使用v1_multiscale，则在每个尺度上使用不同的深度图进行重投影，否则在所有尺度上使用相同的深度图
                source_scale = scale
            else:
                source_scale = 0

            color = inputs[("color", 0, scale)]

            for frame_id in self.opt.frame_ids[1:]:# 遍历frame_ids中的每个帧id，除了第一个帧id(0)，即[-1, +1]，表示前一帧和后一帧 
                occu_mask_backward = outputs[("occu_mask_backward", 0, frame_id)].detach() # 将遮挡mask从计算图中分离出来，避免在计算损失时对其进行梯度更新
                loss_smooth_registration += (get_smooth_loss(outputs[("position", scale, frame_id)], color)) # 平滑约束损失,即当前帧相对于前一帧的位姿变换的平滑性,通过计算位姿变换的梯度来衡量平滑性,梯度越小表示越平滑
                loss_registration += (
                    self.compute_reprojection_loss(outputs[("registration", scale, frame_id)], outputs[("refined", scale, frame_id)].detach()) * occu_mask_backward).sum() / occu_mask_backward.sum()
                # 重投影损失,即当前帧在前一帧坐标系下的重投影图像和最终重投影图像之间的差异,通过计算两者之间的光度误差来衡量,光度误差越小表示重投影效果越好,这里的最终重投影图像是指经过transform模块修正后的图像,通过乘以遮挡mask来忽略被遮挡的像素点,再对所有像素点求平均得到最终的重投影损失
                #为什么重投影损失是这么安排的?因为在训练过程中,我们希望网络能够学习到一个好的位姿变换,使得当前帧在前一帧坐标系下的重投影图像和最终重投影图像之间的差异最小化,从而提高位姿估计的准确性。通过计算光度误差来衡量两者之间的差异,可以让网络更好地学习到位姿变换的特征,从而提高位姿估计的性能。
                
            loss += loss_registration / 2.0 # 将重投影损失除以2.0是为了平衡不同尺度下的损失贡献,因为在多尺度训练中,每个尺度的损失可能会有不同的量级,通过除以2.0可以使得不同尺度下的损失在总损失中占据相对均衡的权重,从而避免某个尺度的损失过大而主导了整个训练过程,影响模型的收敛性和性能。
            loss += self.opt.position_smoothness * (loss_smooth_registration / 2.0) / (2 ** scale) # 将平滑约束损失除以2.0是为了平衡不同尺度下的损失贡献,因为在多尺度训练中,每个尺度的损失可能会有不同的量级,通过除以2.0可以使得不同尺度下的损失在总损失中占据相对均衡的权重,从而避免某个尺度的损失过大而主导了整个训练过程,影响模型的收敛性和性能。再除以(2 ** scale)是为了对不同尺度下的平滑约束损失进行归一化处理,因为在多尺度训练中,较低分辨率的特征图可能会有更大的梯度变化,从而导致平滑约束损失较大,通过除以(2 ** scale)可以减小较低分辨率特征图对总损失的影响,使得不同尺度下的平滑约束损失在总损失中占据相对均衡的权重。

            total_loss += loss
            losses["loss/{}".format(scale)] = loss

        total_loss /= self.num_scales
        losses["loss"] = total_loss
        return losses

    def process_batch(self, inputs):
        """Pass a minibatch through the network and generate images and losses
        """
        for key, ipt in inputs.items():
            inputs[key] = ipt.to(self.device)
        outputs = self.models["depth_model"](inputs["color_aug", 0, 0])# 将增强后的彩色图像传入深度估计网络，得到深度图和其他相关输出

        if self.use_pose_net:
            outputs.update(self.predict_poses(inputs, outputs))

        self.generate_images_pred(inputs, outputs)
        losses = self.compute_losses(inputs, outputs)

        return outputs, losses

    def predict_poses(self, inputs, disps):# 与predict_poses_0不同的是,这里的predict_poses是用于训练深度估计网络的,而predict_poses_0是用于训练位姿估计网络的,inputs是输入的图像,disps是深度图,outputs是输出的位姿变换和重投影图像
        """Predict poses between input frames for monocular sequences.
        """
        outputs = {}
        if self.num_pose_frames == 2:
            pose_feats = {f_i: inputs["color_aug", f_i, 0] for f_i in self.opt.frame_ids}
            #f_i的值为[-1,+1]，即前一帧和后一帧    
            for f_i in self.opt.frame_ids[1:]:

                if f_i != "s":
                    
                    inputs_all = [pose_feats[f_i], pose_feats[0]] 
                    inputs_all_reverse = [pose_feats[0], pose_feats[f_i]]

                    # position
                    #torch.cat(列表,dim=1)表示沿通道维合并张量，dim=0是batch，dim=1是channel，dim=2是height，dim=3是width
                    position_inputs = self.models["position_encoder"](torch.cat(inputs_all, 1))
                    position_inputs_reverse = self.models["position_encoder"](torch.cat(inputs_all_reverse, 1))# 将前一帧和当前帧的图像拼接在一起(把这两个张量沿通道维合并成一个张量)，作为输入传入位置编码器
                    outputs_0 = self.models["position"](position_inputs)
                    outputs_1 = self.models["position"](position_inputs_reverse)

                    for scale in self.opt.scales:

                        outputs[("position", scale, f_i)] = outputs_0[("position", scale)]
                        outputs[("position", "high", scale, f_i)] = F.interpolate(
                            outputs[("position", scale, f_i)], [self.opt.height, self.opt.width], mode="bilinear", align_corners=True)
                        outputs[("registration", scale, f_i)] = self.spatial_transform(inputs[("color", f_i, 0)], outputs[("position", "high", scale, f_i)])
                    
                        outputs[("position_reverse", scale, f_i)] = outputs_1[("position", scale)]
                        outputs[("position_reverse", "high", scale, f_i)] = F.interpolate(
                            outputs[("position_reverse", scale, f_i)], [self.opt.height, self.opt.width], mode="bilinear", align_corners=True)
                        outputs[("occu_mask_backward", scale, f_i)],  outputs[("occu_map_backward", scale, f_i)]= self.get_occu_mask_backward(outputs[("position_reverse", "high", scale, f_i)])
                        outputs[("occu_map_bidirection", scale, f_i)] = self.get_occu_mask_bidirection(outputs[("position", "high", scale, f_i)],
                                                                                                          outputs[("position_reverse", "high", scale, f_i)])

                    # transform
                    transform_input = [outputs[("registration", 0, f_i)], inputs[("color", 0, 0)]]
                    transform_inputs = self.models["transform_encoder"](torch.cat(transform_input, 1))
                    outputs_2 = self.models["transform"](transform_inputs)

                    for scale in self.opt.scales:

                        outputs[("transform", scale, f_i)] = outputs_2[("transform", scale)]
                        outputs[("transform", "high", scale, f_i)] = F.interpolate(
                            outputs[("transform", scale, f_i)], [self.opt.height, self.opt.width], mode="bilinear", align_corners=True)
                        outputs[("refined", scale, f_i)] = (outputs[("transform", "high", scale, f_i)] * outputs[("occu_mask_backward", 0, f_i)].detach()  + inputs[("color", 0, 0)])
                        outputs[("refined", scale, f_i)] = torch.clamp(outputs[("refined", scale, f_i)], min=0.0, max=1.0)
                        # outputs[("grad_refined", scale, f_i)] = get_gradmap(outputs[("refined", scale, f_i)])
                                                                                            

                    # pose 编码器提取特征,解码器输出6维运动参数
                    pose_inputs = [self.models["pose_encoder"](torch.cat(inputs_all, 1))]
                    axisangle, translation = self.models["pose"](pose_inputs)

                    outputs[("axisangle", 0, f_i)] = axisangle
                    outputs[("translation", 0, f_i)] = translation
                    outputs[("cam_T_cam", 0, f_i)] = transformation_from_parameters(
                        axisangle[:, 0], translation[:, 0])#输出为4x4的位姿变换矩阵，表示从相机0到相机f_i的变换
                    
        return outputs

    def generate_images_pred(self, inputs, outputs):# 该方法用于生成一个小批量的扭曲（重投影）彩色图像。生成的图像将保存在`outputs`字典中。
        """Generate the warped (reprojected) color images for a minibatch.
        Generated images are saved into the `outputs` dictionary.
        """
        for scale in self.opt.scales: # scale=0,1,2,3
            #外层:先把每个尺度的视差转换成深度
            disp = outputs[("disp", scale)]
            if self.opt.v1_multiscale: # 如果使用v1_multiscale，则在每个尺度上使用不同的深度图进行重投影，否则在所有尺度上使用相同的深度图
                source_scale = scale
            else:
                disp = F.interpolate(# 将深度图上采样到原始图像大小(低分辨率视差图拉伸到全分辨率,便于统一做几何warp)
                    disp, [self.opt.height, self.opt.width], mode="bilinear", align_corners=True)

            _, depth = disp_to_depth(disp, self.opt.min_depth, self.opt.max_depth)

            outputs[("depth", 0, scale)] = depth
            #内层:对两个邻帧各做一次投影采样
            source_scale = 0 #warp时读取全分辨率的邻帧颜色与K
            for i, frame_id in enumerate(self.opt.frame_ids[1:]):

                if frame_id == "s":
                    T = inputs["stereo_T"]
                else:
                    T = outputs[("cam_T_cam", 0, frame_id)]

                # from the authors of https://arxiv.org/abs/1712.00175
                if self.opt.pose_model_type == "posecnn":

                    axisangle = outputs[("axisangle", 0, frame_id)]
                    translation = outputs[("translation", 0, frame_id)]

                    inv_depth = 1 / depth # 这是一个深度图的倒数，表示每个像素点的逆深度值。逆深度在计算机视觉中常用于表示距离，因为它在远处的物体上变化较小，而在近处的物体上变化较大，从而更好地捕捉到场景的几何结构。
                    mean_inv_depth = inv_depth.mean(3, True).mean(2, True) # 计算逆深度图的平均值，沿着高度和宽度维度求平均，得到一个形状为(B, 1, 1, 1)的张量，其中B是批量大小。这个平均逆深度值可以用来对位姿变换进行缩放，使得位姿变换在不同深度下具有一致的尺度。

                    T = transformation_from_parameters(
                        axisangle[:, 0], translation[:, 0] * mean_inv_depth[:, 0], frame_id < 0) #T是一个4x4的位姿变换矩阵，表示从相机0到相机frame_id的变换。这里的translation[:, 0] * mean_inv_depth[:, 0]表示将平移向量按平均逆深度进行缩放，从而使得位姿变换在不同深度下具有一致的尺度。
                #反投影 当前帧每个像素沿相机射线走depth距离，得到3D点云cam_points,再将3D点云投影到邻帧图像平面上，得到像素坐标pix_coords
                cam_points = self.backproject_depth[source_scale](
                    depth, inputs[("inv_K", source_scale)])#inv_K是相机内参矩阵的逆矩阵,用于将深度图中的像素坐标转换为相机坐标系下的3D点云,backproject_depth是一个函数,用于将深度图中的像素坐标转换为相机坐标系下的3D点云,cam_points是一个形状为(B, 3, H, W)的张量,表示当前帧每个像素沿相机射线走depth距离后得到的3D点云
                #投影 
                pix_coords = self.project_3d[source_scale](
                    cam_points, inputs[("K", source_scale)], T)

                outputs[("sample", frame_id, scale)] = pix_coords
                #按坐标取色
                outputs[("color", frame_id, scale)] = F.grid_sample(
                    inputs[("color", frame_id, source_scale)], # 第一个输入:邻帧干净RGB图像 B,3,256,320
                    outputs[("sample", frame_id, scale)],# 第二个输入:上一步算出的邻帧采样坐标 B,256,320,2
                    padding_mode="border",# 采样越界时复制边界颜色,避免越界变成噪声
                    align_corners=True)
                #输出形状(B,3,256,320),即当前帧的3D点云在邻帧图像平面上的像素坐标,用于计算光流约束
                outputs[("position_depth", scale, frame_id)] = self.position_depth[source_scale](
                        cam_points, inputs[("K", source_scale)], T)

                        


    def compute_reprojection_loss(self, pred, target):

        abs_diff = torch.abs(target - pred)
        l1_loss = abs_diff.mean(1, True) #l1损失,(逐像素颜色差)即平均绝对误差,mean(1,True)表示在通道维度上求平均,保持维度不变

        if self.opt.no_ssim:
            reprojection_loss = l1_loss
        else:
            ms_ssim_loss = 1 - self.ms_ssim(pred, target)
            reprojection_loss = 0.9 * ms_ssim_loss + 0.1 * l1_loss

        return reprojection_loss

    def compute_losses(self, inputs, outputs):

        losses = {}
        total_loss = 0

        for scale in self.opt.scales:
            
            loss = 0
            loss_reprojection = 0
            loss_transform = 0
            loss_cvt = 0

            if self.opt.v1_multiscale:
                source_scale = scale
            else:
                source_scale = 0

            disp = outputs[("disp", scale)]
            color = inputs[("color", 0, scale)]

            for frame_id in self.opt.frame_ids[1:]:
                
                occu_mask_backward = outputs[("occu_mask_backward", 0, frame_id)].detach()
                
                loss_reprojection += (
                    #光度重建损失
                    #预测项:几何合成图 目标项:refined图(transform模块修正出的"当前帧应该长什么样子") 乘以遮挡mask,再求平均
                    self.compute_reprojection_loss(outputs[("color", frame_id, scale)], outputs[("refined", scale, frame_id)]) * occu_mask_backward).sum() / occu_mask_backward.sum()  
                loss_transform += (
                    #外观约束损失
                    #registration是position网络用光流把邻帧搬到当前位置的图像,refined是transform网络修正后的图像(refined在它基础上做颜色/外观修正),两者相减求平均,再乘以遮挡mask,再求平均
                    torch.abs(outputs[("refined", scale, frame_id)] - outputs[("registration", 0, frame_id)].detach()).mean(1, True) * occu_mask_backward).sum() / occu_mask_backward.sum()
                #外观平滑项
                loss_cvt += get_smooth_bright(
                    outputs[("transform", "high", scale, frame_id)], inputs[("color", 0, 0)], outputs[("registration", scale, frame_id)].detach(), occu_mask_backward)
                    #("transform", "high", scale, frame_id)中"high"表示transform网络输出的高分辨率图像,inputs[("color", 0, 0)]是当前帧的原始图像,outputs[("registration", scale, frame_id)].detach()是position网络输出的重投影图像,occu_mask_backward是遮挡mask,用于忽略被遮挡的像素点
            #深度视差平滑项
            mean_disp = disp.mean(2, True).mean(3, True) #计算深度图的平均视差,mean(2,True)表示在高度维度上求平均,mean(3,True)表示在宽度维度上求平均,得到一个形状为(B, 1, 1, 1)的张量,其中B是批量大小
            norm_disp = disp / (mean_disp + 1e-7) #除以全图平均视差,得到归一化视差图
            smooth_loss = get_smooth_loss(norm_disp, color) #边缘感知平滑

            loss += loss_reprojection / 2.0
            loss += self.opt.transform_constraint * (loss_transform / 2.0)
            loss += self.opt.transform_smoothness * (loss_cvt / 2.0) 
            loss += self.opt.disparity_smoothness * smooth_loss / (2 ** scale)

            total_loss += loss
            losses["loss/{}".format(scale)] = loss

        total_loss /= self.num_scales
        losses["loss"] = total_loss
        return losses
    
    def val(self):
        """Validate the model on a single minibatch
        """
        self.set_eval()
        try:
            inputs = self.val_iter.next()
        except StopIteration:
            self.val_iter = iter(self.val_loader)
            inputs = self.val_iter.next()

        with torch.no_grad():
            outputs, losses = self.process_batch_val(inputs)
            self.log("val", inputs, outputs, losses)
            del inputs, outputs, losses

        self.set_train()

    def process_batch_val(self, inputs):
        """Pass a minibatch through the network and generate images and losses
        """
        for key, ipt in inputs.items():
            inputs[key] = ipt.to(self.device)

        if self.opt.pose_model_type == "shared":
            # If we are using a shared encoder for both depth and pose (as advocated
            # in monodepthv1), then all images are fed separately through the depth encoder.
            print('CHECK: self.opt.pose_model_type == "shared"')
            all_color_aug = torch.cat([inputs[("color_aug", i, 0)] for i in self.opt.frame_ids])
            all_features = self.models["encoder"](all_color_aug)
            all_features = [torch.split(f, self.opt.batch_size) for f in all_features]

            features = {}
            for i, k in enumerate(self.opt.frame_ids):
                features[k] = [f[i] for f in all_features]

            outputs = self.models["depth"](features[0])
        else:
            print('CHECK: self.opt.pose_model_type != "shared"')
            # Otherwise, we only feed the image with frame_id 0 through the depth encoder
            features = self.models["encoder"](inputs["color_aug", 0, 0])
            outputs = self.models["depth"](features)

        if self.opt.predictive_mask:
            outputs["predictive_mask"] = self.models["predictive_mask"](features)

        if self.use_pose_net:
            outputs.update(self.predict_poses(inputs, features, outputs))

        self.generate_images_pred(inputs, outputs)
        losses = self.compute_losses_val(inputs, outputs)

        return outputs, losses

    def compute_losses_val(self, inputs, outputs):
        """Compute the reprojection, perception_loss and smoothness losses for a minibatch
        """
        losses = {}
        total_loss = 0

        for scale in self.opt.scales:

            loss = 0
            registration_losses = []

            target = inputs[("color", 0, 0)]

            for frame_id in self.opt.frame_ids[1:]:
                registration_losses.append(
                    ncc_loss(outputs[("registration", scale, frame_id)].mean(1, True), target.mean(1, True)))

            registration_losses = torch.cat(registration_losses, 1)
            registration_losses, idxs_registration = torch.min(registration_losses, dim=1)

            loss += registration_losses.mean()
            total_loss += loss
            losses["loss/{}".format(scale)] = loss

        total_loss /= self.num_scales
        losses["loss"] = -1 * total_loss

        return losses

    def log_time(self, batch_idx, duration, loss):
        """Print a logging statement to the terminal
        """
        samples_per_sec = self.opt.batch_size / duration
        time_sofar = time.time() - self.start_time
        training_time_left = (
            self.num_total_steps / self.step - 1.0) * time_sofar if self.step > 0 else 0
        print_string = "epoch {:>3} | batch {:>6} | examples/s: {:5.1f}" + \
            " | loss: {:.5f} | time elapsed: {} | time left: {}"
        print(print_string.format(self.epoch, batch_idx, samples_per_sec, loss,
                                  sec_to_hm_str(time_sofar), sec_to_hm_str(training_time_left)))

    def log(self, mode, inputs, outputs, losses):
        """Write an event to the tensorboard events file
        """
        writer = self.writers[mode]
        for l, v in losses.items():
            writer.add_scalar("{}".format(l), v, self.step)

        for j in range(min(4, self.opt.batch_size)):  # write a maxmimum of four images
            for s in self.opt.scales:
                for frame_id in self.opt.frame_ids[1:]:

                    writer.add_image(
                        "brightness_{}_{}/{}".format(frame_id, s, j),
                        outputs[("transform", "high", s, frame_id)][j].data, self.step)
                    writer.add_image(
                        "registration_{}_{}/{}".format(frame_id, s, j),
                        outputs[("registration", s, frame_id)][j].data, self.step)
                    writer.add_image(
                        "refined_{}_{}/{}".format(frame_id, s, j),
                        outputs[("refined", s, frame_id)][j].data, self.step)
                    if s == 0:
                        writer.add_image(
                            "occu_mask_backward_{}_{}/{}".format(frame_id, s, j),
                            outputs[("occu_mask_backward", s, frame_id)][j].data, self.step)
            
                writer.add_image(
                    "disp_{}/{}".format(s, j),
                    normalize_image(outputs[("disp", s)][j]), self.step)

    def save_opts(self):
        """Save options to disk so we know what we ran this experiment with
        """
        models_dir = os.path.join(self.log_path, "models")
        if not os.path.exists(models_dir):
            os.makedirs(models_dir)
        to_save = self.opt.__dict__.copy()

        with open(os.path.join(models_dir, 'opt.json'), 'w') as f:
            json.dump(to_save, f, indent=2)

    def save_model(self):
        """Save model weights to disk
        """
        save_folder = os.path.join(self.log_path, "models", "weights_{}".format(self.epoch))
        if not os.path.exists(save_folder):
            os.makedirs(save_folder)

        for model_name, model in self.models.items():
            save_path = os.path.join(save_folder, "{}.pth".format(model_name))
            to_save = model.state_dict()
            if model_name == 'encoder':
                # save the sizes - these are needed at prediction time
                to_save['height'] = self.opt.height
                to_save['width'] = self.opt.width
                to_save['use_stereo'] = self.opt.use_stereo
            torch.save(to_save, save_path)

        save_path = os.path.join(save_folder, "{}.pth".format("adam"))
        torch.save(self.model_optimizer.state_dict(), save_path)

    def load_model(self):
        """Load model(s) from disk
        """
        self.opt.load_weights_folder = os.path.expanduser(self.opt.load_weights_folder)

        assert os.path.isdir(self.opt.load_weights_folder), \
            "Cannot find folder {}".format(self.opt.load_weights_folder)
        print("loading model from folder {}".format(self.opt.load_weights_folder))

        for n in self.opt.models_to_load:
            print("Loading {} weights...".format(n))
            path = os.path.join(self.opt.load_weights_folder, "{}.pth".format(n))
            model_dict = self.models[n].state_dict()
            pretrained_dict = torch.load(path)
            pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
            model_dict.update(pretrained_dict)
            self.models[n].load_state_dict(model_dict)


        print("Adam is randomly initialized")
