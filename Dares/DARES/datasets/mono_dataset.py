from __future__ import absolute_import, division, print_function

import os
import random
import numpy as np
import copy
from PIL import Image  # using pillow-simd for increased speed
from PIL import ImageFile

import torch
import torch.utils.data as data
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES=True

def pil_loader(path):
    # open path as file to avoid ResourceWarning
    # (https://github.com/python-pillow/Pillow/issues/835)
    with open(path, 'rb') as f:
        with Image.open(f) as img:
            return img.convert('RGB')


class MonoDataset(data.Dataset):
    """Superclass for monocular dataloaders

    Args:
        data_path
        filenames
        height
        width
        frame_idxs
        num_scales
        is_train
        img_ext
    """
    def __init__(self,
                 data_path,
                 filenames,
                 height,
                 width,
                 frame_idxs,
                 num_scales,
                 is_train=False,
                 img_ext='.png'):
        super(MonoDataset, self).__init__()

        self.data_path = data_path
        self.filenames = filenames
        self.height = height
        self.width = width
        self.num_scales = num_scales
        # self.interp = Image.ANTIALIAS
        self.interp = Image.LANCZOS

        self.frame_idxs = frame_idxs

        self.is_train = is_train
        self.img_ext = img_ext

        self.loader = pil_loader
        self.to_tensor = transforms.ToTensor()

        # We need to specify augmentations differently in newer versions of torchvision.
        # We first try the newer tuple version; if this fails we fall back to scalars
        try:
            self.brightness = (0.8, 1.2)
            self.contrast = (0.8, 1.2)
            self.saturation = (0.8, 1.2)
            self.hue = (-0.1, 0.1)
            transforms.transforms.ColorJitter(self.brightness,self.contrast,self.saturation,self.hue)
        except TypeError:
            self.brightness = 0.2
            self.contrast = 0.2
            self.saturation = 0.2
            self.hue = 0.1

        self.resize = {}
        for i in range(self.num_scales):# 这里的i具体值为0,1,2,3,表示不同的尺度。num_scales表示需要处理的图像尺度数量，通常用于多尺度图像处理任务，例如深度估计或图像分割等。在这种情况下，num_scales可能被设置为4，表示需要处理4个不同尺度的图像。
            s = 2 ** i # 计算每个尺度的缩放因子，2的幂次方表示图像在不同尺度下的大小变化。例如，i=0时，s=1，表示原始大小；i=1时，s=2，表示图像缩小为原始大小的一半；i=2时，s=4，表示图像缩小为原始大小的四分之一，以此类推。
            self.resize[i] = transforms.Resize((self.height // s, self.width // s),
                                               interpolation=self.interp)# 创建一个字典self.resize，用于存储不同尺度下的图像缩放操作。对于每个尺度i，计算缩放因子s，并使用transforms.Resize创建一个调整图像大小的变换对象，将图像调整为(height // s, width // s)的大小，并指定插值方法为self.interp。这个字典将在后续处理中用于对输入图像进行多尺度的调整。
        self.load_depth = self.check_depth()

    def preprocess(self, inputs, color_aug):
        """Resize colour images to the required scales and augment if required

        We create the color_aug object in advance and apply the same augmentation to all
        images in this item. This ensures that all images input to the pose network receive the
        same augmentation.
        """
        for k in list(inputs):
            frame = inputs[k]
            if "color" in k:
                n, im, i = k   # n: frame index, im: image index, i: scale index
                for i in range(self.num_scales):
                    inputs[(n, im, i)] = self.resize[i](inputs[(n, im, i - 1)]) # 对每个尺度i，将输入图像inputs[(n, im, i - 1)]调整为对应的大小，并存储在inputs字典中，键为(n, im, i)。这里使用了self.resize[i]，它是一个预定义的图像缩放操作，用于将图像调整为指定的高度和宽度。通过这种方式，可以生成不同尺度下的图像，以便在训练过程中使用多尺度信息。

        for k in list(inputs):
            f = inputs[k]
            if "color" in k:
                n, im, i = k
                inputs[(n, im, i)] = self.to_tensor(f) # 将输入图像f转换为PyTorch张量，并存储在inputs字典中，键为(n, im, i)。这里使用了self.to_tensor，它是一个预定义的转换操作，用于将PIL图像或NumPy数组转换为PyTorch张量。通过这种方式，可以将图像数据转换为适合模型训练的格式。
                inputs[(n + "_aug", im, i)] = self.to_tensor(color_aug(f))
                #self.to_rensor= transform.ToTensor():把PIL的(H,W,3)的图片转换为(3,H,W)的tensor，并归一化到[0,1]之间
                # 干净color只进行损失对比，color_aug用于pose网络输入，保证pose网络输入的图像增强一致性
    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, index):
        """Returns a single training item from the dataset as a dictionary.

        Values correspond to torch tensors.
        Keys in the dictionary are either strings or tuples:

            ("color", <frame_id>, <scale>)          for raw colour images,
            ("color_aug", <frame_id>, <scale>)      for augmented colour images,
            ("K", scale) or ("inv_K", scale)        for camera intrinsics,
            "stereo_T"                              for camera extrinsics, and
            "depth_gt"                              for ground truth depth maps.

        <frame_id> is either:
            an integer (e.g. 0, -1, or 1) representing the temporal step relative to 'index',
        or
            "s" for the opposite image in the stereo pair.

        <scale> is an integer representing the scale of the image relative to the fullsize image:
            -1      images at native resolution as loaded from disk
            0       images resized to (self.width,      self.height     )
            1       images resized to (self.width // 2, self.height // 2)
            2       images resized to (self.width // 4, self.height // 4)
            3       images resized to (self.width // 8, self.height // 8)
        """
        inputs = {}

        do_color_aug = self.is_train and random.random() > 0.5 # 随机决定是否进行颜色增强。如果当前处于训练模式（self.is_train为True）并且随机数大于0.5，则do_color_aug为True，表示将对图像进行颜色增强；否则为False，表示不进行颜色增强。
        do_flip = self.is_train and random.random() > 0.5 # 随机决定是否进行图像翻转。如果当前处于训练模式（self.is_train为True）并且随机数大于0.5，则do_flip为True，表示将对图像进行水平翻转；否则为False，表示不进行翻转。

        line = self.filenames[index].split() # 将文件名字符串按空格分割成一个列表，存储在变量line中。每个元素表示文件名中的不同部分，例如文件夹路径、帧索引和图像侧面信息等。通过这种方式，可以方便地提取和处理文件名中的各个组成部分，以便在后续处理中使用。
        folder = line[0] # 获取文件名列表中的第一个元素，表示图像所在的文件夹路径，并将其存储在变量folder中。这个路径将用于后续操作，例如加载图像和深度信息等。
        sequence = folder[7] # 获取文件夹路径中的第八个字符（索引为7），表示图像序列的编号，并将其存储在变量sequence中。这个编号可能用于区分不同的图像序列，以便在后续处理中使用。
        keyframe = folder[-1] # 获取文件夹路径中的最后一个字符，表示关键帧的编号，并将其存储在变量keyframe中。这个编号可能用于区分不同的关键帧，以便在后续处理中使用。
        inputs["sequence"] = torch.from_numpy(np.array(int(sequence)))# 将关键帧编号转换为整数类型，并将其存储在inputs字典中，键为"sequence"。这里使用了torch.from_numpy(np.array(int(sequence)))，它首先将关键帧编号转换为NumPy数组，然后再将其转换为PyTorch张量。通过这种方式，可以将关键帧编号以张量的形式存储，以便在后续处理中使用。
        inputs["keyframe"] = torch.from_numpy(np.array(int(keyframe)))

        if len(line) == 3:
            frame_index = int(line[1]) # 获取文件名列表中的第二个元素，表示帧索引，并将其转换为整数类型，存储在变量frame_index中。这个索引用于指定当前图像在序列中的位置，以便在后续处理中使用。
        else:
            frame_index = 0

        if len(line) == 3:
            side = line[2] # 获取文件名列表中的第三个元素，表示图像的侧面信息（例如左侧或右侧），并将其存储在变量side中。这个侧面信息可能用于区分不同的相机视角，以便在后续处理中使用。
        else:
            side = None
            
        inputs["frame_id"] = torch.from_numpy(np.array(frame_index))
        for i in self.frame_idxs: # i依次取0,-1,1.把3帧读成PIL图像,存入inputs字典中,键为("color", i, -1),其中-1表示原始尺寸的图像。这里的frame_idxs表示需要读取的帧索引列表，通常包括当前帧（0）、前一帧（-1）和后一帧（1）。通过这种方式，可以获取当前帧及其相邻帧的图像数据，以便在后续处理中使用。
            if i == "s": # 如果当前帧索引i为"s"，表示需要获取立体图像对中的另一侧图像。根据当前图像的侧面信息side，确定另一侧的图像侧面信息other_side。如果当前图像是左侧（"l"），则另一侧为右侧（"r"）；如果当前图像是右侧（"r"），则另一侧为左侧（"l"）。然后，调用self.get_color方法获取另一侧图像，并将其存储在inputs字典中，键为("color", i, -1)。这里的-1表示原始尺寸的图像。"s"代表stereo，即立体图像对中的另一侧图像。通过这种方式，可以获取立体图像对中的两幅图像，以便在后续处理中使用。
                other_side = {"r": "l", "l": "r"}[side]
                inputs[("color", i, -1)] = self.get_color(folder, frame_index, other_side, do_flip) # 调用self.get_color方法获取另一侧图像，并将其存储在inputs字典中，键为("color", i, -1)。这里的-1表示原始尺寸的图像。
            else:
                inputs[("color", i, -1)] = self.get_color(folder, frame_index + i, side, do_flip)

        # adjusting intrinsics to match each scale in the pyramid
        for scale in range(self.num_scales):
            K = self.K.copy()
            K[0, :] *= self.width // (2 ** scale)
            K[1, :] *= self.height // (2 ** scale)


            inv_K = np.linalg.pinv(K)#伪逆矩阵,inv_k用于将像素坐标转换为相机坐标

            inputs[("K", scale)] = torch.from_numpy(K)
            inputs[("inv_K", scale)] = torch.from_numpy(inv_K)

        if do_color_aug:
            #ColorJitter是对图像进行颜色抖动的增强方法，主要包括亮度、对比度、饱和度和色调的随机变化。它可以增加训练数据的多样性，从而提高模型的泛化能力。
            color_aug = transforms.ColorJitter(self.brightness, self.contrast, self.saturation, self.hue)
        else:
            color_aug = (lambda x: x)# 如果不进行颜色增强，则定义一个恒等函数，直接返回输入图像，不做任何处理。

        self.preprocess(inputs, color_aug) # 对输入图像进行预处理，包括调整图像大小和应用颜色增强（如果需要）。预处理后的图像将被存储在inputs字典中，供后续模型训练或推理使用。
        for i in self.frame_idxs:
            del inputs[("color", i, -1)]
            del inputs[("color_aug", i, -1)]
        # 把 -1 原生尺寸删掉,最终留下的就是s=0,1,2,3的多尺度图像
        if self.load_depth:
            depth_gt = self.get_depth(folder, frame_index, side, do_flip)
            inputs["depth_gt"] = np.expand_dims(depth_gt, 0)
            inputs["depth_gt"] = torch.from_numpy(inputs["depth_gt"].astype(np.float32))

        if "s" in self.frame_idxs:
            stereo_T = np.eye(4, dtype=np.float32)
            baseline_sign = -1 if do_flip else 1
            side_sign = -1 if side == "l" else 1
            stereo_T[0, 3] = side_sign * baseline_sign * 0.1

            inputs["stereo_T"] = torch.from_numpy(stereo_T)
        return inputs
        #getitem返回的是一个样本字典,里面每张图是(3,H_s,W_s),DataLoader默认行为是把B个样本的同一张图拼成一个batch,所以返回的inputs里面每张图是(B,3,H_s,W_s)


    def get_color(self, folder, frame_index, side, do_flip):
        raise NotImplementedError

    def check_depth(self):
        raise NotImplementedError

    def get_depth(self, folder, frame_index, side, do_flip):
        raise NotImplementedError
