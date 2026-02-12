import os
import copy
from collections import OrderedDict

import torch
import torchvision
from torch import nn
from scipy import ndimage
import numpy as np
from einops import rearrange, pack, repeat

from trainer.utils import *


class DenseNetFeatures(nn.Module):
    def __init__(
        self,
    ):
        super().__init__()

        densenet = torchvision.models.densenet.densenet121(weights="IMAGENET1K_V1")
        self._color_features = copy.deepcopy(densenet.features)
        self._depth_features = copy.deepcopy(densenet.features)

    @property
    def device(self):
        pass

    def forward(self, x, y):
        x1 = self._color_features(x)
        y1 = self._depth_features(y)
        result, _ = pack([x1, y1], "b * h w")
        return result


class FCQ(nn.Module):
    def __init__(
        self,
        cfg,
        feature_module,  # feature net
    ):
        """
        Fully Convolutional Q-network
        """
        super().__init__()

        self.num_rotations = cfg.num_rotations
        self._input_multiplier = round(cfg.q_map_resolution / 20)

        diag_length = float(224 * 2 * self._input_multiplier) * np.sqrt(2)
        diag_length = np.ceil(diag_length / 32) * 32
        self.padding_width = round((diag_length - 224 * 2 * self._input_multiplier) / 2)
        self._width_mul = (224 * 2 * self._input_multiplier) + (self.padding_width * 2)

        self.features = feature_module
        self.fcn = nn.Sequential(
            OrderedDict(
                [
                    ("grasp-norm0", nn.BatchNorm2d(2048)),
                    ("grasp-relu0", nn.ReLU(inplace=True)),
                    (
                        "grasp-conv0",
                        nn.Conv2d(2048, 64, kernel_size=1, stride=1, bias=False),
                    ),
                    ("grasp-norm1", nn.BatchNorm2d(64)),
                    ("grasp-relu1", nn.ReLU(inplace=True)),
                    (
                        "grasp-conv1",
                        nn.Conv2d(64, 1, kernel_size=1, stride=1, bias=False),
                    ),
                ]
            )
        )
        self.remove_padding = torchvision.transforms.CenterCrop((224, 224))

        for name, module in self.named_modules():
            if "grasp-" in name:
                if isinstance(module, nn.Conv2d):
                    nn.init.kaiming_normal_(module.weight.data)
                elif isinstance(module, nn.BatchNorm2d):
                    module.weight.data.fill_(1)
                    module.bias.data.zero_()

        self._model_path = None
        if cfg.model_path is not None:
            self._model_path = os.path.abspath(cfg.model_path)
            if not os.path.exists(cfg.model_path):
                os.makedirs(cfg.model_path)

    def save(self, filename):
        torch.save(self.state_dict(), os.path.join(self._model_path, filename))

    def _preprocess_state(self, x):
        """resize, pad, rotate"""

        state = []
        for _, val in x.items():
            if val.shape[3] == 1:
                s = rearrange(val, "1 h w 1 -> h w")
            elif val.shape[3] == 3:
                s = rearrange(val, "1 h w c -> h w c")
            else:
                raise Exception(f"Unable to process state, got : {val.shape}")
            state.append(s)

        # Apply 2x scale to input heightmaps (224, 224) -> (448, 448)
        color_zoomed = ndimage.zoom(
            state[0],
            zoom=[2 * self._input_multiplier, 2 * self._input_multiplier, 1],
            order=0,
        )
        depth_zoomed = ndimage.zoom(
            state[1],
            zoom=[2 * self._input_multiplier, 2 * self._input_multiplier],
            order=0,
        )
        assert color_zoomed.shape[0:2] == depth_zoomed.shape[0:2]
        del state

        # Add extra padding (to handle rotations inside network) (448, 448) -> (640, 640)
        diag_length = float(color_zoomed.shape[0]) * np.sqrt(2)
        diag_length = np.ceil(diag_length / 32) * 32
        padding_width = round((diag_length - color_zoomed.shape[0]) / 2)

        # Pre-process color image (scale and normalize)
        color_mean = [0.485, 0.456, 0.406]
        color_std = [0.229, 0.224, 0.225]
        color_zoomed_rgb = []
        for i in range(3):
            channel = rearrange(color_zoomed, "h w c -> c h w")[i]
            normalized = channel.astype(float) / 255
            normalized = (normalized - color_mean[i]) / color_std[i]
            padded = np.pad(normalized, padding_width, "edge")
            rearranged = rearrange(padded, "h w -> h w 1")
            color_zoomed_rgb.append(rearranged)
        input_color_image, _ = pack(color_zoomed_rgb, "h w *")

        color_tensor = torch.from_numpy(input_color_image.astype(np.float32))
        color_tensor = rearrange(color_tensor, "h w c -> 1 c h w").cuda()

        # Pre-process depth image (normalize)
        depth_mean = 0.01
        depth_std = 0.03
        depth_normalized = (depth_zoomed - depth_mean) / depth_std
        depth_padded = np.pad(depth_normalized, padding_width, "edge")
        input_depth_image = repeat(depth_padded, "h w -> h w c", c=3)
        depth_tensor = torch.from_numpy(input_depth_image.astype(np.float32))
        depth_tensor = rearrange(depth_tensor, "h w c -> 1 c h w").cuda()

        return color_tensor, depth_tensor

    @torch.no_grad()
    @eval_decorator
    def generate(self, state, yaw=None):
        q_map = self.forward(state, yaw=yaw)
        return q_map

    def forward(self, x, yaw=None):
        processed_color_tensor, processed_depth_tensor = self._preprocess_state(x)

        if yaw == None:
            indices = [i for i in range(self.num_rotations)]
        else:
            index = round(yaw / (np.pi / self.num_rotations))
            indices = [index]

        output_prob = []

        for idx in indices:
            rotation_theta = np.radians(idx * (180 / self.num_rotations))

            # rotate input tensor (no grad so far)
            rotated_color_tensor = torchvision.transforms.functional.rotate(
                processed_color_tensor,
                np.rad2deg(rotation_theta),
                interpolation=torchvision.transforms.InterpolationMode.NEAREST,
            )

            rotated_depth_tensor = torchvision.transforms.functional.rotate(
                processed_depth_tensor,
                np.rad2deg(rotation_theta),
                interpolation=torchvision.transforms.InterpolationMode.NEAREST,
                fill=0,
            )
            rotated_color_tensor.requires_grad = True
            rotated_depth_tensor.requires_grad = True

            # pass through feature network (denseNet)
            extracted_features = self.features(
                rotated_color_tensor, rotated_depth_tensor
            )

            # pass through FCN, undo rotation on output predictions, upsample results
            output_prob.append(
                nn.Upsample(
                    scale_factor=16 / self._input_multiplier, mode="bilinear"
                ).forward(
                    torchvision.transforms.functional.rotate(
                        self.fcn(extracted_features),
                        np.rad2deg(-rotation_theta),
                        interpolation=torchvision.transforms.InterpolationMode.BILINEAR,
                    )
                )
            )

        # Remove extra padding and return Q-values
        if yaw != None:
            q_map = self.remove_padding(output_prob[0][0])
            return q_map

        q_maps = []
        for rotate_idx in range(len(output_prob)):
            q_map = self.remove_padding(output_prob[rotate_idx]).cpu().data.numpy()
            q_maps.append(q_map)

        grasp_predictions, _ = pack(q_maps, "* h w")
        return grasp_predictions
