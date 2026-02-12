import random
from collections import namedtuple, OrderedDict

import torch
import torchvision
import numpy as np
import cv2
from scipy import ndimage
import matplotlib.pyplot as plt
from einops import rearrange
from tqdm import tqdm

Memory = namedtuple("Memory", ["s_tm1", "a_tm1", "r_tm1", "s_t", "changed"])


def exists(val):
    return val is not None


def eval_decorator(fn):
    def inner(self, *args, **kwargs):
        was_training = self.training
        self.eval()
        out = fn(self, *args, **kwargs)
        self.train(was_training)
        return out

    return inner


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def log_episode(episode, t_iter, step, ep_grasp_success):
    pre = f"\n========= Episode : {episode} =========\n"
    i = f"total iteration      : {t_iter:6}\n"
    ga = f"grasp attempts       : {step+1:6}\n"
    gs = f"grasp success        : {ep_grasp_success:6}\n"

    sr = np.round((ep_grasp_success / (step + 1)) * 100, 2)

    t_sr = f"grasp success ratio  : {sr:6} %"
    eval_msg = pre + i + ga + gs + t_sr

    return eval_msg


def state_changed(s_tm1, s_t, threshold=300):
    for _, val in s_tm1.items():
        if val.shape[3] == 1:
            s_tm1_depth = rearrange(val, "1 h w 1 -> h w")
    for _, val in s_t.items():
        if val.shape[3] == 1:
            s_t_depth = rearrange(val, "1 h w 1 -> h w")
    depth_diff = abs(s_tm1_depth - s_t_depth)
    depth_diff[np.isnan(depth_diff)] = 0
    depth_diff[depth_diff > 0.3] = 0
    depth_diff[depth_diff < 0.01] = 0
    depth_diff[depth_diff > 0] = 1
    if np.sum(depth_diff) > threshold:
        return True
    return False


class epi_bar(tqdm):
    def __init__(self, limit):
        super().__init__(
            range(limit), desc="episode", position=0, colour="#ff5370", ncols=100
        )


class step_bar(tqdm):
    def __init__(self, limit):
        super().__init__(
            range(limit),
            desc="step",
            position=1,
            leave=False,
            colour="#ffcb6b",
            ncols=100,
        )


### Visualization ###


def get_prediction_vis(predictions, color_image, best_pix_ind):
    canvas = None
    num_rotations = predictions.shape[0]
    for canvas_row in range(int(num_rotations / 4)):
        tmp_row_canvas = None
        for canvas_col in range(4):
            rotate_idx = canvas_row * 4 + canvas_col
            prediction_vis = predictions[rotate_idx, :, :].copy()

            # prediction_vis = np.clip(prediction_vis, 0, 1)
            prediction_vis = (prediction_vis - prediction_vis.min()) / (
                prediction_vis.max() - prediction_vis.min()
            )
            prediction_vis.shape = (predictions.shape[1], predictions.shape[2])
            prediction_vis = cv2.applyColorMap(
                (prediction_vis * 255).astype(np.uint8), cv2.COLORMAP_JET
            )
            if rotate_idx == best_pix_ind[0]:
                prediction_vis = cv2.circle(
                    prediction_vis,
                    (int(best_pix_ind[2]), int(best_pix_ind[1])),
                    7,
                    (0, 0, 255),
                    2,
                )
            prediction_vis = ndimage.rotate(
                prediction_vis,
                rotate_idx * (180.0 / num_rotations),
                reshape=False,
                order=0,
            )
            background_image = ndimage.rotate(
                color_image,
                rotate_idx * (180.0 / num_rotations),
                reshape=False,
                order=0,
            )
            prediction_vis = (
                0.5 * cv2.cvtColor(background_image, cv2.COLOR_RGB2BGR)
                + 0.5 * prediction_vis
            ).astype(np.uint8)
            if tmp_row_canvas is None:
                tmp_row_canvas = prediction_vis
            else:
                tmp_row_canvas = np.concatenate(
                    (tmp_row_canvas, prediction_vis), axis=1
                )
        if canvas is None:
            canvas = tmp_row_canvas
        else:
            canvas = np.concatenate((canvas, tmp_row_canvas), axis=0)

    return canvas


def surface_plot(value_map):
    clip_min = 0
    clip_max = 10

    value_map = value_map.T
    norm = torchvision.transforms.Normalize(value_map.mean(), value_map.std())
    value_map = norm(value_map)
    value_map = rearrange(value_map, "h w 1 -> h w")

    wx, hy = value_map.shape
    xx = np.arange(wx)
    yy = np.arange(hy)
    zz = []
    for x in range(wx):
        for y in range(hy):
            zz.append(value_map[x, y])

    X, Y = np.meshgrid(xx, yy)
    Z = np.asarray(zz, dtype=np.float16).reshape((hy, wx))

    fig = plt.figure(figsize=(10, 10))
    ax = plt.axes(projection="3d")
    surf = ax.plot_surface(
        X, Y, Z, cmap="jet", edgecolor="none", antialiased=True, linewidth=0
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_zlim(clip_min, clip_max)
    ax.set_title("3D surface plot", fontsize=20)
    ax.azim = 70
    ax.elev = 50
    ax.set_box_aspect(None, zoom=1)
    fig.colorbar(surf, shrink=0.5, aspect=15, pad=-0.05)
    plt.tight_layout()
    plt.show()


def draw_grasp(img, actions):
    resolution = 0.001995089
    finger_thickness = 0.013 / resolution
    finger_width = 0.022 / resolution
    gripper_width = 0.085 / resolution  # - finger_thickness
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 255, 255)]

    canvas = img.copy()

    for i, action in enumerate(actions):
        angle = -action[3]  # - np.deg2rad(90)  # radian
        perp_angle = -action[3] + np.deg2rad(90)

        gripper_width_outer_p1 = (
            int(
                round(
                    action[0] + (gripper_width / 2 + finger_thickness) * np.cos(angle)
                )
            ),
            int(
                round(
                    action[1] - (gripper_width / 2 + finger_thickness) * np.sin(angle)
                )
            ),
        )
        gripper_width_outer_p2 = (
            int(
                round(
                    action[0] - (gripper_width / 2 + finger_thickness) * np.cos(angle)
                )
            ),
            int(
                round(
                    action[1] + (gripper_width / 2 + finger_thickness) * np.sin(angle)
                )
            ),
        )
        canvas = cv2.circle(canvas, (action[0], action[1]), 2, colors[i])
        canvas = cv2.line(
            canvas, gripper_width_outer_p1, gripper_width_outer_p2, colors[i], 1
        )

        finger_1_p1 = (
            int(
                round(gripper_width_outer_p1[0] + finger_width / 2 * np.cos(perp_angle))
            ),
            int(
                round(gripper_width_outer_p1[1] - finger_width / 2 * np.sin(perp_angle))
            ),
        )
        finger_1_p2 = (
            int(
                round(gripper_width_outer_p1[0] - finger_width / 2 * np.cos(perp_angle))
            ),
            int(
                round(gripper_width_outer_p1[1] + finger_width / 2 * np.sin(perp_angle))
            ),
        )
        canvas = cv2.line(canvas, finger_1_p1, finger_1_p2, colors[i], 1)

        finger_2_p1 = (
            int(
                round(gripper_width_outer_p2[0] + finger_width / 2 * np.cos(perp_angle))
            ),
            int(
                round(gripper_width_outer_p2[1] - finger_width / 2 * np.sin(perp_angle))
            ),
        )
        finger_2_p2 = (
            int(
                round(gripper_width_outer_p2[0] - finger_width / 2 * np.cos(perp_angle))
            ),
            int(
                round(gripper_width_outer_p2[1] + finger_width / 2 * np.sin(perp_angle))
            ),
        )
        canvas = cv2.line(canvas, finger_2_p1, finger_2_p2, colors[i], 1)

        gripper_width_inner_p1 = (
            int(round(action[0] + (gripper_width / 2) * np.cos(angle))),
            int(round(action[1] - (gripper_width / 2) * np.sin(angle))),
        )
        gripper_width_inner_p2 = (
            int(round(action[0] - (gripper_width / 2) * np.cos(angle))),
            int(round(action[1] + (gripper_width / 2) * np.sin(angle))),
        )

        finger_3_p1 = (
            int(
                round(gripper_width_inner_p1[0] + finger_width / 2 * np.cos(perp_angle))
            ),
            int(
                round(gripper_width_inner_p1[1] - finger_width / 2 * np.sin(perp_angle))
            ),
        )
        finger_3_p2 = (
            int(
                round(gripper_width_inner_p1[0] - finger_width / 2 * np.cos(perp_angle))
            ),
            int(
                round(gripper_width_inner_p1[1] + finger_width / 2 * np.sin(perp_angle))
            ),
        )
        canvas = cv2.line(canvas, finger_3_p1, finger_3_p2, colors[i], 1)

        finger_4_p1 = (
            int(
                round(gripper_width_inner_p2[0] + finger_width / 2 * np.cos(perp_angle))
            ),
            int(
                round(gripper_width_inner_p2[1] - finger_width / 2 * np.sin(perp_angle))
            ),
        )
        finger_4_p2 = (
            int(
                round(gripper_width_inner_p2[0] - finger_width / 2 * np.cos(perp_angle))
            ),
            int(
                round(gripper_width_inner_p2[1] + finger_width / 2 * np.sin(perp_angle))
            ),
        )
        canvas = cv2.line(canvas, finger_4_p1, finger_4_p2, colors[i], 1)
        canvas = cv2.putText(
            canvas,
            str(i),
            finger_2_p1,
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=1.0,
            color=colors[i],
            thickness=2,
        )
    canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    canvas = cv2.resize(canvas, dsize=(800, 800), interpolation=cv2.INTER_CUBIC)

    return canvas


### for RM ###


def cycle(loader):
    while True:
        for data in loader:
            yield data


class RGBDepthDataset(torch.utils.data.Dataset):
    def __init__(self, color_dataset, depth_dataset, device):
        super().__init__()
        self._color_dataset = color_dataset
        self._depth_dataset = depth_dataset
        if len(self._color_dataset) != len(self._depth_dataset):
            raise Exception(
                "Color and Depth dataset length doesn't match,"
                f"Color: {len(self._color_dataset)},"
                f"Depth: {len(self._depth_dataset)}"
            )
        self._device = device

        self._image_width, self._image_height = self._depth_dataset[0]["image"].size

    def __len__(self):
        return min(len(self._color_dataset), len(self._depth_dataset))

    def __getitem__(self, index):
        color_image = self._color_dataset[index]["image"]
        color_array = rearrange(
            np.array(color_image, dtype=np.uint8), "h w c -> 1 h w c"
        )
        depth_image = self._depth_dataset[index]["image"]
        depth_array = np.array(depth_image) / 255
        depth_array = depth_array.astype(np.float32)
        depth_array = rearrange(depth_array, "h w -> 1 h w 1")
        state = OrderedDict([("color", color_array), ("depth", depth_array)])

        actions = eval(self._color_dataset[index]["action"])
        labels = eval(self._color_dataset[index]["label"])

        return state, actions, labels
