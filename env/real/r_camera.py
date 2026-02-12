import pykinect_azure as pykinect
from pykinect_azure import (
    k4a_float2_t,
    K4A_CALIBRATION_TYPE_COLOR,
    K4A_CALIBRATION_TYPE_DEPTH,
)
from pykinect_azure.k4a import _k4a
import numpy as np


class AzureKinect(object):
    def __init__(
        self,
        cfg,
    ):
        self._color_resolution = cfg.color_resolution
        self._depth_mode = cfg.depth_mode
        self._roi_width_start = cfg.roi_width_start
        self._roi_height_start = cfg.roi_height_start

        self._init_kinect()

        self._color_intrinsics_mat = self._kinect.calibration.get_matrix(
            _k4a.K4A_CALIBRATION_TYPE_COLOR
        )
        self._depth_intrinsics_mat = self._kinect.calibration.get_matrix(
            _k4a.K4A_CALIBRATION_TYPE_DEPTH
        )

    def _init_kinect(self):
        pykinect.initialize_libraries()
        device_config = pykinect.default_configuration

        color_config = self._color_resolution
        if color_config == "OFF":
            color_resolution = pykinect.K4A_COLOR_RESOLUTION_OFF
        elif color_config == 720:
            color_resolution = pykinect.K4A_COLOR_RESOLUTION_720P
        elif color_config == 1080:
            color_resolution = pykinect.K4A_COLOR_RESOLUTION_1080P
        elif color_config == 1440:
            color_resolution = pykinect.K4A_COLOR_RESOLUTION_1440P
        elif color_config == 1536:
            color_resolution = pykinect.K4A_COLOR_RESOLUTION_1536P
        elif color_config == 2160:
            color_resolution = pykinect.K4A_COLOR_RESOLUTION_2160P
        elif color_config == 3072:
            color_resolution = pykinect.K4A_COLOR_RESOLUTION_3072P
        else:
            raise Exception("Unknown color resolution in config")

        device_config.color_resolution = color_resolution

        depth_config = self._depth_mode
        if depth_config == "OFF":
            depth_mode = pykinect.K4A_DEPTH_MODE_OFF
        elif depth_config == "NFOV_2X2BINNED":
            depth_mode = pykinect.K4A_DEPTH_MODE_NFOV_2X2BINNED
        elif depth_config == "NFOV_UNBINNED":
            depth_mode = pykinect.K4A_DEPTH_MODE_NFOV_UNBINNED
        elif depth_config == "WFOV_2X2BINNED":
            depth_mode = pykinect.K4A_DEPTH_MODE_WFOV_2X2BINNED
        elif depth_config == "WFOV_UNBINNED":
            depth_mode = pykinect.K4A_DEPTH_MODE_WFOV_UNBINNED
        elif depth_config == "PASSIVE_IR":
            depth_mode = pykinect.K4A_DEPTH_MODE_PASSIVE_IR
        else:
            raise Exception("Unknown depth mode in config")

        device_config.depth_mode = depth_mode

        self._kinect = pykinect.start_device(config=device_config)

    def get_kinect_capture(self):
        while True:
            capture = self._kinect.update()
            ret1, color_image = capture.get_color_image()
            ret2, transformed_depth_image = capture.get_transformed_depth_image()

            if not ret1 or not ret2:
                continue
            break

        return color_image, transformed_depth_image

    def pixel_to_color_cam(self, pixel, depth):
        pix_x = pixel[0]
        pix_y = pixel[1]
        pix_depth = depth * 1000  # meter -> millimeter

        pix_k4a = k4a_float2_t((pix_x, pix_y))

        cam_coordinate = self._kinect.calibration.convert_2d_to_3d(
            pix_k4a, pix_depth, K4A_CALIBRATION_TYPE_COLOR, K4A_CALIBRATION_TYPE_COLOR
        )
        cam_coordinate = np.array(
            [cam_coordinate.xyz.x, cam_coordinate.xyz.y, cam_coordinate.xyz.z, 1000]
        )
        return cam_coordinate / 1000  # millimeter -> meter
