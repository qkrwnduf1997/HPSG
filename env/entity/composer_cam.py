from typing import NamedTuple

import numpy as np

from dm_control import composer, mjcf
from dm_control.composer.observation import observable


class ColorCamera(observable.MJCFCamera):
    def _callable(self, physics):
        def get_observation():
            pixels = physics.render(
                height=self._height,
                width=self._width,
                camera_id=self._mjcf_element.full_identifier,
                depth=self._depth,
                segmentation=self._segmentation,
                scene_option=self._scene_option,
                render_flag_overrides=self._render_flag_overrides,
            )
            return pixels

        return get_observation


class HeightmapCamera(observable.MJCFCamera):
    def _callable(self, physics):
        def get_observation():
            pixels = physics.render(
                height=self._height,
                width=self._width,
                camera_id=self._mjcf_element.full_identifier,
                depth=self._depth,
                segmentation=self._segmentation,
                scene_option=self._scene_option,
                render_flag_overrides=self._render_flag_overrides,
            )
            pixels -= np.max(pixels)
            depth_heightmap = -pixels
            depth_heightmap[depth_heightmap < 0.00001] = 0
            depth_heightmap[np.isnan(depth_heightmap)] = 0
            return np.atleast_3d(depth_heightmap)

        return get_observation


class DepthCamera(observable.MJCFCamera):
    def _callable(self, physics):
        def get_observation():
            pixels = physics.render(
                height=self._height,
                width=self._width,
                camera_id=self._mjcf_element.full_identifier,
                depth=self._depth,
                segmentation=self._segmentation,
                scene_option=self._scene_option,
                render_flag_overrides=self._render_flag_overrides,
            )
            return np.atleast_3d(pixels)

        return get_observation


class CameraObservables(composer.Observables):
    @composer.observable
    def color(self):
        model = self._entity.mjcf_model.find("camera", "cam")
        return ColorCamera(
            model, height=self._entity._width, width=self._entity._height, buffer_size=0
        )

    @composer.observable
    def depth(self):
        model = self._entity.mjcf_model.find("camera", "cam")
        return DepthCamera(
            model,
            depth=True,
            height=self._entity._width,
            width=self._entity._height,
        )

    @composer.observable
    def heightmap(self):
        model = self._entity.mjcf_model.find("camera", "cam")
        return HeightmapCamera(
            model,
            depth=True,
            height=self._entity._width,
            width=self._entity._height,
        )


class CameraMatrices(NamedTuple):
    image: np.ndarray
    focal: np.ndarray
    intrinsic: np.ndarray
    rotation: np.ndarray
    translation: np.ndarray


class Camera(composer.Entity):
    def _build(self, cfg) -> None:
        self._name = cfg.name + "_cam"
        self._class = self._name + "/" + "cam"
        self._pos = cfg.pos
        self._euler = cfg.euler
        self._width, self._height = cfg.resolution

        self._mjcf_model = mjcf.RootElement(self._name)
        self._mjcf_model.worldbody.add(
            "camera", name="cam", pos=self._pos, euler=self._euler
        )

    def _build_observables(self):
        return CameraObservables(self)

    @property
    def matrix(self):
        return self._matrix

    def set_matrix(self, physics):
        pos = physics.named.data.cam_xpos[self._class]
        rot = physics.named.data.cam_xmat[self._class].reshape(3, 3)
        fov = physics.named.model.cam_fovy[self._class]

        # Translation matrix (4x4).
        translation = np.eye(4)
        translation[0:3, 3] = pos

        # Rotation matrix (4x4).
        rotation = np.eye(4)
        rotation[0:3, 0:3] = rot

        # Focal transformation matrix (3x4).
        focal_scaling = (1.0 / np.tan(np.deg2rad(fov) / 2)) * self._height / 2.0
        focal = np.diag([-focal_scaling, focal_scaling, 1.0, 0])[0:3, :]

        # Image matrix (3x3).
        image = np.eye(3)
        image[0, 2] = (self._width - 1) / 2.0
        image[1, 2] = (self._height - 1) / 2.0

        intrinsic = abs(focal[0:3, 0:3])
        intrinsic[0, 2] = image[0, 2]
        intrinsic[1, 2] = image[1, 2]

        self._matrix = CameraMatrices(
            image=image,
            focal=focal,
            intrinsic=intrinsic,
            rotation=rotation,
            translation=translation,
        )

    def pixel_to_cam(self, pixel, depth):
        """pixel coordinate to camera coordinate"""
        pixel_coordinate = np.append(pixel, 1)
        inverse_intrinsic = np.linalg.inv(self.matrix.intrinsic)
        normalized_pixel_coordinate = inverse_intrinsic @ pixel_coordinate
        scale = self.matrix.translation[2, 3]

        cam_coordinate = np.empty(4)
        cam_coordinate[0:3] = scale * normalized_pixel_coordinate
        cam_coordinate[2] = depth
        cam_coordinate[3] = 1

        return cam_coordinate

    @property
    def mjcf_model(self):
        return self._mjcf_model
