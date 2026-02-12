import os

from dm_control import mjcf
from dm_control.entities.manipulators import base


class Robotiq2F85(base.RobotHand):
    def _build(self, cfg):
        xml_path = os.path.join(
            os.path.dirname(os.path.realpath(__file__)), cfg.name + ".xml"
        )
        self._mjcf_root = mjcf.from_path(xml_path)
        self._mjcf_root.model = cfg.name
        self._min_length = cfg.min_length

        self._bodies = self.mjcf_model.find_all("body")
        self._joints = self.mjcf_model.find_all("joint")
        self._tool_center_point = self.mjcf_model.find("site", "pinch")
        self._grip_site = self.mjcf_model.find("site", "pinch")
        self._pinch_site = self.mjcf_model.find("site", "pinch")

        # set collision geom names
        geoms = self.mjcf_model.find_all("geom")
        self.num_collision_geoms = 0
        for item in geoms:
            if item.dclass.dclass != "visual":
                item._attributes["name"].value = f"collision_{self.num_collision_geoms}"
                self.num_collision_geoms += 1

    def _build_observables(self):
        return super()._build_observables()

    @property
    def tool_center_point(self):
        return self._tool_center_point

    @property
    def joints(self):
        return self._joints

    @property
    def actuators(self):
        return tuple(self.mjcf_model.find_all("actuator"))

    @property
    def grip_site(self):
        return self._grip_site

    @property
    def pinch_site(self):
        return self._pinch_site

    @property
    def mjcf_model(self):
        return self._mjcf_root

    def set_grasp(self, physics, control):
        """Sets the control command for the gripper.

        Args:
            physics: An instance of `Physics`.
            control: The control command for the gripper, which should be between
            0 and 255.
        """
        physics.bind(self.actuators).ctrl = control
        physics.step(nstep=20)
        # NOTE: Large step breaks reward detection

    def open(self, physics):
        self.set_grasp(physics, 0)

    def close(self, physics):
        self.set_grasp(physics, 255)

    def reset(self, physics):
        self.set_grasp(physics, 0)
