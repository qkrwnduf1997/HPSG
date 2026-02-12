import os
from dataclasses import dataclass

from dm_control import mjcf
from dm_control.entities.manipulators import base
from dm_control.utils import transformations
from dm_control.utils import inverse_kinematics as ik


@dataclass
class Grasp6D:
    x: float
    y: float
    z: float
    roll: float
    pitch: float
    yaw: float


class UR5e(base.RobotArm):
    def _build(self, cfg):
        xml_path = os.path.join(
            os.path.dirname(os.path.realpath(__file__)), cfg.name + ".xml"
        )
        self._mjcf_root = mjcf.from_path(xml_path)
        self._mjcf_root.model = cfg.name
        self._class = cfg.name
        self._home_pose = cfg.home_pose

        self._joints = self._mjcf_root.find_all("joint")
        self._wrist_site = self._mjcf_root.find("site", "attachment_site")
        self._bodies = self.mjcf_model.find_all("body")
        self._actuators = self.mjcf_model.find_all("actuator")
        # Add torque sensors.
        # self._joint_torque_sensors = [
        #     _add_torque_sensor(joint) for joint in self._joints]

        self._joint_names = []
        self._joint_ids = []
        for i in self.joints:
            self._joint_names.append(self._class + "/" + i.name)

        self._actuator_names = []
        for i in self._actuators:
            self._actuator_names.append(self._class + "/" + i.name)

    def _build_observables(self):
        return super()._build_observables()

    def set_joint_ids(self, physics):
        ids = []
        for joint_name in self._joint_names:
            ids.append(
                physics.named.data.qpos.axes[0].convert_key_item(joint_name).start
            )
        self._joint_ids = ids

    @property
    def joints(self):
        return self._joints

    @property
    def actuators(self):
        return self._actuators

    @property
    def wrist_site(self):
        return self._wrist_site

    @property
    def mjcf_model(self):
        return self._mjcf_root

    def set_control(self, physics, control):
        """Sets the control command for the robot arm.

        Args:
            physics: An instance of `Physics`.
            control (list): A list of six joint angles (in radians) representing
            the desired control command for the UR5e joints in the
            following order: [shoulder_pan, shoulder_lift, elbow, wrist_1,
            wrist_2, wrist_3].
        """
        physics.named.data.ctrl[self._actuator_names] = control

    def set_to_pose(self, physics, target_pos):
        """Sets the robot arm to a desired end-effector pose. = teleport

        Args:
            physics: An instance of `Physics`.
            target_pos (dict): A dictionary containing the desired end-effector
            position and orientation in the form {'x': float, 'y': float, 'z': float,
            'roll': float, 'pitch': float, 'yaw': float}.
        """
        target_qpos = self.inverse_kinematics(physics, target_pos)
        physics.named.data.qpos[self._joint_names] = target_qpos
        # self.set_control(physics, target_qpos)
        physics.step(nstep=1)

    def reset(self, physics):
        """Resets the robot arm to its initial pose.

        Args:
            physics: An instance of `Physics`.
        """
        physics.named.data.qpos[self._joint_names] = self._home_pose
        self.set_control(physics, self._home_pose)
        physics.step(nstep=1)

    def inverse_kinematics(self, physics, target_pos):
        """Computes the inverse kinematics of the robot arm to reach a desired
        end-effector pose.

        Args:
            physics: An instance of `Physics`.
            target_pos: A dictionary containing the desired end-effector position
            and orientation in the form {'x': float, 'y': float, 'z': float,
            'roll': float, 'pitch': float, 'yaw': float}.

        Returns:
            A list of six joint angles (in radians) that achieve the desired
            end-effector pose.
        """
        i = 1
        target_xpos = [target_pos.x * i, target_pos.y * i, target_pos.z * i]
        target_euler = [target_pos.roll, target_pos.pitch, target_pos.yaw]
        target_quat = transformations.euler_to_quat(target_euler)

        ik_result = ik.qpos_from_site_pose(
            physics=physics,
            site_name=self._class + "/" + self._wrist_site.name,
            target_pos=target_xpos,
            target_quat=target_quat,
            joint_names=self._joint_names,
            # inplace=True,
        )
        physics.step(nstep=1)
        target_qpos = [ik_result.qpos[i] for i in self._joint_ids]
        return target_qpos
