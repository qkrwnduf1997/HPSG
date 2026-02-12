import time
import copy

import numpy as np
from scipy.spatial.transform import Rotation

import rtde_control
import rtde_receive


class RealUR5e:
    def __init__(
        self,
        cfg,
    ):
        self.rtde_c = rtde_control.RTDEControlInterface(cfg.ip)
        self.rtde_r = rtde_receive.RTDEReceiveInterface(cfg.ip)
        self.home_pose = list(cfg.home_pose)
        self.j_home_pose = cfg.j_home_pose
        self.box_pose = list(cfg.box_pose)

        self.movej(self.j_home_pose)

    @property
    def TCPPose(self):
        return self.rtde_r.getActualTCPPose()

    @property
    def targetTCPPose(self):
        return self.rtde_r.getTargetTCPPose()

    @property
    def TCPSpeed(self):
        return self.rtde_r.getActualTCPSpeed()

    def movej(self, q, a=1.0, v=1.2):
        """Move to position (linear in joint-space).
        Args:
            q: joint positions [q1, q2, q3, q4, q5, q6].
            a: joint acceleration of leading axis [rad/s^2].
            v: joint speed of leading axis [rad/s].
        """
        self.rtde_c.moveJ(q, acceleration=a, speed=v)

    def movel(
        self,
        pose,
        a=1.0,
        v=1.2,
        euler=True,
        check_contact=False,
    ):
        """Move to position (linear in tool-space).
        Args:
            (robot base coordinate)
            pose = target pose [x, y, z, rx, ry, rz].
            a: joint acceleration of leading axis [rad/s^2].
            v: joint speed of leading axis [rad/s].
            euler: roll,pitch,yaw to rotation vector
            contact: check contact
        """
        if euler:
            rotvec_pose = copy.deepcopy(pose)
            rpy = rotvec_pose[3:]
            rotvec = self.rpy2rotvec(rpy)
            rotvec_pose[3:] = rotvec

        if not check_contact:
            self.rtde_c.moveL(rotvec_pose, acceleration=a, speed=v)
        else:
            direction = np.array(pose) - np.array(self.TCPPose)
            target_position = np.array(pose[:3])
            dist = 10

            self.rtde_c.moveL(rotvec_pose, acceleration=a, speed=v, asynchronous=True)
            while dist >= 0.001:
                if self.rtde_c.toolContact(direction) != 0:
                    self.rtde_c.stopJ(a=20.0)
                    return True
                dist = np.linalg.norm(target_position - np.array(self.TCPPose)[:3])
                time.sleep(0.01)

        return False

    def movel_until_contact(self, pose, a=0.1, v=0.2):
        direction = np.array(pose) - np.array(self.TCPPose)
        target_pose = np.array(pose[:3])
        dist = 10

        self.rtde_c.moveL(pose, acceleration=a, speed=v, asynchronous=True)
        while self.rtde_c.toolContact(direction) == 0 and dist >= 0.001:
            dist = np.linalg.norm(target_pose - np.array(self.TCPPose)[:3])
            time.sleep(0.1)

    def movel_from_euler(self, pose, a=0.1, v=0.1):
        t_pose = copy.deepcopy(pose)
        rpy = t_pose[3:]
        rotvec = self.rpy2rotvec(rpy)
        t_pose[3:] = rotvec
        self.rtde_c.moveL(t_pose, acceleration=a, speed=v)

    def rpy2rotvec(self, rpy):
        r = Rotation.from_euler("xyz", rpy, degrees=False)
        rotvec = r.as_rotvec()
        return rotvec

    # option : radian | degree
    def get_joint_pose(self, option="degree"):
        joint_pose = self.rtde_r.getActualQ()
        if option == "degree":
            joint_pose_degree = np.rad2deg(joint_pose)
            return joint_pose_degree
        elif option == "radian":
            joint_pose_rad = joint_pose
            return joint_pose_rad
