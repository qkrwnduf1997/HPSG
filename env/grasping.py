import random
from collections import OrderedDict

import cv2
import numpy as np
from einops import rearrange
from dm_control import composer
from dm_control.utils import transformations

from env import (
    Binpicking,
    UR5e,
    Grasp6D,
    Robotiq2F85,
    Camera,
    load_objects,
    RealUR5e,
    RealRobotiq2F85,
    AzureKinect,
)


def sample_pose(x_range=(-1, 1), y_range=(-1, 1), z_range=(-1, 1)):
    x = np.random.uniform(low=x_range[0], high=x_range[1])
    y = np.random.uniform(low=y_range[0], high=y_range[1])
    z = np.random.uniform(low=z_range[0], high=z_range[1])
    roll = np.random.uniform(low=0, high=2 * np.pi)
    pitch = np.random.uniform(low=0, high=2 * np.pi)
    yaw = np.random.uniform(low=0, high=2 * np.pi)
    quaternion = list(transformations.euler_to_quat([roll, pitch, yaw]))
    position = [x, y, z]
    return position, quaternion


def linear_interpolation(start_point, end_point, interval):
    distance = np.linalg.norm(end_point - start_point)
    n_points = int(distance / interval) + 1
    unit_vector = (end_point - start_point) / distance
    points = np.array(
        [start_point + unit_vector * distance * t for t in np.linspace(0, 1, n_points)]
    )
    return points


class Grasping(composer.Task):
    def __init__(
        self,
        task_cfg,
        objects,
    ):
        self._cfg = task_cfg
        # arena
        self._arena = Binpicking(self._cfg.arena)

        # robot
        self._robot = UR5e(self._cfg.robot)
        self._arena.attach(self._robot)

        # gripper
        self._gripper = Robotiq2F85(self._cfg.gripper)
        self._robot.wrist_site.attach(self._gripper.mjcf_model)
        self._gripper_collision_geom_ids = []

        # objects
        self._objects = objects
        for i, item in enumerate(self._objects):
            # attach object to arena
            frame = self.root_entity.attach(
                item, self._arena.mjcf_model.find("site", f"spawn_{i}")
            )
            frame.add("freejoint")
        self._max_spawn_object = self._cfg.object.max_spawn_objects
        self._object_collision_geom_ids = []

        # camera
        self._camera = {"bird": Camera(self._cfg.bird_cam)}
        self._camera["bird"].observables.color.enabled = True
        if self._cfg.state_mode == "rgbd":
            self._camera["bird"].observables.depth.enabled = True
        elif self._cfg.state_mode == "heightmap":
            self._camera["bird"].observables.heightmap.enabled = True
        else:
            raise Exception("Unknown state mode")

        # rendering
        self._render_mode = self._cfg.render_mode
        if self._render_mode == "main":
            self._camera["main"] = Camera(self._cfg.main_cam)
        for camera in self._camera.values():
            self._arena.attach(camera)

        # Variables
        self._episode_reward = 0
        self._workspace = self._cfg.workspace
        self._gripper_z_offset = self._gripper._min_length
        self._spawn_height = self._cfg.spawn_height
        self.gripper_com_dist = 0.0

        # Flags
        self.collision_flag = False
        self._is_initialized = False
        self._reward_flag = False

        self.root_entity.mjcf_model.option.cone = "elliptic"
        self.root_entity.mjcf_model.option.flag.multiccd = "enable"
        self.root_entity.mjcf_model.option.impratio = 10

        # Debug
        # self.write_xml()
        self._is_testing = task_cfg.is_testing

    def after_compile(self, physics, random_state):
        # Initialize some parts which requires physics
        if not self._is_initialized:
            for camera in self._camera.values():
                camera.set_matrix(physics)

            self.robot.set_joint_ids(physics)
            self._joint_names = physics.named.model.jnt_type.axes[0]._names

            # set object collision geom ids
            for item in self._objects:
                for i in range(item.num_collision_geoms):
                    name = f"{item.mjcf_model.model}//unnamed_geom_{i+1}"
                    self._object_collision_geom_ids.append(physics.data.geom(name).id)

            # set gripper collision geom ids
            for i in range(self.gripper.num_collision_geoms):
                geom_name = f"ur5e/robotiq_2f85/collision_{i}"
                self._gripper_collision_geom_ids.append(physics.data.geom(geom_name).id)

            self._is_initialized = True

    @property
    def root_entity(self):
        return self._arena

    @property
    def robot(self):
        return self._robot

    @property
    def gripper(self):
        return self._gripper

    @property
    def camera(self):
        return self._camera

    def write_xml(self):
        from xml.etree.ElementTree import ElementTree

        tree = ElementTree(self.root_entity.mjcf_model.to_xml())
        tree.write("world.xml")

    def initialize_episode(self, physics, random_state):
        self._episode_reward = 0
        self.robot.reset(physics)
        self.gripper.reset(physics)
        self.spawn_object(
            physics,
            random_num=self._cfg.random_number_start,
            individual=self._cfg.individual_scene,
        )
        physics.step(nstep=500)

    def before_step(self, physics, action, random_state):
        self.collision_flag = False

        action_pix = action[0:2]  # action pixel pose (int) : (x, y)
        action_height = action[2]  # pixel pose's height map (float-z)
        action_yaw = -round(np.deg2rad(90) - action[3], 5)  # [-pi/2, pi/2]

        action_pos = self.pixel_to_world(pixel=action_pix, depth=action_height)

        # set robot to target pose (except height)
        clipped_x = np.clip(action_pos[0], self._workspace[0][0], self._workspace[0][1])
        clipped_y = np.clip(action_pos[1], self._workspace[1][0], self._workspace[1][1])
        grasp_pose = Grasp6D(
            x=clipped_x, y=clipped_y, z=0.3, roll=np.pi, pitch=0, yaw=action_yaw
        )
        self.robot.set_to_pose(physics, grasp_pose)

        # going down
        if self._cfg.state_mode == "rgbd":
            original_height = action_pos[2]
        elif self._cfg.state_mode == "heightmap":
            original_height = self._cfg.bird_cam.pos[2] - action_pos[2]
        else:
            raise KeyError

        grasp_pose.z = np.clip(
            original_height + self._gripper_z_offset,
            self._workspace[2][0],
            self._workspace[2][1],
        )

        self.collision_flag = self._movel(physics, grasp_pose, check_collision=True)

        # gripper close
        self.gripper.close(physics)
        for _ in range(100):
            self.render(physics)
            physics.step(1)

        # pickup object
        grasp_pose.z += self._spawn_height * 1.5
        self._movel(physics, grasp_pose)

        nearest = 1e5
        grasp_position = np.array((grasp_pose.x, grasp_pose.y, grasp_pose.z))
        for i in range(self._cfg.object.num_objects):
            com = physics.named.data.subtree_com[f"object_{i}/"]
            dist = np.linalg.norm(com - grasp_position)
            if dist < nearest:
                nearest = dist
        self.gripper_com_dist = nearest

    def after_step(self, physics, random_state):
        result = self._check_grasp(physics)
        self._reward_flag = result
        self.robot.reset(physics)
        self.gripper.reset(physics)
        physics.step(nstep=100)

    def should_terminate_episode(self, physics):
        # condition 1 : exceed episode reward remit
        if self._episode_reward >= self._max_spawn_object:
            return True

        # condition 2 : no object left in the workspace
        item_left = False
        x_range = self._workspace[0]
        y_range = self._workspace[1]
        for item in self._objects:
            centroid_site_name = item.mjcf_model.model + "/centroid"
            centroid_pos = physics.data.site(centroid_site_name).xpos.copy()
            if (x_range[0] <= centroid_pos[0] <= x_range[1]) and (
                y_range[0] <= centroid_pos[1] <= y_range[1]
            ):
                item_left = True
                break

        if not item_left:
            return True

    def get_reward(self, physics):
        if self._reward_flag:
            self._episode_reward += 1
            self._reward_flag = False
            return int(1)
        return 0

    def _check_grasp(self, physics):
        for item in self._objects:
            name = item.mjcf_model.model + "/"
            body_name = name + "main_geom"
            if physics.named.data.geom_xpos[body_name, "z"] > self._spawn_height * 0.8:
                position, quaternion = sample_pose(
                    x_range=self._arena.drop_off_range[0],
                    y_range=self._arena.drop_off_range[1],
                    z_range=(self._spawn_height, self._spawn_height),
                )
                physics.named.data.qpos[name] = position + quaternion
                physics.step(nstep=1)
                return True
        return False

    def spawn_object(self, physics, random_num=False, individual=False):
        x_min = min(self._arena.pick_up_range[0])
        x_max = max(self._arena.pick_up_range[0])
        y_min = min(self._arena.pick_up_range[1])
        y_max = max(self._arena.pick_up_range[1])

        if random_num:
            num = np.random.randint(1, high=(self._max_spawn_object + 1))
        else:
            num = self._max_spawn_object

        if individual:
            num_types = self._objects[0].num_types
            obj_no = np.random.randint(0, high=(num_types))
            sampled_objects = []
            for i, item in enumerate(self._objects):
                if i % num_types == obj_no:
                    sampled_objects.append(item)
                if len(sampled_objects) >= num:
                    break
        else:
            sampled_objects = random.sample(self._objects, num)

        for item in sampled_objects:
            while True:
                position, quaternion = sample_pose(
                    x_range=self._arena.pick_up_range[0],
                    y_range=self._arena.pick_up_range[1],
                    z_range=(0.1, 0.2),
                )
                item.set_pose(physics, position=position, quaternion=quaternion)
                physics.step(nstep=150)
                item.set_velocity(
                    physics, velocity=np.zeros(3), angular_velocity=np.zeros(3)
                )
                self.render(physics)
                position, _ = item.get_pose(physics)
                x, y, z = position[:3]

                if (x_min <= x <= x_max) and (y_min <= y <= y_max):
                    break

    def check_contact(self, physics):
        """Checks if there is any contact between two groups of geoms.

        Args:
            geoms_1: A list of integer indices representing the geoms in the first group.
            geoms_2: A list of integer indices representing the geoms in the second group.

        Returns:
            A boolean indicating whether there is any contact between the two groups of geoms.
        """
        for i in range(physics.data.ncon):
            c1_in_g1 = physics.data.contact.geom1[i] in self._gripper_collision_geom_ids
            c2_in_g1 = physics.data.contact.geom2[i] in self._gripper_collision_geom_ids
            if c1_in_g1 or c2_in_g1:
                return True
        return False

    def _movel(self, physics, target_pos, check_collision=False):
        wrist_full_name = self.robot._class + "/" + self.robot._wrist_site.name
        current_xpos = physics.named.data.site_xpos[wrist_full_name].copy()
        target_xpos = [target_pos.x, target_pos.y, target_pos.z]

        path_xpos = linear_interpolation(
            start_point=current_xpos, end_point=target_xpos, interval=0.0015
        )

        # Check Collision between Robot and Objects
        collision_trigger = False

        # Interpolation path & point
        for next_point_xpos in path_xpos:
            # set joint control
            next_point_pos = target_pos
            next_point_pos.x, next_point_pos.y, next_point_pos.z = next_point_xpos
            next_point_qpos = self.robot.inverse_kinematics(physics, next_point_pos)
            self.robot.set_control(physics, next_point_qpos)
            # Step until reached control target
            while True:
                # update current xpos
                current_point_xpos = physics.named.data.site_xpos[
                    wrist_full_name
                ].copy()

                if check_collision:
                    collision_trigger = self.check_contact(physics)
                    if collision_trigger:
                        check_collision = False

                physics.step(nstep=20)
                self.render(physics)

                next_point_xpos = physics.named.data.site_xpos[wrist_full_name].copy()
                if np.allclose(current_point_xpos, next_point_xpos, rtol=0, atol=2e-3):
                    break

        physics.step(50)
        return collision_trigger

    def render(self, physics):
        if self._render_mode == "main":
            title = "Main View"
            frame = physics.render(camera_id="main_cam/cam", width=1024, height=768)
        elif self._render_mode == "bird":
            title = "Bird View"
            frame = physics.render(camera_id="bird_cam/cam", width=224, height=224)
        else:
            return
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        cv2.imshow(title, frame)
        cv2.waitKey(1)

    def pixel_to_world(self, pixel, depth):
        # pixel to cam
        camera_coordinate = self._camera["bird"].pixel_to_cam(pixel, depth)

        # cam to world
        transformation = np.eye(4)
        camera_rotation = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
        transformation[0:3, 0:3] = (
            self._camera["bird"].matrix.rotation[0:3, 0:3] @ camera_rotation
        )
        transformation[0:3, 3] = self._camera["bird"].matrix.translation[0:3, 3]
        world_coordinate = transformation @ camera_coordinate
        return world_coordinate[:-1]

    def make_snapshot(self, physics):
        joint_snapshot = []
        for joint in self._joint_names:
            qpos = list(physics.named.data.qpos[joint])
            qvel = list(physics.named.data.qvel[joint])
            joint_snapshot.append([qpos, qvel])

        return joint_snapshot

    def load_snapshot(self, snapshot, physics):
        for i, joint in enumerate(self._joint_names):
            physics.named.data.qpos[joint] = snapshot[i][0]
            physics.named.data.qvel[joint] = snapshot[i][1]
            physics.step(nstep=1)


class RealGrasping:
    def __init__(
        self,
        task_cfg,
    ):
        self._cfg = task_cfg
        self._448mm_to_px = task_cfg._448mm_to_px
        self._workspace = task_cfg.workspace
        self._cam_to_robot_mat = task_cfg.cam_to_robot_mat
        self._cam_height = task_cfg.cam_height
        self._cam_height_diff = 0.33  # 0.33 = real_camera height - sim_camera height

        self._gripper = RealRobotiq2F85(task_cfg.gripper)
        self._robot = RealUR5e(task_cfg.robot)
        self._camera = AzureKinect(task_cfg.camera)

        self._max_spawn_objects = task_cfg.max_spawn_objects
        self._episode_reward = 0

        self.contact_flag = False

    def set_objects(self):
        workspace_center_x = self._cam_to_robot_mat[0][3]
        workspace_center_y = self._cam_to_robot_mat[1][3]
        box_width = 0.300
        ready_height = 0.500
        grasp_height = 0.290
        box_ready_pose = [
            workspace_center_x + 0.360,
            workspace_center_y,
            ready_height,
            3.14,
            0.0,
            3.14,
        ]
        box_grasp_pose = [
            workspace_center_x + 0.360,
            workspace_center_y,
            grasp_height,
            3.14,
            0.0,
            3.14,
        ]
        box_set_pose = [
            workspace_center_x - box_width / 2,
            workspace_center_y,
            grasp_height,
            3.14,
            0.0,
            3.14,
        ]
        box_after_pose = [
            workspace_center_x - box_width / 2,
            workspace_center_y,
            ready_height,
            3.14,
            0.0,
            3.14,
        ]

        self._robot.movel(box_ready_pose)
        self._robot.movel(box_grasp_pose)
        self._gripper.close()
        self._robot.movel(box_set_pose, a=0.1, v=0.2)
        self._robot.movel(box_after_pose)
        self._robot.movel(box_ready_pose)
        self._robot.movel(box_grasp_pose)
        self._gripper.open()

    def pixel_to_robot(self, pixel, depth):
        pix = self._448mm_to_px
        pixel_x = int(pixel[0] * (pix / 224) + (640 - pix / 2))
        pixel_y = int(pixel[1] * (pix / 224) + (360 - pix / 2))
        cam_coord = self._camera.pixel_to_color_cam(
            [pixel_x, pixel_y], self._cam_height
        )
        cam_coord[2] = depth
        robot_coord = np.dot(self._cam_to_robot_mat, cam_coord)
        return robot_coord

    def reset(self):
        self._episode_reward = 0

        crop_width = crop_height = self._448mm_to_px
        h, w = 1280, 720
        mid_x, mid_y = w // 2, h // 2
        offset_x, offset_y = crop_width // 2, crop_height // 2

        # move robot to home pose
        self._robot.movej(self._robot.j_home_pose)
        self.set_objects()
        self._robot.movej(self._robot.j_home_pose)

        # wait for manual scene setup
        while True:
            color_img, _ = self._camera.get_kinect_capture()
            color_img = cv2.rectangle(
                color_img,
                (mid_y - offset_y, mid_x - offset_x),
                (mid_y + offset_y, mid_x + offset_x),
                (0, 0, 255),
                1,
            )
            cv2.imshow("Scene Loading...", color_img)
            k = cv2.waitKey(1)

            # press space bar if done
            if k == 32:
                cv2.destroyWindow("Scene Loading...")
                break
            elif k == -1:
                continue

        # after setup is done, get state image
        curr_state = self.get_observation()

        return 0, 0, 0, curr_state

    def step(self, action):
        # execute given action
        action_pix = action[0:2]  # action pixel pose (int) : (x, y)
        action_height = action[2]  # pixel pose's height map (float-z)
        action_yaw = round(np.deg2rad(90) - action[3], 5)  # [-pi/2, pi/2]

        action_position = self.pixel_to_robot(action_pix, action_height)
        clipped_z = np.clip(
            action_position[2] - self._cam_height_diff + self._gripper.opened_length,
            self._workspace[2][0],
            self._workspace[2][1],
        )

        # move to 'ready' pose
        ready_pose = [
            action_position[0],
            action_position[1],
            0.5,
            3.14,
            0.0,
            action_yaw,
        ]
        self._robot.movel(ready_pose)

        # descend
        grasp_pose = [
            action_position[0],
            action_position[1],
            clipped_z,
            3.14,
            0.0,
            action_yaw,
        ]
        contact = self._robot.movel(grasp_pose, a=0.1, v=0.2, check_contact=True)
        self.contact_flag = contact

        # grasp
        if not contact:
            self._gripper.close()

        # ascend
        self._robot.movel(ready_pose, check_contact=True)
        # NOTE: do not remove the following line
        self._robot.movel(ready_pose, check_contact=True)
        self._robot.movel(ready_pose)

        # check if grasp succeeded
        prev_reward = 0
        if self._gripper.checkGrasp():
            prev_reward = 1

        # if succeeded, drop obejct in the box
        if prev_reward:
            self._episode_reward += 1
            self._robot.movel(self._robot.box_pose)
            self._gripper.open()

        # move robot to home pose
        self._robot.movej(self._robot.j_home_pose)
        self._gripper.open()

        # get current state image
        curr_state = self.get_observation()

        step_type = self.should_terminate_episode()

        return step_type, prev_reward, 0, curr_state

    def get_observation(self):
        color_img, depth_img = self._camera.get_kinect_capture()

        # center crop (304px=448mm)
        crop_width = crop_height = self._448mm_to_px
        h, w, c = color_img.shape
        mid_x, mid_y = w // 2, h // 2
        offset_x, offset_y = crop_width // 2, crop_height // 2

        cropped_color = color_img[
            mid_y - offset_y : mid_y + offset_y, mid_x - offset_x : mid_x + offset_x
        ]
        cropped_depth = depth_img[
            mid_y - offset_y : mid_y + offset_y, mid_x - offset_x : mid_x + offset_x
        ]
        cropped_depth = cropped_depth / 1000 - self._cam_height_diff

        # resize
        resized_color = cv2.resize(cropped_color, (224, 224))
        resized_depth = cv2.resize(cropped_depth, (224, 224))

        # reshape to match with MuJoCo
        color = rearrange(resized_color, "h w c -> 1 h w c")
        depth = rearrange(resized_depth, "h w -> 1 h w 1")

        state = OrderedDict([("bird_cam/color", color), ("bird_cam/depth", depth)])

        return state

    def should_terminate_episode(self):
        # check episode termination
        if self._episode_reward >= self._max_spawn_objects:
            return 2

        return 1

    def step_test(self):
        self.step([224, 224, 0.890, 0.0])


def load_env(task_cfg):
    if task_cfg.is_real:
        env = RealGrasping(task_cfg)
        return env
    else:
        objects = load_objects(task_cfg.object)
        task = Grasping(task_cfg, objects=objects)
        env = composer.Environment(task, random_state=np.random.RandomState(112))
        return env
