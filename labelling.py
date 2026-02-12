import os

import cv2
import hydra
import pandas as pd
from einops import rearrange

from env import load_env
from trainer import FCQ, DenseNetFeatures, DQNTrainer
from trainer.utils import *

rank = []
SKIP_FLAG = False
TERMINATE_FLAG = False
NUM_SAMPLES = 4


class DataWriter:
    def __init__(self, cfg):
        self._num_samples = cfg.num_samples

        base_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "dataset"  # , cfg.split
        )
        self.color_dir = os.path.join(base_dir, "color", cfg.split)
        self.depth_dir = os.path.join(base_dir, "depth", cfg.split)
        if not os.path.exists(self.color_dir):
            os.makedirs(self.color_dir)
        if not os.path.exists(self.depth_dir):
            os.makedirs(self.depth_dir)

        self.color_metadata_dir = os.path.join(self.color_dir, "metadata.csv")
        self.depth_metadata_dir = os.path.join(self.depth_dir, "metadata.csv")
        self.columns = ["file_name", "action", "label"]

        if os.path.isfile(self.color_metadata_dir):
            self.color_df = pd.read_csv(self.color_metadata_dir)
        else:
            self.color_df = pd.DataFrame(columns=self.columns)
        if os.path.isfile(self.depth_metadata_dir):
            self.depth_df = pd.read_csv(self.depth_metadata_dir)
        else:
            self.depth_df = pd.DataFrame(columns=self.columns)
        if self.color_df.shape != self.depth_df.shape:
            raise Exception("Color and Depth metadata shape doesn't match")

    def write(self, state, action, label):
        if len(label) != self._num_samples:
            raise ValueError(
                f"length of label doesn't match number of samples. Need {self._num_samples} but got {len(label)}"
            )

        # write metadata to df
        filename = str(self.color_df.shape[0]) + ".png"
        new_data = [[filename, str(action), str(label)]]
        new_df = pd.DataFrame(new_data, columns=self.columns)

        self.color_df = pd.concat([self.color_df, new_df])
        self.depth_df = pd.concat([self.depth_df, new_df])

        # save image
        for _, val in state.items():
            if val.shape[3] == 1:
                depth_image = rearrange(val, "1 h w 1 -> h w")
            elif val.shape[3] == 3:
                color_image = rearrange(val, "1 h w c -> h w c")
            else:
                raise Exception("Corrupted State")

        cv2.imwrite(os.path.join(self.color_dir, filename), color_image)
        cv2.imwrite(os.path.join(self.depth_dir, filename), 255 * depth_image)
        self.color_df.to_csv(self.color_metadata_dir, sep=",", index=False)
        self.depth_df.to_csv(self.depth_metadata_dir, sep=",", index=False)

        return self.color_df.shape[0]

    def merge(self):
        """merge two datasets"""
        pass


current_state_window_pose = [1050, 0]
next_state_window_pose = [[2000, 0], [1850, 350], [2000, 700], [2150, 350]]


@hydra.main(version_base=None, config_path="cfg", config_name="labelling")
def generate_data(cfg):
    def mouse_callback(event, x, y, flags, param):
        global rank, SKIP_FLAG, TERMINATE_FLAG

        if event == cv2.EVENT_LBUTTONDOWN:
            rank.append(param)
            cv2.moveWindow(str(param), 0, 0)
        if event == cv2.EVENT_MBUTTONDOWN:
            SKIP_FLAG = True

    global rank, SKIP_FLAG, TERMINATE_FLAG

    set_seed(cfg.random_seed)

    env = load_env(cfg.env)

    features = DenseNetFeatures()
    value_model = FCQ(cfg.trainer.value_model, features).cuda()
    trainer = DQNTrainer(cfg.trainer, env=env, value_model=value_model)
    trainer.load(cfg.trainer.value_model.model_weights)

    datawriter = DataWriter(cfg.datawriter)

    episode_tqdm = epi_bar(cfg.trainer.episode_limit)
    for _ in episode_tqdm:
        GRASP_FAIL_COUNT = 0
        _, _, _, prev_state = env.reset()

        step_tqdm = step_bar(cfg.trainer.step_limit)
        for j in step_tqdm:
            try:
                actions = trainer.generate(prev_state, num_samples=NUM_SAMPLES)
            except Exception as e:
                step_tqdm.write(msg)
                continue

            prev_state_color = prev_state["bird_cam/color"]
            prev_state_color = rearrange(prev_state_color, "1 h w c -> h w c")
            prev_state_actions = draw_grasp(prev_state_color, actions)

            cv2.namedWindow("state")
            cv2.imshow("state", prev_state_actions)
            cv2.moveWindow("state", 1050, 0)

            ### make snapshot of prev state - object qpos, qvel
            snapshot = trainer.env.task.make_snapshot(trainer.env.physics)

            # hold reward to avoid triggering termination flag in env
            trainer.env.task._episode_reward -= 1
            for k in range(NUM_SAMPLES):
                ### load snapshot of prev state
                trainer.env.task.load_snapshot(snapshot, trainer.env.physics)
                ### step
                _, reward, _, curr_state = trainer.env.step(actions[k])
                # undo reward
                if reward:
                    trainer.env.task._episode_reward -= 1
                curr_state_color = curr_state["bird_cam/color"]
                curr_state_color = rearrange(curr_state_color, "1 h w c -> h w c")

                cv2.namedWindow(str(k), cv2.WINDOW_AUTOSIZE)
                cv2.setMouseCallback(str(k), mouse_callback, k)
                cv2.moveWindow(
                    str(k), next_state_window_pose[k][0], next_state_window_pose[k][1]
                )
                x = cv2.cvtColor(curr_state_color.copy(), cv2.COLOR_BGR2RGB)
                cv2.imshow(str(k), x)

            # restore episode reward
            trainer.env.task._episode_reward += 1

            done = False
            while not done:
                key = cv2.waitKey(0)
                if key == ord("t"):  # terminate episode = t
                    TERMINATE_FLAG = True
                    break
                elif key == 32:  # skip = space
                    SKIP_FLAG = True
                    break
                elif key == 8:  # erase or empty = backspace
                    for k in range(NUM_SAMPLES):
                        cv2.moveWindow(
                            str(k),
                            next_state_window_pose[k][0],
                            next_state_window_pose[k][1],
                        )
                    rank = []
                elif key == 13:  # done = enter
                    if len(rank) == NUM_SAMPLES:
                        done = True
                        if len(set(rank)) != NUM_SAMPLES:
                            msg = f"rank has duplicate element. got {rank}"
                            step_tqdm.write(msg)
                            done = False
                    else:
                        msg = f"length of label doesn't match number of samples.\
                            Need {NUM_SAMPLES} but got {len(rank)}"
                        step_tqdm.write(msg)
                elif key == 48:  # action 0 = 0
                    rank.append(0)
                    cv2.moveWindow(str(0), 0, 0)
                elif key == 49:  # action 1 = 1
                    rank.append(1)
                    cv2.moveWindow(str(1), 0, 0)
                elif key == 50:  # action 2 = 2
                    rank.append(2)
                    cv2.moveWindow(str(2), 0, 0)
                elif key == 51:  # action 3 = 3
                    rank.append(3)
                    cv2.moveWindow(str(3), 0, 0)
                elif key == 82:  # 0 = up
                    trainer.env.task._episode_reward -= 1
                    trainer.env.task.load_snapshot(snapshot, trainer.env.physics)
                    _, reward, _, curr_state = trainer.env.step(actions[0])
                    if reward:
                        trainer.env.task._episode_reward -= 1
                    trainer.env.task._episode_reward += 1
                elif key == 81:  # 1 = left
                    trainer.env.task._episode_reward -= 1
                    trainer.env.task.load_snapshot(snapshot, trainer.env.physics)
                    _, reward, _, curr_state = trainer.env.step(actions[1])
                    if reward:
                        trainer.env.task._episode_reward -= 1
                    trainer.env.task._episode_reward += 1
                elif key == 84:  # 2 = down
                    trainer.env.task._episode_reward -= 1
                    trainer.env.task.load_snapshot(snapshot, trainer.env.physics)
                    _, reward, _, curr_state = trainer.env.step(actions[2])
                    if reward:
                        trainer.env.task._episode_reward -= 1
                    trainer.env.task._episode_reward += 1
                elif key == 83:  # 3 = right
                    trainer.env.task._episode_reward -= 1
                    trainer.env.task.load_snapshot(snapshot, trainer.env.physics)
                    _, reward, _, curr_state = trainer.env.step(actions[3])
                    if reward:
                        trainer.env.task._episode_reward -= 1
                    trainer.env.task._episode_reward += 1

            for k in range(NUM_SAMPLES):
                cv2.destroyWindow(str(k))

            # terminate episode if 't'
            if not SKIP_FLAG and TERMINATE_FLAG:
                msg = f"Terminate current episode"
                step_tqdm.write(msg)
                rank = []
                SKIP_FLAG = False
                TERMINATE_FLAG = False
                break

            if not SKIP_FLAG:
                try:
                    num = datawriter.write(prev_state, actions, rank)
                    msg = f"Successfuly saved data {num}. rank : {rank}"
                except ValueError as e:
                    msg = "{} at step {}: {}".format(type(e).__name__, j, e)
                selected_action = actions[rank[0]]
            else:
                msg = f"Skipping this step"
                selected_action = actions[0]
            step_tqdm.write(msg)

            # proceed with selected(best) action
            trainer.env.task.load_snapshot(snapshot, trainer.env.physics)
            step_type, prev_reward, _, curr_state = trainer.env.step(selected_action)
            if prev_reward == 0:
                GRASP_FAIL_COUNT += 1
            else:
                GRASP_FAIL_COUNT = 0

            prev_state = curr_state
            rank = []
            SKIP_FLAG = False

            # termination condition check
            if GRASP_FAIL_COUNT >= 5 or step_type == 2:
                break

        step_tqdm.close()


if __name__ == "__main__":
    generate_data()
