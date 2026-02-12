import copy

import torch
from torch import nn
from torch.autograd import Variable
from torch.utils.tensorboard import SummaryWriter
from torchrl.data import ListStorage, PrioritizedReplayBuffer
import numpy as np
from einops import rearrange

from trainer.utils import *
from dm_control.rl.control import PhysicsError


class DQNTrainer(nn.Module):
    def __init__(
        self,
        cfg,
        env,
        value_model,  # q-net
        reward_model=None,
    ):
        super().__init__()

        # initialize
        self.env = env
        self.behavior_q_net = value_model
        self.target_q_net = copy.deepcopy(value_model)
        self.reward_model = reward_model
        self._reward_type = cfg.reward_type

        self.total_steps = 0
        self._episode_limit = cfg.episode_limit
        self._step_limit = cfg.step_limit

        self.loss_fn = torch.nn.SmoothL1Loss(reduction="none").cuda()
        self.optimizer = torch.optim.Adam(
            value_model.parameters(), lr=cfg.learning_rate
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer=self.optimizer, T_0=cfg.scheduler.T_0, T_mult=cfg.scheduler.T_mult
        )

        # logger
        if cfg.logger.enabled:
            self.logger = SummaryWriter(cfg.value_model.tb_path)

        # parameters
        self.buffer_cfg = cfg.buffer
        self._e_max = cfg.epsilon_max
        self._e_min = cfg.epsilon_min
        self._gamma = cfg.gamma
        self._start_learning_at = cfg.start_learning_at
        self._update_target_every = cfg.update_target_every
        self._save_model_every = cfg.save_model_every

        self._padding = int(self.behavior_q_net.padding_width / 2)

        # flags
        self._use_decaying_epsilon = cfg.use_decaying_epsilon
        self._use_lr_scheduler = cfg.use_lr_scheduler

        # RLHF
        if reward_model is not None:
            self._normalize_reward = cfg.reward.normalize_reward
            self._add_original_reward = cfg.reward.add_original_reward
            self._reward_mean = cfg.reward.mean
            self._reward_std = cfg.reward.std

    def save(self, filename):
        self.behavior_q_net.save(filename)

    def load(self, filepath):
        if filepath == None:
            return
        state_dict = torch.load(filepath)
        self.behavior_q_net.load_state_dict(state_dict)
        self.target_q_net.load_state_dict(state_dict)

    @property
    def device(self):
        return self.device

    @property
    def _epsilon(self):
        if self._use_decaying_epsilon:
            # 0.9998 -> switch at 8046th step
            return max(self._e_max * np.power(0.9998, self.total_steps), self._e_min)
        else:
            return self._e_min

    @torch.no_grad()
    def generate(
        self,
        state,
        greedy=False,
        num_samples=None,
    ):
        self.behavior_q_net.eval()

        # if just greedy
        if np.random.random() > self._epsilon:
            greedy = True

        # if not sampling
        sampling = True
        if num_samples == None:
            sampling = False
            num_samples = 2
        else:
            greedy = False

        # get depth image for z value
        for _, val in state.items():
            if val.shape[3] == 1:
                depth_image = rearrange(val, "1 h w 1 -> h w")

        # make Q map and sort
        q_map = self.behavior_q_net.generate(state)
        sorted_indices = np.argsort(q_map.flatten())

        # check n * 500 samples from the top
        actions = []
        for index in reversed(sorted_indices[-num_samples * 1000 :]):
            # get raw action (rot, pix_y, pix_x)
            rot_index, pix_y, pix_x = list(np.unravel_index(index, q_map.shape))

            # check proximity with other action candidates
            qualified = True
            for other in actions:
                if (
                    (abs(other[0] - pix_x) <= 20)
                    and (abs(other[1] - pix_y) <= 20)
                    and (other[3] == rot_index)
                ):
                    qualified = False
                    break

            if not qualified:
                continue

            z_value = depth_image[pix_y, pix_x]
            action = [pix_x, pix_y, z_value, rot_index]
            actions.append(action)

            if greedy or (len(actions) == num_samples):
                break

        # rotation index -> rad
        for action in actions:
            rot_deg = action[3] * (180.0 / self.behavior_q_net.num_rotations)
            rot_rad = round(np.deg2rad(rot_deg), 5)
            action[3] = rot_rad

        # if greedy, only 1 in list, else >=1
        if not sampling:
            return actions[-1]

        # if sample is not enough, raise Exception
        if len(actions) != num_samples:
            raise Exception(
                f"Not enough samples. Required: {num_samples}, Got: {len(actions)}"
            )

        return actions

    def learn(
        self,
        replay_buffer,
    ):
        self.behavior_q_net.train()

        sample_batch, info = replay_buffer.sample(return_info=True)

        # use weight if replay buffer
        if len(replay_buffer) == 1:
            weight = [1]
        else:
            # NOTE: torchrl PER implementation doesn't have normalization term
            weight = info["_weight"] / max(info["_weight"])

        batch_loss = 0
        value_mean = 0
        for i, transition in enumerate(sample_batch):
            if transition.changed:
                target_q = transition.r_tm1
                # Compute target Q if gamma is not 0
                if self._gamma != 0:
                    q_t_map = self.target_q_net.generate(transition.s_t)
                    greedy_q_t = np.max(q_t_map)
                    target_q += self._gamma * greedy_q_t
            else:
                target_q = 0.0
            target_q = torch.tensor([target_q]).float().cuda()

            behavior_q_map = self.behavior_q_net(
                transition.s_tm1, yaw=transition.a_tm1[3]
            )

            behavior_q = torch.index_select(
                behavior_q_map, 1, torch.tensor(transition.a_tm1[1]).cuda()
            )
            behavior_q = torch.index_select(
                behavior_q, 2, torch.tensor(transition.a_tm1[0]).cuda()
            )
            behavior_q = rearrange(behavior_q, "1 1 x -> x")

            loss = self.loss_fn(behavior_q, target_q) * Variable(
                torch.tensor(weight[i]).float().cuda(), requires_grad=False
            )

            # gradient acculmulation
            loss = loss / len(sample_batch)
            loss.backward()
            batch_loss += loss.item()
            value_mean += behavior_q_map.mean() / len(sample_batch)

            # update priority
            td_error = target_q - behavior_q
            replay_buffer.update_priority(info["index"][i], abs(td_error))

        # backprop and update
        self.optimizer.step()
        if self._use_lr_scheduler:
            self.scheduler.step()
        self.optimizer.zero_grad()

        self.logger.add_scalar("loss/td", batch_loss, self.total_steps)
        self.logger.add_scalar("value", value_mean, self.total_steps)

    def get_final_reward(
        self, prev_state, prev_action, prev_reward, change_detected, collided
    ):
        if self._reward_type == "binary":
            pass
        elif self._reward_type == "rm_only":
            reward_map = self.reward_model.generate(prev_state, prev_action[3])
            reward_model_reward = reward_map[:, prev_action[1], prev_action[0]]
            reward_model_reward = reward_model_reward.item()
            return reward_model_reward
        elif self._reward_type == "wsr":
            reward_map = self.reward_model.generate(prev_state, prev_action[3])
            reward_model_reward = reward_map[:, prev_action[1], prev_action[0]]
            reward_model_reward = reward_model_reward.item()
            return prev_reward * reward_model_reward
        elif self._reward_type == "push":
            # grasp failed but pushed
            if prev_reward == 0 and change_detected:
                return 0.5
        elif self._reward_type == "distance":
            return 1 - np.tanh(self.env.task.gripper_com_dist)
        elif self._reward_type == "collision":
            if prev_reward == 0 and collided:
                return -5
        else:
            raise Exception("undefined reward type")

        return prev_reward

    def train(self):
        # for offline learning
        replay_buffer = PrioritizedReplayBuffer(
            alpha=self.buffer_cfg.alpha,
            beta=self.buffer_cfg.beta,
            storage=ListStorage(self.buffer_cfg.capacity),
            batch_size=self.buffer_cfg.batch_size,
            collate_fn=lambda x: x,
        )

        episode_tqdm = epi_bar(self._episode_limit)
        for episode in episode_tqdm:
            try:
                _, _, _, prev_state = self.env.reset()
                episode_grasp_success = 0
                episode_steps = 0

                step_tqdm = step_bar(self._step_limit)
                for step in step_tqdm:
                    self.total_steps += 1
                    replay_buffer._sampler._beta = 1 - self._epsilon

                    prev_action = self.generate(prev_state)
                    step_type, prev_reward, _, curr_state = self.env.step(prev_action)

                    change_detected = state_changed(prev_state, curr_state)
                    collided = self.env.task.collision_flag

                    final_reward = self.get_final_reward(
                        prev_state, prev_action, prev_reward, change_detected, collided
                    )

                    episode_grasp_success += prev_reward
                    self.logger.add_scalar("reward", final_reward, self.total_steps)

                    # Append transition to buffers
                    transition = Memory(
                        prev_state,
                        prev_action,
                        final_reward,
                        curr_state,
                        change_detected,
                    )
                    replay_buffer.add(transition)

                    if self.total_steps >= self._start_learning_at:
                        self.learn(replay_buffer)

                    if self.total_steps % self._update_target_every == 0:
                        self.target_q_net.load_state_dict(
                            self.behavior_q_net.state_dict()
                        )

                    if self.total_steps % self._save_model_every == 0:
                        self.save(f"{self.total_steps}.pth")

                    prev_state = curr_state
                    episode_steps += 1

                    if step_type == 2:
                        break

                self.logger.add_scalar(
                    "grasp success rate",
                    episode_grasp_success / episode_steps,
                    self.total_steps,
                )
                self.logger.add_scalar(
                    "clear rate",
                    episode_grasp_success / self.env.task._max_spawn_object,
                    self.total_steps,
                )
                msg = log_episode(
                    episode, self.total_steps, step, episode_grasp_success
                )
                episode_tqdm.write(msg)

            except PhysicsError:
                # if physics error (such as BADQACC) occurs, reset episode
                continue
