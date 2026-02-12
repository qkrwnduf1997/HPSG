import copy

import torch
from torch import nn
from torch.autograd import Variable
from torchrl.data import ListStorage, PrioritizedReplayBuffer
import numpy as np
from einops import rearrange

from trainer import DQNTrainer
from trainer.utils import *
from dm_control.rl.control import PhysicsError


class RLHFTrainer(DQNTrainer):
    def __init__(
        self,
        cfg,
        env,
        value_model,  # q-net
        reward_model,
    ):
        super().__init__(cfg, env, value_model)

        self.ori_q_net = copy.deepcopy(value_model)
        self.reward_model = reward_model
        self.kl_loss = nn.KLDivLoss(reduction="batchmean").cuda()

        self._beta = cfg.beta

    def learn(
        self,
        replay_buffer,
    ):
        self.behavior_q_net.train()

        sample_batch, info = replay_buffer.sample(return_info=True)

        if len(replay_buffer) == 1:
            weight = [1]
        else:
            weight = info["_weight"] / max(info["_weight"])

        batch_total_loss, batch_td_loss, batch_kldiv_loss, batch_value = 0, 0, 0, 0
        for i, transition in enumerate(sample_batch):
            # get target Q
            target_q = transition.r_tm1
            if self._gamma != 0:
                q_t_map = self.target_q_net.generate(transition.s_t)
                greedy_q_t = np.max(q_t_map)
                target_q += self._gamma * greedy_q_t

            target_q = torch.tensor([target_q]).float().cuda()

            # get behavior Q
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

            # td loss
            td_loss = self.loss_fn(behavior_q, target_q) * Variable(
                torch.tensor(weight[i]).float().cuda(), requires_grad=False
            )

            # KLDivloss
            original_q_map = self.ori_q_net.generate(
                transition.s_tm1, yaw=transition.a_tm1[3]
            )
            behavior_q_dist = torch.nn.functional.log_softmax(
                behavior_q_map.flatten(), dim=0
            )
            original_q_dist = torch.nn.functional.softmax(
                original_q_map.flatten(), dim=0
            )
            kldiv_loss = self._beta * self.kl_loss(behavior_q_dist, original_q_dist)

            # gradient acculmulation
            total_loss = (td_loss + kldiv_loss) / len(sample_batch)
            total_loss.backward()

            # update priority
            td_error = target_q - behavior_q
            replay_buffer.update_priority(info["index"][i], abs(td_error))

            # for logging
            batch_td_loss += td_loss.item() / len(sample_batch)
            batch_kldiv_loss += kldiv_loss.item() / len(sample_batch)
            batch_total_loss += total_loss.item()
            batch_value += behavior_q.item() / len(sample_batch)

        # backprop and update
        self.optimizer.step()
        if self._use_lr_scheduler:
            self.scheduler.step()
        self.optimizer.zero_grad()

        self.logger.add_scalar("loss/td", batch_td_loss, self.total_steps)
        self.logger.add_scalar("loss/kldiv", batch_kldiv_loss, self.total_steps)
        self.logger.add_scalar("loss/total", batch_total_loss, self.total_steps)
        self.logger.add_scalar("value", batch_value, self.total_steps)

    def train(self):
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
                continue
