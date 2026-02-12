import cv2
import torch
from torch.utils.data import DataLoader
import numpy as np
import hydra
from omegaconf import DictConfig
from einops import rearrange
from datasets import load_dataset
from tqdm import tqdm

from env import load_env
from trainer import FCQ, DenseNetFeatures, DQNTrainer
from trainer.utils import *

# from manual_labelling import draw_grasp


@hydra.main(version_base=None, config_path="cfg", config_name="test_rm")
def view(cfg: DictConfig):
    set_seed(cfg.random_seed)

    env = load_env(cfg.env)
    features = DenseNetFeatures()
    value_model = FCQ(cfg.trainer.value_model, features).cuda()
    trainer = DQNTrainer(cfg.trainer, env=env, value_model=value_model)
    trainer.load(cfg.trainer.value_model.model_weights)

    reward_features = DenseNetFeatures()
    reward_model = FCQ(cfg.trainer.reward_model, reward_features).cuda()
    reward_state_dict = torch.load(cfg.trainer.reward_model.model_weights)
    reward_model.load_state_dict(reward_state_dict)

    _, _, _, prev_state = env.reset()
    while True:
        actions = trainer.generate(prev_state, num_samples=4)

        rewards = []
        for k, action in enumerate(actions):
            q_map = reward_model.generate(prev_state, yaw=action[3])
            reward = q_map[:, action[1], action[0]]
            rewards.append(reward.item())
        print(np.flip(np.argsort(rewards)))
        print(rewards)

        prev_state_color = prev_state["bird_cam/color"]
        prev_state_color = rearrange(prev_state_color, "1 h w c -> h w c")
        prev_state_actions = draw_grasp(prev_state_color, actions)

        cv2.namedWindow("state")
        cv2.imshow("state", prev_state_actions)
        cv2.moveWindow("state", 1050, 0)

        best_action = actions[np.argmax(rewards)]
        reward_vis = get_prediction_vis(
            reward_model.generate(prev_state), prev_state_color, best_action
        )
        cv2.imshow("rm", reward_vis)
        value_vis = get_prediction_vis(
            trainer.behavior_q_net.generate(prev_state), prev_state_color, best_action
        )
        cv2.imshow("policy", value_vis)
        cv2.waitKey(0)
        surface_plot(reward_model.generate(prev_state, best_action[3]).detach().cpu())
        surface_plot(
            trainer.behavior_q_net.generate(prev_state, best_action[3]).detach().cpu()
        )
        _, _, _, curr_state = trainer.env.step(best_action)
        prev_state = curr_state


@hydra.main(version_base=None, config_path="cfg", config_name="test_reward")
def dataset_statistics(cfg: DictConfig):
    set_seed(cfg.random_seed)

    color_dataset = load_dataset(
        "imagefolder", data_dir="dataset/train/color", split="train"
    )
    depth_dataset = load_dataset(
        "imagefolder", data_dir="dataset/train/depth", split="train"
    )

    dataset = RGBDepthDataset(color_dataset, depth_dataset, "cuda")
    loader = cycle(
        DataLoader(dataset, batch_size=None, shuffle=False, collate_fn=lambda x: x)
    )
    features = DenseNetFeatures()
    model = FCQ(cfg.trainer.reward_model, features).to("cuda")
    model.load_state_dict(torch.load(cfg.trainer.reward_model.model_weights))

    rewards = np.array([])
    for _ in tqdm(range(len(dataset))):
        model.eval()
        state, actions, _ = next(loader)
        reward_map = model.generate(state)

        for action in actions:
            index = round(action[3] / (np.pi / model.num_rotations))
            if index == 8:  # due to filp
                index = 0
            reward = reward_map[index, action[1], action[0]]
            rewards = np.append(rewards, reward)

    print(len(rewards))
    print(f"mean : {rewards.mean()}")
    print(f"std  : {rewards.std()}")

    new_rewards = (rewards - rewards.mean()) / rewards.std()
    print(f"new mean : {new_rewards.mean()}")
    print(f"new std  : {new_rewards.std()}")
    np.savetxt("rewards.csv", rewards, delimiter=",")
    np.savetxt("reg_rewards.csv", rewards, delimiter=",")


if __name__ == "__main__":
    view()
    # dataset_statistics()
