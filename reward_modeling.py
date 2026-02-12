import hydra
from omegaconf import DictConfig

import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from einops import rearrange
from accelerate import Accelerator
from datasets import load_dataset
from tqdm import tqdm

from trainer import DenseNetFeatures, FCQ, RGBDepthDataset, cycle, set_seed


@hydra.main(version_base=None, config_path="cfg", config_name="reward_modeling")
def train(cfg: DictConfig):
    set_seed(cfg.random_seed)

    accelerator = Accelerator()
    device = accelerator.device

    color_dataset = load_dataset(
        "imagefolder", data_dir=cfg.trainer.data_dir + "color", split="train"
    )
    depth_dataset = load_dataset(
        "imagefolder", data_dir=cfg.trainer.data_dir + "depth", split="train"
    )

    if cfg.trainer.dataset_size is not None:
        color_dataset = color_dataset.select(range(cfg.trainer.dataset_size))
        depth_dataset = depth_dataset.select(range(cfg.trainer.dataset_size))

    splitted_color = color_dataset.train_test_split(
        test_size=0.1, shuffle=True, seed=cfg.random_seed
    )
    splitted_depth = depth_dataset.train_test_split(
        test_size=0.1, shuffle=True, seed=cfg.random_seed
    )

    train_dataset = RGBDepthDataset(
        splitted_color["train"], splitted_depth["train"], device
    )
    val_dataset = RGBDepthDataset(
        splitted_color["test"], splitted_depth["test"], device
    )

    train_loader = cycle(
        DataLoader(
            train_dataset,
            batch_size=None,
            shuffle=True,
            collate_fn=lambda x: x,
        )
    )
    val_loader = cycle(
        DataLoader(
            val_dataset,
            batch_size=None,
            shuffle=True,
            collate_fn=lambda x: x,
        )
    )

    features = DenseNetFeatures()
    model = FCQ(cfg.trainer.reward_model, features).to(device)
    model.load_state_dict(torch.load(cfg.trainer.reward_model.model_weights))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.trainer.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer=optimizer,
        T_0=cfg.trainer.scheduler.t_0,
        T_mult=cfg.trainer.scheduler.t_mult,
    )

    model, optim, scheduler, train_loader, val_loader = accelerator.prepare(
        model, optimizer, scheduler, train_loader, val_loader
    )
    loss_fn = nn.LogSigmoid().cuda()
    logger = SummaryWriter(cfg.trainer.reward_model.tb_path)

    for batch in tqdm(range(cfg.trainer.batches)):
        model.train()
        batch_loss = 0
        for _ in range(cfg.trainer.accumulate_every):
            state, actions, labels = next(train_loader)
            # (0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)
            # target is 0 if left is larger, 1 otherwise
            sample_loss = 0
            for i, left_action in enumerate(actions):
                for j, right_action in enumerate(actions[i + 1 :], start=i + 1):
                    left_reward_map = model(state, yaw=left_action[3])
                    left_reward = torch.index_select(
                        left_reward_map,
                        1,
                        torch.tensor(left_action[1]).cuda(),
                    )
                    left_reward = torch.index_select(
                        left_reward,
                        2,
                        torch.tensor(left_action[0]).cuda(),
                    )
                    left_reward = rearrange(left_reward, "1 1 x -> 1 x")

                    right_reward_map = model(state, yaw=right_action[3])
                    right_reward = torch.index_select(
                        right_reward_map,
                        1,
                        torch.tensor(right_action[1]).cuda(),
                    )
                    right_reward = torch.index_select(
                        right_reward,
                        2,
                        torch.tensor(right_action[0]).cuda(),
                    )
                    right_reward = rearrange(right_reward, "1 1 x -> 1 x")

                    if labels.index(i) < labels.index(j):
                        diff = left_reward - right_reward
                    elif labels.index(i) > labels.index(j):
                        diff = right_reward - left_reward
                    else:
                        raise Exception("Equal rank is not allowed")
                    loss = -loss_fn(diff) / 6
                    loss = loss / cfg.trainer.accumulate_every
                    accelerator.backward(loss)
                    sample_loss += loss.item()
            batch_loss += sample_loss
        logger.add_scalar(
            "train loss/iteration", batch_loss, batch * cfg.trainer.accumulate_every
        )
        if (batch * cfg.trainer.accumulate_every) % int(
            cfg.trainer.dataset_size * 0.9
        ) == 0:
            logger.add_scalar(
                "train loss/epoch",
                batch_loss,
                (batch * cfg.trainer.accumulate_every)
                // int(cfg.trainer.dataset_size * 0.9),
            )

        optim.step()
        scheduler.step()
        optim.zero_grad()

        if batch % cfg.trainer.save_every == 0:
            model.save(f"{batch * cfg.trainer.accumulate_every}.pth")

        if batch >= 100 and batch % cfg.trainer.validate_every == 0:
            model.eval()
            with torch.no_grad():
                batch_loss = 0
                for _ in range(len(val_dataset)):
                    state, actions, labels = next(val_loader)
                    sample_loss = 0
                    for i, left_action in enumerate(actions):
                        for j, right_action in enumerate(actions[i + 1 :], start=i + 1):
                            left_reward_map = model.generate(state, yaw=left_action[3])
                            left_reward = left_reward_map[0][left_action[1]][
                                left_action[0]
                            ]
                            right_reward_map = model.generate(
                                state, yaw=right_action[3]
                            )
                            right_reward = right_reward_map[0][right_action[1]][
                                right_action[0]
                            ]

                            if labels.index(i) < labels.index(j):
                                diff = left_reward - right_reward
                            elif labels.index(i) > labels.index(j):
                                diff = right_reward - left_reward
                            else:
                                raise Exception("Equal rank is not allowed")
                            loss = -loss_fn(diff) / 6
                            loss = loss / len(val_dataset)
                            sample_loss += loss.item()
                    batch_loss += sample_loss
                logger.add_scalar(
                    "val loss/iteration",
                    batch_loss,
                    batch * cfg.trainer.accumulate_every,
                )


if __name__ == "__main__":
    train()
