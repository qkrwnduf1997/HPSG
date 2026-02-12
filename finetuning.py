import hydra
from omegaconf import DictConfig
import torch

from env import load_env
from trainer import FCQ, DenseNetFeatures, RLHFTrainer, set_seed


@hydra.main(version_base=None, config_path="cfg", config_name="finetuning")
def train(cfg: DictConfig):
    set_seed(cfg.random_seed)

    env = load_env(cfg.env)

    value_features = DenseNetFeatures()
    value_model = FCQ(cfg.trainer.value_model, value_features).cuda()

    reward_features = DenseNetFeatures()
    reward_model = FCQ(cfg.trainer.reward_model, reward_features).cuda()
    reward_state_dict = torch.load(cfg.trainer.reward_model.model_weights)
    reward_model.load_state_dict(reward_state_dict)

    trainer = RLHFTrainer(
        cfg.trainer, env=env, value_model=value_model, reward_model=reward_model
    )
    trainer.load(cfg.trainer.value_model.model_weights)
    trainer.train()


if __name__ == "__main__":
    train()
