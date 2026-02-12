import hydra
from omegaconf import DictConfig

from env import load_env
from trainer import FCQ, DenseNetFeatures, DQNTrainer, set_seed


@hydra.main(version_base=None, config_path="cfg", config_name="pretraining")
def train(cfg: DictConfig):
    set_seed(cfg.random_seed)

    env = load_env(cfg.env)

    features = DenseNetFeatures()
    value_model = FCQ(cfg.trainer.value_model, features).cuda()

    trainer = DQNTrainer(cfg.trainer, env=env, value_model=value_model)
    trainer.load(cfg.trainer.value_model.model_weights)
    trainer.train()


if __name__ == "__main__":
    train()
