import hydra
import statistics
from omegaconf import DictConfig

from env import load_env
from trainer import FCQ, DenseNetFeatures, DQNTrainer, epi_bar, step_bar, set_seed


@hydra.main(version_base=None, config_path="cfg", config_name="test_policy")
def test(cfg: DictConfig):
    set_seed(cfg.random_seed)

    env = load_env(cfg.env)

    # interactable simulation viewer, import dm_control.viewer to use
    # viewer.launch(env)

    features = DenseNetFeatures()
    value_model = FCQ(cfg.trainer.value_model, features).cuda()

    trainer = DQNTrainer(cfg.trainer, env=env, value_model=value_model)
    trainer.load(cfg.trainer.value_model.model_weights)

    TOTAL_STEPS = 0
    TOTAL_STUCK_COUNT = 0
    TOTAL_GRASP_SUCCESS_COUNT = 0
    TOTAL_COMPLETION_COUNT = 0
    TOTAL_COLLSION_COUNT = 0
    episode_grasp_success_rates = []
    episode_collision_rates = []

    episode_tqdm = epi_bar(cfg.trainer.episode_limit)
    for TOTAL_EPISODES in episode_tqdm:
        GRASP_FAIL_COUNT = 0
        EPISODE_STEPS = 0
        EPISODE_GRASP_SUCCESS_COUNT = 0
        EPISODE_COLLISION_COUNT = 0
        _, _, _, prev_state = env.reset()

        step_tqdm = step_bar(cfg.trainer.step_limit)
        for _ in step_tqdm:
            prev_action = trainer.generate(prev_state)
            step_type, prev_reward, _, curr_state = env.step(prev_action)

            if prev_reward == 0:
                GRASP_FAIL_COUNT += 1
            else:
                GRASP_FAIL_COUNT = 0
                EPISODE_GRASP_SUCCESS_COUNT += 1

            prev_state = curr_state
            EPISODE_STEPS += 1

            if not cfg.env.is_real:
                if env.task.collision_flag:
                    EPISODE_COLLISION_COUNT += 1
            else:
                EPISODE_COLLISION_COUNT += env.contact_flag

            if GRASP_FAIL_COUNT == 10:
                TOTAL_STUCK_COUNT += 1
                break
            if step_type == 2:
                TOTAL_COMPLETION_COUNT += 1
                break

        TOTAL_STEPS += EPISODE_STEPS
        TOTAL_GRASP_SUCCESS_COUNT += EPISODE_GRASP_SUCCESS_COUNT
        TOTAL_COLLSION_COUNT += EPISODE_COLLISION_COUNT
        episode_grasp_success_rates.append(
            EPISODE_GRASP_SUCCESS_COUNT / EPISODE_STEPS if EPISODE_STEPS else 0.0
        )
        episode_collision_rates.append(
            EPISODE_COLLISION_COUNT / EPISODE_STEPS if EPISODE_STEPS else 0.0
        )

        completion_rate = TOTAL_COMPLETION_COUNT / (TOTAL_EPISODES + 1)
        grasp_success_rate = (
            TOTAL_GRASP_SUCCESS_COUNT / TOTAL_STEPS if TOTAL_STEPS else 0.0
        )
        stuck_rate = TOTAL_STUCK_COUNT / (TOTAL_EPISODES + 1)
        collsion_rate = TOTAL_COLLSION_COUNT / TOTAL_STEPS if TOTAL_STEPS else 0.0
        grasp_success_rate_std = statistics.pstdev(episode_grasp_success_rates)
        collsion_rate_std = statistics.pstdev(episode_collision_rates)

        pre = f"\n=============== Episode : {TOTAL_EPISODES+1} ===============\n"
        m_ga = f'{"Grasp Attempts":30} : {TOTAL_STEPS:10}\n'
        m_gs = f'{"Grasp Success":30} : {TOTAL_GRASP_SUCCESS_COUNT:10}\n'
        m_cr = f'{"Completion Rate":30} : {completion_rate:10.2%}\n'
        m_s = f'{"Stuck Rate":30} : {stuck_rate:10.2%}\n'
        m_sr = f'{"Grasp Success Rate":30} : {grasp_success_rate:10.2%} {grasp_success_rate_std:10.2%}\n'
        m_c = f'{"Collision Rate":30} : {collsion_rate:10.2%} {collsion_rate_std:10.2%}\n'

        episode_result = pre + m_ga + m_gs + m_cr + m_s + m_sr + m_c
        episode_tqdm.write(episode_result)


if __name__ == "__main__":
    test()
