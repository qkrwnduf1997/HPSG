# Learning to Grasp by Integrating Human Preferences and Success Feedback

Official implementation of **HPSG (Human Preference and Success-based Grasping)**, a deep reinforcement learning framework for **end-to-end 4-DoF robotic grasping from RGB-D observations**.

<br>

### Motivation

Preference-based reward models can capture nuanced human grasping criteria, but high preference scores do not necessarily imply successful execution. HPSG addresses this gap by integrating **human preferences** with **binary success feedback** through **Weighted Success Reward (WSR)**, enhancing grasp **reliability** by aligning subjective preferences with objective grasp outcomes.

### Method at a Glance

- **Pre-training**: learn a primitive grasping policy with a binary success reward.
- **Reward modeling**: train a preference-based reward model from human-ranked grasp candidates.
- **Fine-tuning**: refine the policy with **WSR**, defined as the product of the reward model output and the binary success reward.

### Repository Contents

- Training scripts for each stage: `pretraining.py`, `reward_modeling.py`, `finetuning.py`
- Experiment presets and reproducible configs via **Hydra** (`cfg/`, `+exp=...`)
- Evaluation script: `test_policy.py`

### Paper

- Title: **Learning to Grasp by Integrating Human Preferences and Success Feedback**
- If you use this code, please cite the paper in the citation section below.

<br>

## Environment Configuration

### Tested System

- **OS**: Ubuntu 20.04.6 LTS
- **Python**: 3.9.17
- **GPU**: NVIDIA GeForce RTX 3090 (CUDA 12.2)
- **CPU**: Intel® Xeon® Silver 4210R

### Required Packages

```
accelerate==0.21.0 datasets==2.14.3 dm_control==1.0.14 einops==0.8.1 env==0.1.0 hydra-core==1.3.2 matplotlib==3.7.2
numpy==1.25.0 omegaconf==2.3.0 opencv_python==4.8.0.74 pandas==2.0.3 pykinect_azure==0.0.3 pyserial==3.5 scipy==1.15.2
torch==2.1.1 torchrl==0.2.1 torchvision==0.13.0 tqdm==4.65.0
```

<br>

## Training Instructions

### 1. Pre-training

```bash
python pretraining.py
```

### 2. Reward model training

```bash
python reward_modeling.py
```

### 3. Fine-tuning

```bash
python finetuning.py
```

### 4. Domain Adaptation

Use experiment presets to load a predefined experiment

```bash
# Example: adapting to domain 1
python finetuning.py +exp=da/d1
```

### + Customizing Parameters

You can modify parameters through Hydra CLI overrides:

```bash
# ex) change starting exploration rate to 0.9 in pre-training stage
python pretraining.py trainer.epsilon_max=0.9

# ex) turn off rendering screen
python pretraining.py env.render_mode=off
```

for more available options, please check `cfg` folder

<br>

## Testing policies

```bash
python test_policy.py
```

You can change domains by loading predefined experiments

```bash
python test_policy.py +exp=test/d3
```

Also, you can test your own policy by overriding `model_weights`

```bash
python test_policy.py +exp=test/d3 trainer.value_model.model_weights=weights/da_3.pth
```

<br>

### License

This repository is released under the MIT License (see [LICENSE](LICENSE)).  
Note that datasets, assets (e.g., 3D models, textures, media), and any third-party materials are **not** covered by this license and are subject to their respective licenses and usage terms.

### Citation

If you use this work in your research, please cite our paper.
The BibTeX entry will be provided here upon publication.
