# Learning Agile Striker Skills for Humanoid Soccer Robots from Noisy Sensory Input

Official code release for the ICRA 2026 paper *Learning Agile Striker Skills for Humanoid Soccer Robots from Noisy Sensory Input*.

- **Project page:** https://humanoidsoccer.github.io

This repository implements the four-stage teacher–student training pipeline described in the paper:

1. **Long-distance ball chasing** — privileged teacher learns a robust walking gait that approaches the ball.
2. **Directional kicking** — privileged teacher fine-tunes to maximize ball velocity toward the goal.
3. **Teacher policy distillation** — DAgger distillation into a student that operates on noisy, delayed, and occluded ball/goal observations.
4. **Student adaptation and refinement** — online constrained RL (N-P3O) adapts the student to partially observed states and smooths the kicking motion via heterogeneous credit assignment.

The codebase is built on top of [Booster Gym](https://github.com/BoosterRobotics/booster_gym).

## Installation

1. Create a Python 3.8 environment:

    ```sh
    conda create --name humanoid-soccer python=3.8
    conda activate humanoid-soccer
    ```

2. Install PyTorch with CUDA support:

    ```sh
    conda install numpy=1.21.6 pytorch=2.0 pytorch-cuda=11.8 -c pytorch -c nvidia
    ```

3. Install Isaac Gym. Download it from [NVIDIA's website](https://developer.nvidia.com/isaac-gym/download), then:

    ```sh
    tar -xzvf IsaacGym_Preview_4_Package.tar.gz
    cd isaacgym/python
    pip install -e .
    ```

    Ensure `libpython3.8` is on `LD_LIBRARY_PATH` (otherwise Isaac Gym fails to load):

    ```sh
    cd $CONDA_PREFIX
    mkdir -p ./etc/conda/activate.d
    cat >> ./etc/conda/activate.d/env_vars.sh <<'EOF'
    export OLD_LD_LIBRARY_PATH=${LD_LIBRARY_PATH}
    export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$CONDA_PREFIX/lib
    EOF
    mkdir -p ./etc/conda/deactivate.d
    cat >> ./etc/conda/deactivate.d/env_vars.sh <<'EOF'
    export LD_LIBRARY_PATH=${OLD_LD_LIBRARY_PATH}
    unset OLD_LD_LIBRARY_PATH
    EOF
    ```

4. Install Python dependencies:

    ```sh
    pip install -r requirements.txt
    ```

## Repository Layout

```
configs/        training configs (YAML)
  kick/           four-stage striker pipeline
  walk/           baseline whole-body / lower-body walking
envs/           Isaac Gym task environments
model/          teacher / student / odometry networks
runner/         PPO, DAgger, N-P3O, Odom, Player
resources/T1/   Booster T1 URDF and meshes
utils/          buffers, logging, helpers
run.py          single entry point (pass --alg and --config)
```

## Training Pipeline

All commands below write checkpoints and logs to `logs/<date-time>/`.

### Stage 1 — Long-distance ball chasing (teacher)

```sh
python run.py --alg PPO --config configs/kick/T1_prekick.yaml
```

Sanity-check the policy walks toward the ball:

```sh
python run.py --test --alg PPO --config configs/kick/T1_prekick.yaml \
    --checkpoint <PATH/TO/PREKICK/CHECKPOINT>
```

### Stage 2 — Directional kicking (teacher)

Fine-tune the Stage 1 policy to maximize ball velocity toward the goal:

```sh
python run.py --alg PPO --config configs/kick/T1_kick.yaml \
    --checkpoint <PATH/TO/PREKICK/CHECKPOINT>
```

### Stage 3 — Teacher policy distillation (student, DAgger)

Distill the privileged teacher into a student that sees noisy, delayed, and occlusion-masked ball/goal observations:

```sh
python run.py --alg DAgger --config configs/kick/T1_kick_dagger.yaml \
    --expert_path <PATH/TO/KICK/TEACHER/CHECKPOINT>
```

### Stage 4 — Student adaptation and refinement (N-P3O)

The paper's main result: adapt the distilled student under realistic perception with N-P3O constrained RL.

```sh
python run.py --alg P3O --config configs/kick/T1_kick_adaptation_p3o.yaml \
    --checkpoint <PATH/TO/DISTILLED/STUDENT/CHECKPOINT>
```

A PPO baseline (no constrained RL, used for the ablation in Table IV) is also provided:

```sh
python run.py --alg PPO --config configs/kick/T1_kick_adaptation_ppo.yaml \
    --checkpoint <PATH/TO/DISTILLED/STUDENT/CHECKPOINT>
```

### Evaluation

```sh
python run.py --test --alg Player --config <CONFIG> --checkpoint <CHECKPOINT>
```

Pass `--player_mode soccer` to sweep the 9×9 ball-position grid used in the paper's simulation evaluation (Fig. 7).

Evaluation videos are saved under `<CHECKPOINT>/videos/<date-time>.mp4` (disable with `record_video: false` in the config).

## Learned Odometry

Train the leg-inertial odometry module (Section IV-C) from a trained kicking policy:

```sh
python run.py --alg Odom --config configs/kick/T1_kick.yaml \
    --checkpoint <PATH/TO/KICK/CHECKPOINT>
```

Test a learned odometry model:

```sh
python run.py --test --alg Odom --config configs/kick/T1_kick.yaml \
    --checkpoint <PATH/TO/ODOM/CHECKPOINT>
```

## Command-line Overrides

Any value from the config file can be overridden on the command line:

| Flag | Purpose |
| --- | --- |
| `--checkpoint` | Path to a checkpoint (use `-1` for the most recent). |
| `--expert_path` | Teacher checkpoint for DAgger. |
| `--num_envs` | Parallel envs. |
| `--headless` | Run without a viewer. |
| `--sim_device`, `--rl_device` | e.g. `cuda:0`, `cpu`. |
| `--seed` | Random seed. |
| `--max_iterations` | Training iteration cap. |
| `--disable_logging` | Turn off Weights & Biases. |

## Logging

TensorBoard logs and saved models live under `logs/`:

```sh
tensorboard --logdir logs
```

For Weights & Biases:

```sh
wandb login
```

Disable W&B by setting `use_wandb: false` in the config or passing `--disable_logging`.

## Hardware Deployment

The real-robot deployment (Booster T1, ZED 2i stereo camera, YOLOv8 ball detector, learned leg-inertial odometry) is described in Section IV of the paper. The control policy is executed at 50 Hz via the Booster SDK.

## Citation

```bibtex
@inproceedings{xu2026humanoidsoccer,
  title     = {Learning Agile Striker Skills for Humanoid Soccer Robots from Noisy Sensory Input},
  author    = {Xu, Zifan and Seo, Myoungkyu and Lee, Dongmyeong and Fu, Hao and Hu, Jiaheng and Cui, Jiaxun and Jiang, Yuqian and Wang, Zhihan and Brund, Anastasiia and Biswas, Joydeep and Stone, Peter},
  booktitle = {IEEE International Conference on Robotics and Automation (ICRA)},
  year      = {2026}
}
```

## Acknowledgments

The training framework is adapted from [Booster Gym](https://github.com/BoosterRobotics/booster_gym). The T1 URDF and meshes are provided by [Booster Robotics](https://boosterobotics.com/).
