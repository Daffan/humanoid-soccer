import argparse
import yaml

import isaacgym
from runner import *

def _get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--alg", required=True, type=str, help="Path to the runner class to run.", choices=["PPO", "DAgger", "Odom", "Player", "P3O"])
    parser.add_argument("--test", action="store_true", help="Run in test mode.")
    parser.add_argument("--config", required=True, type=str, help="Path to the config file to run.")
    parser.add_argument("--checkpoint", type=str, help="Path of the model checkpoint to load. Overrides config file if provided.")
    parser.add_argument("--num_envs", type=int, help="Number of environments to create. Overrides config file if provided.")
    parser.add_argument("--headless", type=bool, help="Run headless without creating a viewer window. Overrides config file if provided.")
    parser.add_argument("--sim_device", type=str, help="Device for physics simulation. Overrides config file if provided.")
    parser.add_argument("--rl_device", type=str, help="Device for the RL algorithm. Overrides config file if provided.")
    parser.add_argument("--seed", type=int, help="Random seed. Overrides config file if provided.")
    parser.add_argument("--max_iterations", type=int, help="Maximum number of training iterations. Overrides config file if provided.")
    parser.add_argument("--disable_logging", action="store_true", help="Disable wandb logging. Overrides config file if provided.")
    # DAgger related
    parser.add_argument("--expert_path", type=str, help="Path of the expert policy to load. Overrides config file if provided.")
    # Player related
    parser.add_argument("--player_mode", type=str, help="Mode to run the player. Overrides config file if provided.", choices=["soccer", "reward_to_go"])
    args = parser.parse_args()

    return args

# Override config file with args
def _update_cfg_from_args(args):
    cfg_file = args.config
    with open(cfg_file, "r", encoding="utf-8") as f:
        cfg = yaml.load(f.read(), Loader=yaml.FullLoader)
    for arg in vars(args):
        if getattr(args, arg) is not None:
            if arg == "num_envs":
                cfg["env"][arg] = getattr(args, arg)
            else:
                cfg["basic"][arg] = getattr(args, arg)

    if args.expert_path is not None:
        cfg["basic"]["expert_path"] = args.expert_path

    if not args.test:
        cfg["viewer"]["record_video"] = False

    if args.disable_logging:
        cfg["runner"]["use_wandb"] = False

    return cfg

if __name__ == "__main__":
    args = _get_args()
    cfg = _update_cfg_from_args(args)
    Runner = eval(args.alg)
    if args.test:
        runner = Runner(cfg, test=True)
        runner.export_policy()
        if args.player_mode == "soccer":
            runner.play_soccer()
        elif args.player_mode == "reward_to_go":
            runner.play_reward_to_go()
        else:
            runner.play()
    else:
        runner = Runner(cfg, test=False)
        runner.train()
