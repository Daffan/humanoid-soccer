import os
import glob
import numpy as np

import torch
import torch.nn.functional as F

from .ppo import PPO
from model import *
from utils.buffer import ExperienceBuffer
from utils.utils import discount_values, surrogate_loss
from utils.recorder import Recorder
from envs import *

class P3O(PPO):
    def __init__(self, cfg, test=False):
        super().__init__(cfg, test)

        self.num_rewards = 2
        self.buffer.add_buffer("multi_rewards", (2,))

    def _load(self):
        if not self.cfg["basic"]["checkpoint"]:
            return
        if (self.cfg["basic"]["checkpoint"] == "-1") or (self.cfg["basic"]["checkpoint"] == -1):
            self.cfg["basic"]["checkpoint"] = sorted(glob.glob(os.path.join("logs", "**/*.pth"), recursive=True), key=os.path.getmtime)[-1]
        print("Loading model from {}".format(self.cfg["basic"]["checkpoint"]))
        model_dict = torch.load(self.cfg["basic"]["checkpoint"], map_location=self.device, weights_only=True)
        # do not load logstd
        model_dict["model"].pop("logstd", None)
        critic_model_dict = {}
        other_model_dict = {}
        for k, v in model_dict["model"].items():
            if "critics." in k:
                critic_model_dict[k.split("critics.")[-1]] = v
            elif "critic." in k:
                pass
            else:
                other_model_dict[k] = v
        self.model.load_state_dict(other_model_dict, strict=False)
        if critic_model_dict:
            try:
                # Resume both critics when loading a P3O checkpoint. A distilled
                # student has only a single, untrained critic, so both P3O
                # critics intentionally start fresh in that case.
                self.model.critics.load_state_dict(critic_model_dict)
            except Exception as e:
                print(f"Failed to load critic: {e}")
        try:
            self.env.curriculum_prob = model_dict["curriculum"]
        except Exception as e:
            print(f"Failed to load curriculum: {e}")
        # try:
        #     self.optimizer.load_state_dict(model_dict["optimizer"])
        # except Exception as e:
        #     print(f"Failed to load optimizer: {e}")

    def train(self):
        self.recorder = Recorder(self.cfg)
        obs, infos = self.env.reset()
        # initialize at random episode length
        if self.cfg["runner"]["random_init_episode_length"]:
            max_episode_length = np.ceil(self.cfg["rewards"]["episode_length_s"] / self.env.dt)
            self.env.episode_length_buf = torch.randint(0, int(max_episode_length), (self.env.num_envs,), device=self.device)

        obs = obs.to(self.device)
        privileged_obs = infos["privileged_obs"].to(self.device)
        for it in range(self.cfg["basic"]["max_iterations"]):
            # within horizon_length, env.step() is called with same act
            for n in range(self.cfg["runner"]["horizon_length"]):
                self.buffer.update_data("obses", n, obs)
                self.buffer.update_data("privileged_obses", n, privileged_obs)
                with torch.no_grad():
                    dist = self.model.act(obs, privileged_obs)  # teacher policy needs privileged obs
                    act = dist.sample()
                obs, rew, done, infos = self.env.step(act)
                obs, rew, done = obs.to(self.device), rew.to(self.device), done.to(self.device)
                privileged_obs = infos["privileged_obs"].to(self.device)
                self.buffer.update_data("actions", n, act)
                self.buffer.update_data("rewards", n, rew)
                self.buffer.update_data("multi_rewards", n, self.env.extras["multi_rew"])
                self.buffer.update_data("dones", n, done)
                self.buffer.update_data("time_outs", n, infos["time_outs"].to(self.device))
                ep_info = {"reward": rew}
                ep_info.update({
                    "reward_0": self.env.extras["multi_rew"][:, 0],
                    "reward_1": self.env.extras["multi_rew"][:, 1],
                })
                ep_info.update(infos["rew_terms"])
                self.recorder.record_episode_statistics(done, ep_info, it, n == (self.cfg["runner"]["horizon_length"] - 1))

            with torch.no_grad():
                old_dist = self.model.act(self.buffer["obses"], self.buffer["privileged_obses"])
                old_actions_log_prob = old_dist.log_prob(self.buffer["actions"]).sum(dim=-1)

            mean_value_loss = [0.0, 0.0]
            mean_actor_loss = 0
            mean_bound_loss = 0
            mean_entropy = 0
            mean_cost_surrogate_loss = 0
            mean_main_surrogate_loss = 0
            mean_cost_viol = 0
            mean_cost_viol_count = 0
            for n in range(self.cfg["runner"]["mini_epochs"]):
                values = self.model.est_value(self.buffer["obses"], self.buffer["privileged_obses"])
                last_values = self.model.est_value(obs, privileged_obs)
                value_losses = []
                with torch.no_grad():
                    self.buffer["multi_rewards"][self.buffer["time_outs"]] = values[self.buffer["time_outs"]]
                    multi_advantages = []
                    for i in range(self.num_rewards):
                        advantages = discount_values(
                            self.buffer["multi_rewards"][..., i],
                            self.buffer["dones"] | self.buffer["time_outs"],
                            values[..., i],
                            last_values[..., i],
                            self.cfg["algorithm"]["gamma"],
                            self.cfg["algorithm"]["lam"],
                        )
                        multi_advantages.append(advantages)
                    multi_advantages = torch.stack(multi_advantages, dim=-1)
                    returns = values + multi_advantages
                for i in range(self.num_rewards):
                    value_losses.append(F.mse_loss(values[..., i], returns[..., i]))
                value_loss = sum(value_losses) / len(value_losses)

                dist = self.model.act(self.buffer["obses"], self.buffer["privileged_obses"])
                actions_log_prob = dist.log_prob(self.buffer["actions"]).sum(dim=-1)

                epsilon = self.cfg["algorithm"]["epsilon"]
                # epsilon = torch.inf
                e_clip = 0.2
                gamma = self.cfg["algorithm"]["gamma"]
                cost_advantage = multi_advantages[..., 1]

                ratio = torch.exp(actions_log_prob - old_actions_log_prob)
                raw_cost_surrogate = -cost_advantage * ratio
                raw_cost_surrogate_clipped = -cost_advantage * torch.clamp(ratio, 1.0 - e_clip, 1.0 + e_clip)
                raw_cost_surrogate_loss = torch.max(raw_cost_surrogate, raw_cost_surrogate_clipped)

                # cost_viol = -raw_cost_surrogate_loss + (1 - gamma) * (returns[..., 1] - epsilon)
                cost_viol = returns[..., 1] - epsilon
                cost_viol_mask = cost_viol < 0  # envs that violate the cost constraint
                
                # Enhanced cost violation statistics
                cost_viol_count = cost_viol_mask.sum().item()
                cost_viol_rate = cost_viol_mask.float().mean().item()
                cost_viol_mean = cost_viol[cost_viol_mask].mean().item() if cost_viol_count > 0 else 0.0
                cost_viol_std = cost_viol[cost_viol_mask].std().item() if cost_viol_count > 0 else 0.0
                
                # print(f"Cost Violation Stats:")
                # print(f"  Total violations: {cost_viol_count}")
                # print(f"  Violation rate: {cost_viol_rate:.3f} ({cost_viol_rate*100:.1f}%)")
                # print(f"  Mean violation: {cost_viol_mean:.6f}")
                # print(f"  Std violation: {cost_viol_std:.6f}")
                # print(f"  Global stats - Sum: {cost_viol.sum().item():.6f}, Mean: {cost_viol.mean().item():.6f}, Max: {cost_viol.max().item():.6f}, Min: {cost_viol.min().item():.6f}")

                if cost_viol_mask.sum() > self.cfg["algorithm"]["min_cost_viol_count"]:
                    # bad policy gradient estimation if the sample is small
                    masked_cost_advantage = cost_advantage[cost_viol_mask]
                    cost_advantage_mu = masked_cost_advantage.mean()
                    cost_advantage_std = masked_cost_advantage.std()
                    cost_advantage_norm = (masked_cost_advantage - cost_advantage_mu) / (cost_advantage_std + 1e-6)
                    cost_surrogate = -cost_advantage_norm * ratio[cost_viol_mask]
                    cost_surrogate_clipped = -cost_advantage_norm * torch.clamp(ratio[cost_viol_mask], 1.0 - e_clip, 1.0 + e_clip)
                    cost_surrogate_loss = torch.max(cost_surrogate, cost_surrogate_clipped)
                else:
                    cost_surrogate_loss = torch.zeros_like(cost_advantage)

                main_advantage = multi_advantages[..., 0] + cost_advantage * self.cfg["algorithm"]["cost_coef"]
                main_advantage_mu = main_advantage.mean()
                main_advantage_std = main_advantage.std()

                main_advantage_norm = (main_advantage - main_advantage_mu) / (main_advantage_std + 1e-6)
                main_surrogate = -main_advantage_norm * ratio
                main_surrogate_clipped = -main_advantage_norm * torch.clamp(ratio, 1.0 - e_clip, 1.0 + e_clip)
                main_surrogate_loss = torch.max(main_surrogate, main_surrogate_clipped)

                actor_loss = cost_surrogate_loss.mean() + main_surrogate_loss.mean()

                bound_loss = torch.clip(dist.loc - 1.0, min=0.0).square().mean() + torch.clip(dist.loc + 1.0, max=0.0).square().mean()

                entropy = dist.entropy().sum(dim=-1)

                loss = (
                    value_loss
                    + actor_loss
                    + self.cfg["algorithm"]["bound_coef"] * bound_loss
                    + self.cfg["algorithm"]["entropy_coef"] * entropy.mean()
                )
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)  # TODO: check this gradient clip!!!!
                self.optimizer.step()

                with torch.no_grad():
                    if self.cfg["algorithm"]["adaptive_lr"]:
                        kl = torch.sum(
                            torch.log(dist.scale / old_dist.scale)
                            + 0.5 * (torch.square(old_dist.scale) + torch.square(dist.loc - old_dist.loc)) / torch.square(dist.scale)
                            - 0.5,
                            axis=-1,
                        )
                        kl_mean = torch.mean(kl)
                        if kl_mean > self.cfg["algorithm"]["desired_kl"] * 2:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.cfg["algorithm"]["desired_kl"] / 2:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                        for param_group in self.optimizer.param_groups:
                            param_group["lr"] = self.learning_rate
                    else:
                        kl_mean = 0.0

                for i in range(self.num_rewards):
                    mean_value_loss[i] += value_losses[i].item()

                mean_actor_loss += actor_loss.item()
                mean_bound_loss += bound_loss.item()
                # Keep logging accumulators as Python scalars. Holding a tensor
                # here retains the final autograd graph until the next rollout.
                mean_entropy += entropy.mean().item()
                mean_cost_surrogate_loss += cost_surrogate_loss.mean().item()
                mean_main_surrogate_loss += main_surrogate_loss.mean().item()
                mean_cost_viol_count += cost_viol_rate
                mean_cost_viol += cost_viol_mean

            for i in range(self.num_rewards):
                mean_value_loss[i] /= self.cfg["runner"]["mini_epochs"]
            mean_actor_loss /= self.cfg["runner"]["mini_epochs"]
            mean_bound_loss /= self.cfg["runner"]["mini_epochs"]
            mean_entropy /= self.cfg["runner"]["mini_epochs"]
            mean_cost_surrogate_loss /= self.cfg["runner"]["mini_epochs"]
            mean_main_surrogate_loss /= self.cfg["runner"]["mini_epochs"]
            mean_cost_viol /= self.cfg["runner"]["mini_epochs"]
            mean_cost_viol_count /= self.cfg["runner"]["mini_epochs"]

            # TODO: removed curriculum learning logging, do it for other runners too
            record_dict = {
                "actor_loss": mean_actor_loss,
                "bound_loss": mean_bound_loss,
                "entropy": mean_entropy,
                "kl_mean": kl_mean,
                "lr": self.learning_rate,
                "cost_surrogate_loss": mean_cost_surrogate_loss,
                "main_surrogate_loss": mean_main_surrogate_loss,
                "cost_viol": mean_cost_viol,
                "cost_viol_count": mean_cost_viol_count,
            }
            for i in range(self.num_rewards):
                record_dict["value_loss_{}".format(i)] = mean_value_loss[i]
            self.recorder.record_statistics(
                record_dict,
                it,
            )

            if (it + 1) % self.cfg["runner"]["save_interval"] == 0:
                self.recorder.save(
                    {
                        "model": self.model.state_dict(),
                        "optimizer": self.optimizer.state_dict(),
                    },
                    it + 1,
                )
            print("epoch: {}/{}".format(it + 1, self.cfg["basic"]["max_iterations"]))





