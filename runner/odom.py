import os
import glob
import yaml
import argparse
import numpy as np
import random
import time
import signal
import imageio
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from model import *
from utils.buffer import ExperienceBuffer
from utils.utils import discount_values, surrogate_loss
from utils.recorder import Recorder
from envs import *
from runner.ppo import PPO



class Odom(PPO):

    def __init__(self, cfg, test=False):
        self.test = test
        self.cfg = cfg
        # prepare the environment
        self._set_seed()
        task_class = eval(self.cfg["basic"]["task"])
        self.env = task_class(self.cfg)

        self.device = self.cfg["basic"]["rl_device"]
        self.learning_rate = self.cfg["algorithm"]["learning_rate"]
        # load rollout policy
        self.model = eval(self.cfg["algorithm"]["model_class"])(
            self.env.num_actions,
            self.env.num_prop,
            self.env.hist_len,
            self.env.num_privileged_obs
        ).to(self.device)
        # initialize odom model
        # Input to Odom hardcoded: gravity (3), angular velocity (3), dof pos (num_actions), dof vel (num_actions), and last action (num_actions)
        self.odom_input_dim = 6 + 3 * self.env.num_actions
        self.odom_model = OdomModel(self.odom_input_dim, self.env.hist_len).to(self.device)

        self.odom_optimizer = torch.optim.Adam(self.odom_model.parameters(), lr=self.learning_rate)
        self._load()

        self.buffer = ExperienceBuffer(self.cfg["runner"]["horizon_length"], self.env.num_envs, self.device)
        self.buffer.add_buffer("odom_obses", (self.env.hist_len, self.odom_input_dim))
        self.buffer.add_buffer("odom", (4,))  # dx, dy, dz, dtheta
        self.buffer.add_buffer("dones", (), dtype=bool)

    def _set_seed(self):
        if self.cfg["basic"]["seed"] == -1:
            self.cfg["basic"]["seed"] = np.random.randint(0, 10000)
        print("Setting seed: {}".format(self.cfg["basic"]["seed"]))

        random.seed(self.cfg["basic"]["seed"])
        np.random.seed(self.cfg["basic"]["seed"])
        torch.manual_seed(self.cfg["basic"]["seed"])
        os.environ["PYTHONHASHSEED"] = str(self.cfg["basic"]["seed"])
        torch.cuda.manual_seed(self.cfg["basic"]["seed"])
        torch.cuda.manual_seed_all(self.cfg["basic"]["seed"])

    def _load(self):
        if not self.cfg["basic"]["checkpoint"]:
            return
        if (self.cfg["basic"]["checkpoint"] == "-1") or (self.cfg["basic"]["checkpoint"] == -1):
            self.cfg["basic"]["checkpoint"] = sorted(glob.glob(os.path.join("logs", "**/*.pth"), recursive=True), key=os.path.getmtime)[-1]
        print("Loading model from {}".format(self.cfg["basic"]["checkpoint"]))
        model_dict = torch.load(self.cfg["basic"]["checkpoint"], map_location=self.device, weights_only=True)
        self.model.load_state_dict(model_dict["model"], strict=False)
        try:
            self.odom_model.load_state_dict(model_dict["odom_model"])
            self.odom_optimizer.load_state_dict(model_dict["odom_optimizer"])
        except Exception as e:
            print(f"Failed to load odom model: {e}")

    def se2_relative(self, x1, y1, theta1, x2, y2, theta2, normalize_angle=True):
        """
        All inputs: tensors of shape (B,)
        Returns: dx, dy, dtheta each (B,)
        Computes pose2 in the local frame of pose1.
        """
        # translation difference in world frame
        dx_w = x2 - x1
        dy_w = y2 - y1

        # rotate into frame 1 (apply R(-theta1) = R(theta1)^T)
        c1 = torch.cos(theta1)
        s1 = torch.sin(theta1)
        dx =  c1 * dx_w + s1 * dy_w
        dy = -s1 * dx_w + c1 * dy_w

        # heading difference; robust wrap to (-pi, pi]
        dtheta = theta2 - theta1
        if normalize_angle:
            dtheta = torch.atan2(torch.sin(dtheta), torch.cos(dtheta))

        return dx, dy, dtheta

    def se2_compose(self, x, y, theta, dx, dy, dtheta, normalize_angle=True):
        """
        Pose update: (x, y, theta) in world frame ⊕ (dx, dy, dtheta) in body frame
        All inputs: tensors of shape (B,)
        Returns: new_x, new_y, new_theta
        """
        c = torch.cos(theta)
        s = torch.sin(theta)

        new_x = x + c * dx - s * dy
        new_y = y + s * dx + c * dy
        new_theta = theta + dtheta

        if normalize_angle:
            new_theta = torch.atan2(torch.sin(new_theta), torch.cos(new_theta))

        return new_x, new_y, new_theta

    def train(self):
        self.recorder = Recorder(self.cfg)
        obs, infos = self.env.reset()
        odom_obs = self.env.get_odom_observations()
        pos, theta = self.env.compute_odom()
        # initialize at random episode length
        if self.cfg["runner"]["random_init_episode_length"]:
            max_episode_length = np.ceil(self.cfg["rewards"]["episode_length_s"] / self.env.dt)
            self.env.episode_length_buf = torch.randint(0, int(max_episode_length), (self.env.num_envs,), device=self.device)

        obs = obs.to(self.device)
        privileged_obs = infos["privileged_obs"].to(self.device)
        for it in range(self.cfg["basic"]["max_iterations"]):
            # within horizon_length, env.step() is called with same act
            for n in range(self.cfg["runner"]["horizon_length"]):
                with torch.no_grad():
                    dist = self.model.act(obs, privileged_obs)
                    act = dist.sample()

                obs, rew, done, infos = self.env.step(act)
                odom_obs = self.env.get_odom_observations()
                new_pos, new_theta = self.env.compute_odom()
                obs, rew, done, odom_obs = obs.to(self.device), rew.to(self.device), done.to(self.device), odom_obs.to(self.device)
                # compute dx, dy, z, dtheta in robot frame
                dx, dy, dtheta = self.se2_relative(pos[:, 0], pos[:, 1], theta, new_pos[:, 0], new_pos[:, 1], new_theta)
                odom = torch.stack((dx, dy, new_pos[:, 2], dtheta), dim=-1)

                pos, theta = new_pos, new_theta
                privileged_obs = infos["privileged_obs"].to(self.device)
                self.buffer.update_data("odom_obses", n, odom_obs)
                self.buffer.update_data("odom", n, odom)
                self.buffer.update_data("dones", n, done)
                ep_info = {"reward": rew}
                ep_info.update(infos["rew_terms"])
                self.recorder.record_episode_statistics(done, ep_info, it, n == (self.cfg["runner"]["horizon_length"] - 1))

            # update the policy
            obses = self.buffer["odom_obses"].reshape(-1, self.env.hist_len, self.odom_input_dim)
            odoms = self.buffer["odom"].reshape(-1, 4)
            dones = self.buffer["dones"].reshape(-1)

            num_samples = obses.shape[0]
            num_minibatch = self.cfg["runner"].get("num_minibatch", 1)
            mini_epochs = self.cfg["runner"].get("mini_epochs", 1)
            indices = torch.randperm(num_samples, device=self.device)
            minibatch_size = num_samples // num_minibatch
            
            for e in range(mini_epochs):
                mean_loss = 0
                for j in range(num_minibatch):
                    start = j * minibatch_size
                    end = (j + 1) * minibatch_size if j < num_minibatch - 1 else num_samples
                    mb_idx = indices[start:end]

                    mb_obses = obses[mb_idx]
                    mb_odoms = odoms[mb_idx]
                    mb_dones = dones[mb_idx]
                    
                    pred_odom = self.odom_model(mb_obses)
                    loss = (pred_odom - mb_odoms) ** 2
                    loss[mb_dones] = 0.0
                    loss = loss.mean()
                    
                    self.odom_optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.odom_model.parameters(), 100.0)
                    self.odom_optimizer.step()
                    
                    mean_loss += loss.item()
                print("Iter: {}, Mini-epoch: {}, Loss: {}".format(it, e, mean_loss / num_minibatch))

            log_dict = {"mean_loss": mean_loss / (num_minibatch * mini_epochs)}
            self.recorder.record_statistics(log_dict, it)

            if (it + 1) % self.cfg["runner"]["save_interval"] == 0:
                self.recorder.save(
                    {
                        "model": self.model.state_dict(),
                        "odom_model": self.odom_model.state_dict(),
                        "odom_optimizer": self.odom_optimizer.state_dict(),
                    },
                    it + 1,
                )
            print("epoch: {}/{}".format(it + 1, self.cfg["basic"]["max_iterations"]))

    def play(self):
        obs, infos = self.env.reset()
        obs = obs.to(self.device)
        privileged_obs = infos["privileged_obs"].to(self.device)

        pos, theta = self.env.compute_odom()
        pred_pos, pred_theta = pos, theta
        if self.cfg["viewer"]["record_video"]:
            if self.cfg["basic"]["checkpoint"]:
                video_folder = os.path.dirname(self.cfg["basic"]["checkpoint"])
                video_folder = os.path.join(video_folder, "..", "videos")
            else:
                video_folder = "videos"
            name = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
            video_folder = os.path.join(video_folder, name)
            os.makedirs(video_folder, exist_ok=True)
            record_time = self.cfg["viewer"]["record_interval"]

        traj_pos = []
        traj_theta = []
        traj_pred_pos = []
        traj_pred_theta = []
        i = 0
        while True:
            i += 1
            if i == 50:
                pred_pos = pos
                pred_theta = theta
            with torch.no_grad():
                dist = self.model.act(obs, privileged_obs)
                act = dist.loc
                obs, rew, done, infos = self.env.step(act)
                obs, rew, done = obs.to(self.device), rew.to(self.device), done.to(self.device)
                privileged_obs = infos["privileged_obs"].to(self.device)

                new_pos, new_theta = self.env.compute_odom()
                dx, dy, dtheta = self.se2_relative(pos[:, 0], pos[:, 1], theta, new_pos[:, 0], new_pos[:, 1], new_theta)
                out = self.odom_model(obs)
                pred_dx, pred_dy, z, pred_dtheta = out[:, 0], out[:, 1], out[:, 2], out[:, 3]

                # update pred pos and theta
                pred_x, pred_y, pred_theta = self.se2_compose(pred_pos[:, 0], pred_pos[:, 1], pred_theta, pred_dx, pred_dy, pred_dtheta)
                # pred_x, pred_y, pred_theta = self.se2_compose(pred_pos[:, 0], pred_pos[:, 1], pred_theta, dx, dy, dtheta)
                pos, theta = new_pos, new_theta
                pred_pos = torch.stack((pred_x, pred_y, z), dim=-1)

                # if done, reset pred pos and theta
                pred_pos[done] = pos[done]
                pred_theta[done] = theta[done]

                # compute error
                error = torch.norm(pred_pos - pos, dim=-1)
                print("Error: {:.2f}; X: {:.2f}; Y: {:.2f}; Theta: {:.2f}".format(
                    error[0].item(), pos[0, 0].item(), pos[0, 1].item(), theta[0].item()))
                
                traj_pos.append(pos.cpu().numpy())
                traj_theta.append(theta.cpu().numpy())
                traj_pred_pos.append(pred_pos.cpu().numpy())
                traj_pred_theta.append(pred_theta.cpu().numpy())

            if self.cfg["viewer"]["record_video"]:
                record_time -= self.env.dt
                print("Remaining record time: {:.2f}".format(record_time), end="\r")
                if record_time < 0:
                    record_time += self.cfg["viewer"]["record_interval"]
                    self.interrupt = False
                    signal.signal(signal.SIGINT, self.interrupt_handler)
                    with imageio.get_writer(os.path.join(video_folder, "video.mp4"), fps=int(1.0 / self.env.dt)) as self.writer:
                        for frame in self.env.camera_frames:
                            self.writer.append_data(frame)
                    self.writer.close()
                    # save the video
                    print("Video saved to {}".format(os.path.join(video_folder, "video.mp4")))

                    # plot the trajectory
                    traj_pos = np.array(traj_pos)
                    traj_theta = np.array(traj_theta)
                    traj_pred_pos = np.array(traj_pred_pos)
                    traj_pred_theta = np.array(traj_pred_theta)
                    
                    # Create trajectory plots
                    self._plot_trajectories(traj_pos, traj_theta, traj_pred_pos, traj_pred_theta, video_folder)
                    
                    if self.interrupt:
                        raise KeyboardInterrupt
                    
                    break
                    signal.signal(signal.SIGINT, signal.default_int_handler)

    def _plot_trajectories(self, traj_pos, traj_theta, traj_pred_pos, traj_pred_theta, save_folder):
        """Plot ground truth vs predicted trajectories"""
        import matplotlib.pyplot as plt
        
        # Convert to numpy arrays if they aren't already
        traj_pos = np.array(traj_pos)
        traj_theta = np.array(traj_theta)
        traj_pred_pos = np.array(traj_pred_pos)
        traj_pred_theta = np.array(traj_pred_theta)
        
        # Get number of environments
        num_envs = traj_pos.shape[1]
        timesteps = np.arange(traj_pos.shape[0])
        
        # Create plots for each environment
        for env_idx in range(num_envs):
            # Extract data for this environment
            env_pos = traj_pos[:, env_idx, :]  # (T, 3) - x, y, z
            env_theta = traj_theta[:, env_idx]  # (T,)
            env_pred_pos = traj_pred_pos[:, env_idx, :]  # (T, 3) - x, y, z
            env_pred_theta = traj_pred_theta[:, env_idx]  # (T,)
            
            # Find reset points (where done=True, which means position jumps)
            # We'll detect large jumps in position as reset points
            pos_diff = np.linalg.norm(np.diff(env_pos[:, :2], axis=0), axis=1)  # 2D position differences
            reset_threshold = 1.0  # Threshold for detecting resets
            reset_indices = np.where(pos_diff > reset_threshold)[0]
            
            # Create figure with subplots
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
            
            # Plot 1: 2D Trajectory (X-Y view)
            ax1.plot(env_pos[:, 0], env_pos[:, 1], 'b-', linewidth=2, label='Ground Truth', alpha=0.8)
            ax1.plot(env_pred_pos[:, 0], env_pred_pos[:, 1], 'r--', linewidth=2, label='Predicted', alpha=0.8)
            
            # Mark start and end points
            ax1.plot(env_pos[0, 0], env_pos[0, 1], 'go', markersize=8, label='Start')
            ax1.plot(env_pos[-1, 0], env_pos[-1, 1], 'ro', markersize=8, label='End')
            
            # Mark reset points and break lines
            for reset_idx in reset_indices:
                if reset_idx > 0 and reset_idx < len(env_pos) - 1:
                    # Draw a gap at reset points to avoid connecting paths
                    ax1.plot(env_pos[reset_idx, 0], env_pos[reset_idx, 1], 'kx', markersize=10, markeredgewidth=3)
                    # Add a small gap by plotting the next point slightly offset
                    if reset_idx + 1 < len(env_pos):
                        ax1.plot(env_pos[reset_idx + 1, 0], env_pos[reset_idx + 1, 1], 'go', markersize=6)
            
            ax1.set_xlabel('X Position')
            ax1.set_ylabel('Y Position')
            ax1.set_title(f'2D Trajectory - Environment {env_idx}')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            ax1.axis('equal')
            
            # Plot 2: Position over time
            ax2.plot(timesteps, env_pos[:, 0], 'b-', linewidth=2, label='GT X', alpha=0.8)
            ax2.plot(timesteps, env_pos[:, 1], 'g-', linewidth=2, label='GT Y', alpha=0.8)
            ax2.plot(timesteps, env_pred_pos[:, 0], 'r--', linewidth=2, label='Pred X', alpha=0.8)
            ax2.plot(timesteps, env_pred_pos[:, 1], 'm--', linewidth=2, label='Pred Y', alpha=0.8)
            
            # Mark reset points
            for reset_idx in reset_indices:
                ax2.axvline(x=reset_idx, color='k', linestyle=':', alpha=0.5)
            
            ax2.set_xlabel('Timestep')
            ax2.set_ylabel('Position')
            ax2.set_title(f'Position vs Time - Environment {env_idx}')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # Plot 3: Orientation over time
            ax3.plot(timesteps, np.rad2deg(env_theta), 'b-', linewidth=2, label='Ground Truth', alpha=0.8)
            ax3.plot(timesteps, np.rad2deg(env_pred_theta), 'r--', linewidth=2, label='Predicted', alpha=0.8)
            
            # Mark reset points
            for reset_idx in reset_indices:
                ax3.axvline(x=reset_idx, color='k', linestyle=':', alpha=0.5)
            
            ax3.set_xlabel('Timestep')
            ax3.set_ylabel('Orientation (degrees)')
            ax3.set_title(f'Orientation vs Time - Environment {env_idx}')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            # Plot 4: Position error over time
            pos_error = np.linalg.norm(env_pos[:, :2] - env_pred_pos[:, :2], axis=1)
            ax4.plot(timesteps, pos_error, 'r-', linewidth=2, label='Position Error', alpha=0.8)
            
            # Mark reset points
            for reset_idx in reset_indices:
                ax4.axvline(x=reset_idx, color='k', linestyle=':', alpha=0.5)
            
            ax4.set_xlabel('Timestep')
            ax4.set_ylabel('Position Error (m)')
            ax4.set_title(f'Position Error vs Time - Environment {env_idx}')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            # Add overall statistics
            mean_error = np.mean(pos_error)
            max_error = np.max(pos_error)
            ax4.text(0.02, 0.98, f'Mean Error: {mean_error:.3f} m\nMax Error: {max_error:.3f} m', 
                     transform=ax4.transAxes, verticalalignment='top',
                     bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
            
            plt.tight_layout()
            plt.savefig(os.path.join(save_folder, f'trajectory_analysis_env_{env_idx}.png'), 
                       dpi=300, bbox_inches='tight')
            plt.close()
        
        # Create a combined summary plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        # Combined 2D trajectories for all environments
        colors = plt.cm.tab10(np.linspace(0, 1, num_envs))
        for env_idx in range(num_envs):
            env_pos = traj_pos[:, env_idx, :2]  # Only x, y
            env_pred_pos = traj_pred_pos[:, env_idx, :2]
            
            # Find reset points for this environment
            pos_diff = np.linalg.norm(np.diff(env_pos, axis=0), axis=1)
            reset_indices = np.where(pos_diff > reset_threshold)[0]
            
            # Plot ground truth with gaps at resets
            for i in range(len(env_pos) - 1):
                if i not in reset_indices:
                    ax1.plot(env_pos[i:i+2, 0], env_pos[i:i+2, 1], 
                            color=colors[env_idx], linewidth=2, alpha=0.8)
            
            # Plot predicted trajectory
            ax1.plot(env_pred_pos[:, 0], env_pred_pos[:, 1], 
                    color=colors[env_idx], linestyle='--', linewidth=1, alpha=0.6)
        
        ax1.set_xlabel('X Position')
        ax1.set_ylabel('Y Position')
        ax1.set_title('Combined 2D Trajectories (All Environments)')
        ax1.grid(True, alpha=0.3)
        ax1.axis('equal')
        
        # Overall error statistics
        all_errors = []
        for env_idx in range(num_envs):
            env_pos = traj_pos[:, env_idx, :2]
            env_pred_pos = traj_pred_pos[:, env_idx, :2]
            pos_error = np.linalg.norm(env_pos - env_pred_pos, axis=1)
            all_errors.append(pos_error)
        
        all_errors = np.array(all_errors)
        mean_error_per_env = np.mean(all_errors, axis=1)
        
        ax2.bar(range(num_envs), mean_error_per_env, color=colors, alpha=0.7)
        ax2.set_xlabel('Environment Index')
        ax2.set_ylabel('Mean Position Error (m)')
        ax2.set_title('Mean Position Error per Environment')
        ax2.grid(True, alpha=0.3)
        
        # Add overall statistics
        overall_mean = np.mean(all_errors)
        overall_std = np.std(all_errors)
        ax2.text(0.02, 0.98, f'Overall Mean: {overall_mean:.3f} ± {overall_std:.3f} m', 
                 transform=ax2.transAxes, verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_folder, 'trajectory_summary.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Trajectory plots saved to {save_folder}")