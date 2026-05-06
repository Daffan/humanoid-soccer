import os
import time
import signal
import imageio
import torch
import numpy as np
import matplotlib.pyplot as plt

from runner.ppo import PPO

# Plot formatting constants
PLOT_FONT_SIZE = 12


class Player(PPO):
    def __init__(self, cfg, test=False):
        super().__init__(cfg, test)

    def play_soccer(self):
        from envs.t1_soccerfield import TaskSampler
        assert self.cfg["task_sampler"]["sampling_strategy"] == "evaluation", "Only evaluation mode is supported"
        obs, infos = self.env.reset()
        obs = obs.to(self.device)
        privileged_obs = infos["privileged_obs"].to(self.device)
        record_time = self.cfg["viewer"]["record_interval"]

        task_sampler: TaskSampler = self.env.task_sampler
        num_tasks = task_sampler.num_tasks
        task_id2ball_pos = task_sampler.task_id2ball_pos
        env_id2task_idx = task_sampler.env_id2task_idx

        task_success_count = np.zeros(num_tasks)
        task_done_count = np.zeros(num_tasks)
        task_kick_accuracy = np.zeros(num_tasks)
        task_max_ball_vel = np.zeros(num_tasks)
        task_max_lin_vel = np.zeros(num_tasks)
        task_max_ang_vel = np.zeros(num_tasks)

        energy_cost_list = np.zeros(self.env.num_envs)  # list of power cost when robot is within 0.5 meters of the ball
        kick_phase_count = np.zeros(self.env.num_envs)

        if self.cfg["viewer"]["record_video"]:
            if self.cfg["basic"]["checkpoint"]:
                video_folder = os.path.dirname(self.cfg["basic"]["checkpoint"])
                video_folder = os.path.join(video_folder, "..", "videos")
            else:
                video_folder = "videos"
            name = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
            video_folder = os.path.join(video_folder, name)
            os.makedirs(video_folder, exist_ok=True)

        while True:
            with torch.no_grad():
                dist = self.model.act(obs, privileged_obs)
                act = dist.loc
                obs, rew, done, infos = self.env.step(act)
                obs, rew, done = obs.to(self.device), rew.to(self.device), done.to(self.device)
                privileged_obs = infos["privileged_obs"].to(self.device)
                done_env_ids = done.nonzero(as_tuple=False).flatten()

                kick_phase = (torch.norm(self.env.robot_ball_pos, dim=-1) < 1.0).detach().cpu().numpy()
                if kick_phase.any():
                    power = self.env._reward_power()
                    power = power.detach().cpu().numpy()
                    energy_cost_list[kick_phase] += power[kick_phase]
                    kick_phase_count[kick_phase] += 1

            done_env_ids = done.nonzero(as_tuple=False).flatten()
            if len(done_env_ids) > 0:
                env_task_idx = env_id2task_idx[done_env_ids]
                env_success = infos["goal_hit"][done_env_ids]
                # compute cosine similarity between ball-goal direction and the ball velocity
                ball_pos = task_id2ball_pos[env_task_idx][:, :2].cpu().numpy()
                goal_pos = np.array([[7.0, 0.0]])
                ball_goal_dir = goal_pos - ball_pos
                ball_vel = infos["ball_vel"][done_env_ids][:, :2].cpu().numpy()
                kick_accuracy = np.zeros(len(done_env_ids))
                positive_ball_vel = np.linalg.norm(ball_vel, axis=-1) > 0.01
                # get max ball vel
                max_ball_vel = infos["max_ball_vel"][done_env_ids].cpu().numpy()
                max_lin_vel = infos["max_lin_vel"][done_env_ids].cpu().numpy()
                max_ang_vel = infos["max_ang_vel"][done_env_ids].cpu().numpy()
                kick_accuracy[positive_ball_vel] = np.sum(
                    ball_goal_dir[positive_ball_vel] * ball_vel[positive_ball_vel], axis=-1) / \
                    (np.linalg.norm(ball_goal_dir[positive_ball_vel], axis=-1) * np.linalg.norm(ball_vel[positive_ball_vel], axis=-1))
                for tid, success, kick_acc, max_ball_vel, max_lin_vel, max_ang_vel in zip(env_task_idx, env_success, kick_accuracy, max_ball_vel, max_lin_vel, max_ang_vel):
                    task_success_count[tid] += success
                    task_done_count[tid] += 1
                    task_kick_accuracy[tid] += kick_acc
                    task_max_ball_vel[tid] += max_ball_vel
                    task_max_lin_vel[tid] += max_lin_vel
                    task_max_ang_vel[tid] += max_ang_vel

            if self.cfg["viewer"]["record_video"]:
                record_time -= self.env.dt
                self.interrupt = False
                signal.signal(signal.SIGINT, self.interrupt_handler)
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

                    task_success_rate = task_success_count / task_done_count
                    task_kick_accuracy = task_kick_accuracy / task_done_count
                    task_max_ball_vel = task_max_ball_vel / task_done_count
                    task_max_lin_vel = task_max_lin_vel / task_done_count
                    task_max_ang_vel = task_max_ang_vel / task_done_count

                    task_ball_center_x = task_id2ball_pos[:, 0].cpu().numpy()
                    task_ball_center_y = task_id2ball_pos[:, 1].cpu().numpy()

                    # Filter out tasks that haven't been attempted
                    valid_mask = task_done_count > 0
                    valid_x = task_ball_center_x[valid_mask]
                    valid_y = task_ball_center_y[valid_mask]
                    valid_success_rate = task_success_rate[valid_mask]
                    valid_kick_accuracy = task_kick_accuracy[valid_mask]
                    valid_max_ball_vel = task_max_ball_vel[valid_mask]
                    valid_max_lin_vel = task_max_lin_vel[valid_mask]
                    valid_max_ang_vel = task_max_ang_vel[valid_mask]

                    # plot success rate scatter plot
                    plt.figure(figsize=(4, 4.5))
                    im = plt.scatter(valid_y, valid_x, c=valid_success_rate, cmap='RdYlGn', alpha=0.9, s=100)
                    
                    # Add colorbar
                    cbar = plt.colorbar(im, orientation='horizontal', location='top')
                    cbar.set_label('Success Rate', rotation=0, labelpad=10, fontsize=PLOT_FONT_SIZE)
                    
                    # Set labels and title
                    plt.xlabel('Ball Y Position', fontsize=PLOT_FONT_SIZE)
                    plt.ylabel('Ball X Position', fontsize=PLOT_FONT_SIZE)
                    
                    # Set grid and ticks at ball center positions
                    plt.grid(True, alpha=0.1)
                    
                    # Set x and y ticks at ball center positions
                    plt.xticks(valid_y)
                    plt.yticks(valid_x)
                    
                    # Save the plot to video folder
                    heatmap_filename = os.path.join(video_folder, "success_rate_heatmap.png")
                    plt.savefig(heatmap_filename, dpi=300, bbox_inches='tight')
                    plt.close()
                    
                    print(f"Heatmap saved to: {heatmap_filename}")

                    energy_cost = energy_cost_list / kick_phase_count
                    task_energy_cost = np.zeros(num_tasks)
                    for i in range(num_tasks):
                        task_energy_cost[i] = energy_cost[env_id2task_idx.cpu().numpy() == i].mean()

                    # plot energy cost scatter plot
                    plt.figure(figsize=(4, 4.5))
                    im = plt.scatter(valid_y, valid_x, c=task_energy_cost, cmap='RdYlGn_r', alpha=0.9, s=100)
                    
                    # Add colorbar
                    cbar = plt.colorbar(im, orientation='horizontal', location='top')
                    cbar.set_label('Energy Cost (J/s)', rotation=0, labelpad=10, fontsize=PLOT_FONT_SIZE)
                    plt.grid(True, alpha=0.1)
                    plt.xticks(valid_y)
                    plt.yticks(valid_x)

                    # Set labels and title
                    plt.xlabel('Ball Y Position', fontsize=PLOT_FONT_SIZE)
                    plt.ylabel('Ball X Position', fontsize=PLOT_FONT_SIZE)

                    plt.savefig(os.path.join(video_folder, "energy_cost_heatmap.png"), dpi=300, bbox_inches='tight')
                    plt.close()

                    print(f"Energy cost heatmap saved to: {os.path.join(video_folder, 'energy_cost_heatmap.png')}")

                    # plot kick accuracy scatter plot
                    plt.figure(figsize=(4, 4.5))
                    im = plt.scatter(valid_y, valid_x, c=valid_kick_accuracy, cmap='RdYlGn', alpha=0.9, s=100)
                    cbar = plt.colorbar(im, orientation='horizontal', location='top')
                    cbar.set_label('Kick Accuracy', rotation=0, labelpad=10, fontsize=PLOT_FONT_SIZE)
                    plt.xlabel('Ball Y Position', fontsize=PLOT_FONT_SIZE)
                    plt.ylabel('Ball X Position', fontsize=PLOT_FONT_SIZE)
                    plt.grid(True, alpha=0.1)
                    plt.xticks(valid_y)
                    plt.yticks(valid_x)
                    plt.savefig(os.path.join(video_folder, "kick_accuracy_heatmap.png"), dpi=300, bbox_inches='tight')
                    plt.close()

                    print(f"Kick accuracy heatmap saved to: {os.path.join(video_folder, 'kick_accuracy_heatmap.png')}")

                    # plot max ball vel scatter plot
                    plt.figure(figsize=(4, 4.5))
                    im = plt.scatter(valid_y, valid_x, c=valid_max_ball_vel, cmap='RdYlGn', alpha=0.9, s=100)
                    cbar = plt.colorbar(im, orientation='horizontal', location='top')
                    cbar.set_label('Max Ball Vel', rotation=0, labelpad=10, fontsize=PLOT_FONT_SIZE)
                    plt.xlabel('Ball Y Position', fontsize=PLOT_FONT_SIZE)
                    plt.ylabel('Ball X Position', fontsize=PLOT_FONT_SIZE)
                    plt.grid(True, alpha=0.1)
                    plt.xticks(valid_y)
                    plt.yticks(valid_x)
                    plt.savefig(os.path.join(video_folder, "max_ball_vel_heatmap.png"), dpi=300, bbox_inches='tight')
                    plt.close()
                    print(f"Max ball vel heatmap saved to: {os.path.join(video_folder, 'max_ball_vel_heatmap.png')}")

                    break

            if self.interrupt:
                raise KeyboardInterrupt

        overall_success_rate = task_success_count.sum() / task_done_count.sum()
        overall_kick_accuracy = task_kick_accuracy.mean()
        overall_energy_cost = energy_cost_list.sum() / kick_phase_count.sum()
        overall_max_ball_vel = task_max_ball_vel.mean()
        overall_max_lin_vel = task_max_lin_vel.mean()
        overall_max_ang_vel = task_max_ang_vel.mean()
        print(f"Overall success rate: {overall_success_rate}")
        print(f"Overall kick accuracy: {overall_kick_accuracy}")
        print(f"Overall energy cost: {overall_energy_cost}")
        print(f"Overall max ball vel: {overall_max_ball_vel}")
        print(f"Overall max lin vel: {overall_max_lin_vel}")
        print(f"Overall max ang vel: {overall_max_ang_vel}")

    def play_step(self):
        obs, infos = self.env.reset()
        obs = obs.to(self.device)
        privileged_obs = infos["privileged_obs"].to(self.device)
        done = False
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
        while True:
            with torch.no_grad():
                dist = self.model.act(obs, privileged_obs)
                act = dist.loc
                obs, rew, done, infos = self.env.step(act)
                obs, rew, done = obs.to(self.device), rew.to(self.device), done.to(self.device)
                privileged_obs = infos["privileged_obs"].to(self.device)
                done = done.item()
            if self.cfg["viewer"]["record_video"]:
                record_time -= self.env.dt
                print("Remaining record time: {:.2f}".format(record_time), end="\r")
                if record_time < 0 or done:
                    record_time += self.cfg["viewer"]["record_interval"]
                    self.interrupt = False
                    signal.signal(signal.SIGINT, self.interrupt_handler)
                    with imageio.get_writer(os.path.join(video_folder, "video.mp4"), fps=int(1.0 / self.env.dt)) as self.writer:
                        for frame in self.env.camera_frames:
                            self.writer.append_data(frame)
                    self.writer.close()
                    # save the video
                    print("Video saved to {}".format(os.path.join(video_folder, "video.mp4")))

                    if self.interrupt:
                        raise KeyboardInterrupt
                    
                    break
                    signal.signal(signal.SIGINT, signal.default_int_handler)

    def _discount_cumsum(self, r, gamma):
        out = np.zeros_like(r, dtype=np.float64)
        g = 0.0
        for t in range(len(r) - 1, -1, -1):
            g = r[t] + gamma * g
            out[t] = g
        return out

    def play_reward_to_go(self):
        obs, infos = self.env.reset()
        obs = obs.to(self.device)
        privileged_obs = infos["privileged_obs"].to(self.device)
        done = False
        ball_vel_goal_rew = []
        regu_rew = []
        head_tracking_rew = []
        ball_x = []
        ball_y = []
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
        while True:
            with torch.no_grad():
                dist = self.model.act(obs, privileged_obs)
                act = dist.loc
                obs, rew, done, infos = self.env.step(act)
                obs, rew, done = obs.to(self.device), rew.to(self.device), done.to(self.device)
                privileged_obs = infos["privileged_obs"].to(self.device)
                done = done.item()
                ball_vel_goal_rew.append(infos["rew_terms"]["ball_vel_goal"].item())
                regu_rew.append(infos["multi_rew"][:, 1].item())  # the aggregation of the penalty rewards
                head_tracking_rew.append(infos["rew_terms"]["head_tracks_ball"].item())
                ball_x.append(self.env.ball_pos[:, 0].item())
                ball_y.append(self.env.ball_pos[:, 1].item())
            if self.cfg["viewer"]["record_video"]:
                record_time -= self.env.dt
                print("Remaining record time: {:.2f}".format(record_time), end="\r")
                if record_time < 0 or done:
                    record_time += self.cfg["viewer"]["record_interval"]
                    self.interrupt = False
                    signal.signal(signal.SIGINT, self.interrupt_handler)
                    with imageio.get_writer(os.path.join(video_folder, "video.mp4"), fps=int(1.0 / self.env.dt)) as self.writer:
                        for frame in self.env.camera_frames:
                            self.writer.append_data(frame)
                    self.writer.close()
                    # save the video
                    print("Video saved to {}".format(os.path.join(video_folder, "video.mp4")))

                    # compute reward to gp
                    num_steps = len(ball_vel_goal_rew)
                    ball_vel_goal_rew_to_go = np.zeros(num_steps)
                    regu_rew_to_go = np.zeros(num_steps)
                    head_tracking_rew_to_go = np.zeros(num_steps)

                    ball_vel_goal_rew = np.array(ball_vel_goal_rew).flatten()
                    regu_rew = np.array(regu_rew).flatten()
                    head_tracking_rew = np.array(head_tracking_rew).flatten()
                    gamma = 0.995

                    ball_vel_goal_rew_to_go = self._discount_cumsum(ball_vel_goal_rew, gamma)
                    regu_rew_to_go = regu_rew  # self._discount_cumsum(regu_rew, gamma)
                    head_tracking_rew_to_go = self._discount_cumsum(head_tracking_rew, gamma)

                    # line plot reward to go
                    plt.figure(figsize=(6, 4))
                    plt.plot(ball_vel_goal_rew_to_go, label="ball_vel_goal_rew_to_go")
                    plt.legend()
                    plt.savefig(os.path.join(video_folder, "ball_vel_goal_rew_to_go.png"))
                    plt.close()

                    # plot regu rew to go
                    plt.figure(figsize=(6, 4))
                    plt.plot(regu_rew_to_go, label="regu_rew_to_go")
                    plt.legend()
                    plt.savefig(os.path.join(video_folder, "regu_rew_to_go.png"))
                    plt.close()
                    
                    # plot head tracking rew to go
                    plt.figure(figsize=(6, 4))
                    plt.plot(head_tracking_rew_to_go, label="head_tracking_rew_to_go")
                    plt.legend()
                    plt.savefig(os.path.join(video_folder, "head_tracking_rew_to_go.png"))
                    plt.close()
                    print(f"Head tracking rew to go saved to: {os.path.join(video_folder, 'head_tracking_rew_to_go.png')}")

                    # plot ball x
                    plt.figure(figsize=(6, 4))
                    plt.plot(ball_x, label="ball_x")
                    plt.legend()
                    plt.savefig(os.path.join(video_folder, "ball_x.png"))
                    plt.close()

                    # plot ball y
                    plt.figure(figsize=(6, 4))
                    plt.plot(ball_y, label="ball_y")
                    plt.legend()
                    plt.savefig(os.path.join(video_folder, "ball_y.png"))
                    plt.close()

                    if self.interrupt:
                        raise KeyboardInterrupt
                    
                    break
                    signal.signal(signal.SIGINT, signal.default_int_handler)
