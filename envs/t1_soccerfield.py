import os

from torch.onnx.symbolic_opset9 import view_as

from isaacgym import gymtorch, gymapi
from isaacgym.torch_utils import (
    get_axis_params,
    to_torch,
    quat_rotate_inverse,
    quat_from_euler_xyz,
    torch_rand_float,
    get_euler_xyz,
    quat_rotate,
    quat_mul
)

assert gymtorch

import torch
from torch import Tensor

from collections import deque
import numpy as np
from .base_task import BaseTask

from utils.utils import apply_randomization, apply_perception_noise, calc_heading

FIELD_LENGTH = 14.0  # [m]
FIELD_WIDTH = 9.0  # [m]
GOAL_WIDTH = 2.6  # [m]


class TaskSampler:
    def __init__(self, cfg):
        self.cfg = cfg
        self.num_envs = cfg["env"]["num_envs"]
        self.sampling_strategy = cfg["task_sampler"]["sampling_strategy"]
        self.device = cfg["basic"]["sim_device"]

        assert self.sampling_strategy in [
            "uniform_ball_pos",  # sample ball pos uniformly in predefined ball pos region
            "around_robot",  # sample ball pos in some region around robot
            "evaluation",  # set robot around ball
        ]

        if self.sampling_strategy == "uniform_ball_pos":
            # sample the center of the ball pos region
            self.ball_pos_center = torch.zeros(self.num_envs, 3, device=self.device)
            # spans front half field
            self.ball_pos_center[:, 0] = torch.rand(self.num_envs, device=self.device) * FIELD_LENGTH * 0.45
            self.ball_pos_center[:, 1] = (torch.rand(self.num_envs, device=self.device) * 2.0 - 1.0) * FIELD_WIDTH * 0.45
        elif self.sampling_strategy == "evaluation":
            # 2D meshgrid with an interval of 1m
            ball_pos_center_x = torch.tensor(self.cfg["task_sampler"]["evaluation_ball_pos_center_x"], device=self.device)
            ball_pos_center_y = torch.tensor(self.cfg["task_sampler"]["evaluation_ball_pos_center_y"], device=self.device)
            self.ball_pos_center_x, self.ball_pos_center_y = torch.meshgrid(ball_pos_center_x, ball_pos_center_y, indexing="ij")
            self.task_id2ball_pos = torch.stack([
                self.ball_pos_center_x.flatten(),
                self.ball_pos_center_y.flatten(),
                torch.zeros_like(self.ball_pos_center_x.flatten())
            ], dim=-1)
            # repeat by num_repeats
            self.num_tasks = self.task_id2ball_pos.shape[0]
            self.ball_pos_center = self.task_id2ball_pos.repeat(self.cfg["task_sampler"]["num_repeats"], 1)
            self.env_id2task_idx = torch.arange(self.num_tasks, device=self.device).repeat(self.cfg["task_sampler"]["num_repeats"])
            assert self.ball_pos_center.shape[0] == self.num_envs, f"{self.ball_pos_center.shape[0]} != {self.num_envs}"

    def get_ball_pos_center(self, env_ids):
        if self.sampling_strategy == "uniform_ball_pos":
            return self.ball_pos_center[env_ids].clone()
        elif self.sampling_strategy == "around_robot":
            return torch.zeros(len(env_ids), 3, device=self.device)
        elif self.sampling_strategy == "evaluation":
            return self.ball_pos_center[env_ids].clone()
            
    def sample_task(self, env_ids, root_state: Tensor, env_origins: Tensor):
        """ Takes in env_ids (B,) and root_states (B, 13) and returns the new
        ball_states (B, 13) and root_states (B, 13)
        """
        if self.sampling_strategy == "uniform_ball_pos":
            ball_pos = self.ball_pos_center[env_ids].clone()
            ball_pos[:, :2] += env_origins[:, :2]
            ball_pos[:, 2] = 0.2

            # circle around the center
            ball_range = apply_randomization(
                torch.zeros(len(env_ids), dtype=torch.float, device=self.device),
                self.cfg["task_sampler"].get("init_ball_r"),
            )
            ball_angle = apply_randomization(
                torch.zeros(len(env_ids), dtype=torch.float, device=self.device),
                self.cfg["task_sampler"].get("init_ball_angle"),
            )
            ball_pos[:, 0] += ball_range * torch.cos(ball_angle)
            ball_pos[:, 1] += ball_range * torch.sin(ball_angle)

        elif self.sampling_strategy == "around_robot":
            ball_pos = root_state[:, :3].clone()
            ball_pos[:, 2] = 0.2
            # circle around the robot
            ball_range = apply_randomization(
                torch.zeros(len(env_ids), dtype=torch.float, device=self.device),
                self.cfg["task_sampler"].get("init_ball_r"),
            )
            ball_angle = apply_randomization(
                torch.zeros(len(env_ids), dtype=torch.float, device=self.device),
                self.cfg["task_sampler"].get("init_ball_angle"),
            )
            ball_pos[:, 0] += ball_range * torch.cos(ball_angle)
            ball_pos[:, 1] += ball_range * torch.sin(ball_angle)

        elif self.sampling_strategy == "evaluation":
            ball_pos = self.ball_pos_center[env_ids].clone()
            ball_pos[:, :2] += env_origins[:, :2]
            ball_pos[:, 2] = 0.2
            # circle around the center
            robot_range = apply_randomization(
                torch.zeros(len(env_ids), dtype=torch.float, device=self.device),
                self.cfg["task_sampler"].get("init_ball_r"),
            )
            robot_angle = apply_randomization(
                torch.zeros(len(env_ids), dtype=torch.float, device=self.device),
                self.cfg["task_sampler"].get("init_ball_angle"),
            )
            root_state[:, :2] = ball_pos[:, :2].clone()
            root_state[:, 0] += robot_range * torch.cos(robot_angle)
            root_state[:, 1] += robot_range * torch.sin(robot_angle)
            # randomize yaw
            quat_offset = quat_from_euler_xyz(
                torch.zeros(len(env_ids), dtype=torch.float, device=self.device),
                torch.zeros(len(env_ids), dtype=torch.float, device=self.device),
                torch.rand(len(env_ids), device=self.device) * (2 * torch.pi)
            )
            root_state[:, 3:7] = quat_mul(root_state[:, 3:7], quat_offset)

        return ball_pos, root_state


class T1SoccerField(BaseTask):
    """
    Environment with observation stack as history of previous observations. Used to RMA/ROA training 
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        self._create_envs()
        self.gym.prepare_sim(self.sim)
        self._init_buffers()
        self._prepare_reward_function()
        obs, infos = self.reset()
        self.step(self.last_actions)
        obs, infos = self.reset()

    def _create_envs(self):
        self.num_envs = self.cfg["env"]["num_envs"]

        # load robot asset
        asset_cfg = self.cfg["asset"]
        asset_root = os.path.dirname(asset_cfg["file"])
        asset_file = os.path.basename(asset_cfg["file"])

        asset_options = gymapi.AssetOptions()
        asset_options.default_dof_drive_mode = asset_cfg["default_dof_drive_mode"]
        asset_options.collapse_fixed_joints = asset_cfg["collapse_fixed_joints"]
        asset_options.replace_cylinder_with_capsule = asset_cfg["replace_cylinder_with_capsule"]
        asset_options.flip_visual_attachments = asset_cfg["flip_visual_attachments"]
        asset_options.fix_base_link = asset_cfg["fix_base_link"]
        asset_options.density = asset_cfg["density"]
        asset_options.angular_damping = asset_cfg["angular_damping"]
        asset_options.linear_damping = asset_cfg["linear_damping"]
        asset_options.max_angular_velocity = asset_cfg["max_angular_velocity"]
        asset_options.max_linear_velocity = asset_cfg["max_linear_velocity"]
        asset_options.armature = asset_cfg["armature"]
        asset_options.thickness = asset_cfg["thickness"]
        asset_options.disable_gravity = asset_cfg["disable_gravity"]

        # load ball asset
        ball_asset_options = gymapi.AssetOptions()
        ball_asset_options.density = 80
        ball_asset = self.gym.create_sphere(self.sim, radius=0.1, options=ball_asset_options)
        # load goal asset
        goal_asset_options = gymapi.AssetOptions()
        goal_asset_options.fix_base_link = True
        soccer_field_asset_root = os.path.join(asset_root, "..", "soccer")
        goal_asset = self.gym.load_asset(self.sim, soccer_field_asset_root, "goal.urdf", goal_asset_options)

        robot_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)
        self.num_dofs = self.gym.get_asset_dof_count(robot_asset)
        self.num_bodies = self.gym.get_asset_rigid_body_count(robot_asset)
        self.dof_names = self.gym.get_asset_dof_names(robot_asset)

        # Validate head joints exist and store indices
        head_joints = ["AAHead_yaw", "Head_pitch"]
        for joint_name in head_joints:
            if joint_name not in self.dof_names:
                raise ValueError(f"Expected head joint '{joint_name}' not found in DOF names: {self.dof_names}")

        # Store head joint indices for proper indexing
        self.head_yaw_idx = self.dof_names.index("AAHead_yaw")
        self.head_pitch_idx = self.dof_names.index("Head_pitch")

        dof_props_asset = self.gym.get_asset_dof_properties(robot_asset)
        self.dof_pos_limits = torch.zeros(self.num_dofs, 2, dtype=torch.float, device=self.device)
        self.dof_vel_limits = torch.zeros(self.num_dofs, dtype=torch.float, device=self.device)
        self.torque_limits = torch.zeros(self.num_dofs, dtype=torch.float, device=self.device)
        for i in range(self.num_dofs):
            self.dof_pos_limits[i, 0] = dof_props_asset["lower"][i].item()
            self.dof_pos_limits[i, 1] = dof_props_asset["upper"][i].item()
            self.dof_vel_limits[i] = dof_props_asset["velocity"][i].item()
            self.torque_limits[i] = dof_props_asset["effort"][i].item()

        self.dof_stiffness = torch.zeros(self.num_envs, self.num_dofs, dtype=torch.float, device=self.device)
        self.dof_damping = torch.zeros(self.num_envs, self.num_dofs, dtype=torch.float, device=self.device)
        self.dof_friction = torch.zeros(self.num_envs, self.num_dofs, dtype=torch.float, device=self.device)
        for i in range(self.num_dofs):
            found = False
            for name in self.cfg["control"]["stiffness"].keys():
                if name in self.dof_names[i]:
                    self.dof_stiffness[:, i] = self.cfg["control"]["stiffness"][name]
                    self.dof_damping[:, i] = self.cfg["control"]["damping"][name]
                    found = True
            if not found:
                raise ValueError(f"PD gain of joint {self.dof_names[i]} were not defined")
        self.dof_stiffness = apply_randomization(self.dof_stiffness, self.cfg["randomization"].get("dof_stiffness"))
        self.dof_damping = apply_randomization(self.dof_damping, self.cfg["randomization"].get("dof_damping"))
        self.dof_friction = apply_randomization(self.dof_friction, self.cfg["randomization"].get("dof_friction"))

        body_names = self.gym.get_asset_rigid_body_names(robot_asset)
        penalized_contact_names = []
        for name in self.cfg["rewards"]["penalize_contacts_on"]:
            penalized_contact_names.extend([s for s in body_names if name in s])
        termination_contact_names = []
        for name in self.cfg["rewards"]["terminate_contacts_on"]:
            termination_contact_names.extend([s for s in body_names if name in s])
        self.base_indice = self.gym.find_asset_rigid_body_index(robot_asset, asset_cfg["base_name"])
        self.ball_indice = self.base_indice + self.num_bodies  # ball is added as a rigid body after the robot
        self.goal_indice = self.ball_indice + 1  # goal is added as a rigid body after the ball

        # Find head link index
        # Ensure 'head_name' is defined in asset_cfg in your YAML (e.g., "H2")
        self.head_link_name = asset_cfg["head_name"]
        self.head_link_indice = self.gym.find_asset_rigid_body_index(robot_asset, self.head_link_name)
        if self.head_link_indice == -1:
            raise ValueError(f"Head link named '{self.head_link_name}' as specified in asset_cfg['head_name'] not found in URDF. Please check your config and the URDF file.")

        # prepare penalized and termination contact indices
        self.penalized_contact_indices = torch.zeros(len(penalized_contact_names), dtype=torch.long, device=self.device)
        for i in range(len(penalized_contact_names)):
            self.penalized_contact_indices[i] = self.gym.find_asset_rigid_body_index(robot_asset, penalized_contact_names[i])
        self.termination_contact_indices = torch.zeros(len(termination_contact_names), dtype=torch.long, device=self.device)
        for i in range(len(termination_contact_names)):
            self.termination_contact_indices[i] = self.gym.find_asset_rigid_body_index(robot_asset, termination_contact_names[i])

        rbs_list = self.gym.get_asset_rigid_body_shape_indices(robot_asset)
        self.feet_indices = torch.zeros(len(asset_cfg["foot_names"]), dtype=torch.long, device=self.device)
        self.foot_shape_indices = []
        for i in range(len(asset_cfg["foot_names"])):
            indices = self.gym.find_asset_rigid_body_index(robot_asset, asset_cfg["foot_names"][i])
            self.feet_indices[i] = indices
            self.foot_shape_indices += list(range(rbs_list[indices].start, rbs_list[indices].start + rbs_list[indices].count))

        base_init_state_list = (
            self.cfg["init_state"]["pos"] + self.cfg["init_state"]["rot"] + self.cfg["init_state"]["lin_vel"] + self.cfg["init_state"]["ang_vel"]
        )
        self.base_init_state = to_torch(base_init_state_list, device=self.device)
        ball_init_state_list = (
            self.cfg["init_state"]["ball_pos"] + [0, 0, 0, 1] + self.cfg["init_state"]["ball_lin_vel"] + [0, 0, 0]
        )
        self.ball_init_state = to_torch(ball_init_state_list, device=self.device)
        start_pose = gymapi.Transform()
        start_pose.p = gymapi.Vec3(*self.base_init_state[:3])

        self._get_env_origins()
        env_lower = gymapi.Vec3(0.0, 0.0, 0.0)
        env_upper = gymapi.Vec3(0.0, 0.0, 0.0)
        self.envs = []
        self.actor_handles = []
        self.ball_handles = []
        self.goal_handles = []
        self.ball_mass = torch.zeros(self.num_envs, 1, dtype=torch.float, device=self.device)
        self.ball_friction = torch.zeros(self.num_envs, 1, dtype=torch.float, device=self.device)
        self.base_mass_scaled = torch.zeros(self.num_envs, 4, dtype=torch.float, device=self.device)
        for i in range(self.num_envs):
            env_handle = self.gym.create_env(self.sim, env_lower, env_upper, int(np.sqrt(self.num_envs)))
            pos = self.env_origins[i].clone()
            start_pose.p = gymapi.Vec3(*pos)
            ball_start_pose = gymapi.Transform()
            ball_start_pose.p = gymapi.Vec3(pos[0] + 0.2, pos[1] + 0.2, 0.2)  # place the ball slightly above the ground and infront of the robot
            goal_start_pose = gymapi.Transform()
            goal_start_pose.p = gymapi.Vec3(pos[0] + 0.5 * FIELD_LENGTH, pos[1], 0.0)  # place the goal at the edge of the field

            actor_handle = self.gym.create_actor(env_handle, robot_asset, start_pose, asset_cfg["name"], i, asset_cfg["self_collisions"], 0)
            body_props = self.gym.get_actor_rigid_body_properties(env_handle, actor_handle)
            body_props = self._process_rigid_body_props(body_props, i)
            self.gym.set_actor_rigid_body_properties(env_handle, actor_handle, body_props, recomputeInertia=True)
            shape_props = self.gym.get_actor_rigid_shape_properties(env_handle, actor_handle)
            shape_props = self._process_rigid_shape_props(shape_props)
            self.gym.set_actor_rigid_shape_properties(env_handle, actor_handle, shape_props)
            self.gym.enable_actor_dof_force_sensors(env_handle, actor_handle)

            ball_handle = self.gym.create_actor(env_handle, ball_asset, ball_start_pose, "ball", i, False, 0)   
            goal_handle = self.gym.create_actor(env_handle, goal_asset, goal_start_pose, "goal", i, False, 0)
            
            #randomize ball rigid body properties
            b_props = self.gym.get_actor_rigid_body_properties(env_handle, ball_handle)
            ball_mass_cfg = self.cfg["randomization"].get("ball_mass")
            if ball_mass_cfg is not None:
                b_props[0].mass = apply_randomization(0.0, ball_mass_cfg)
            self.gym.set_actor_rigid_body_properties(env_handle, ball_handle, b_props, recomputeInertia=True) #inverse mass calc done through recomputeInertia

            s_props = self.gym.get_actor_rigid_shape_properties(env_handle, ball_handle)
            ball_friction_cfg = self.cfg["randomization"].get("ball_friction")
            if ball_friction_cfg is not None:
                s_props[0].friction = apply_randomization(0.0, ball_friction_cfg)
            self.gym.set_actor_rigid_shape_properties(env_handle, ball_handle, s_props)
            
            self.ball_mass[i, 0] = float(b_props[0].mass)
            self.ball_friction[i, 0] = float(s_props[0].friction)

            self.envs.append(env_handle)
            self.actor_handles.append(actor_handle)
            self.ball_handles.append(ball_handle)
            self.goal_handles.append(goal_handle)

    def _process_rigid_body_props(self, props, i):
        for j in range(self.num_bodies):
            if j == self.base_indice:
                props[j].com.x, self.base_mass_scaled[i, 0] = apply_randomization(
                    props[j].com.x, self.cfg["randomization"].get("base_com"), return_noise=True
                )
                props[j].com.y, self.base_mass_scaled[i, 1] = apply_randomization(
                    props[j].com.y, self.cfg["randomization"].get("base_com"), return_noise=True
                )
                props[j].com.z, self.base_mass_scaled[i, 2] = apply_randomization(
                    props[j].com.z, self.cfg["randomization"].get("base_com"), return_noise=True
                )
                props[j].mass, self.base_mass_scaled[i, 3] = apply_randomization(
                    props[j].mass, self.cfg["randomization"].get("base_mass"), return_noise=True
                )
            else:
                props[j].com.x = apply_randomization(props[j].com.x, self.cfg["randomization"].get("other_com"))
                props[j].com.y = apply_randomization(props[j].com.y, self.cfg["randomization"].get("other_com"))
                props[j].com.z = apply_randomization(props[j].com.z, self.cfg["randomization"].get("other_com"))
                props[j].mass = apply_randomization(props[j].mass, self.cfg["randomization"].get("other_mass"))
            props[j].invMass = 1.0 / props[j].mass
        return props

    def _process_rigid_shape_props(self, props):
        for i in self.foot_shape_indices:
            props[i].friction = apply_randomization(0.0, self.cfg["randomization"].get("friction"))
            props[i].compliance = apply_randomization(0.0, self.cfg["randomization"].get("compliance"))
            props[i].restitution = apply_randomization(0.0, self.cfg["randomization"].get("restitution"))
        return props

    def _get_env_origins(self):
        self.env_origins = torch.zeros(self.num_envs, 3, device=self.device)
        if self.cfg["terrain"]["type"] == "plane":
            num_cols = np.floor(np.sqrt(self.num_envs))
            num_rows = np.ceil(self.num_envs / num_cols)
            xx, yy = torch.meshgrid(torch.arange(num_rows), torch.arange(num_cols), indexing="ij")
            spacing = self.cfg["env"]["env_spacing"]
            self.env_origins[:, 0] = spacing * xx.flatten()[: self.num_envs]
            self.env_origins[:, 1] = spacing * yy.flatten()[: self.num_envs]
            self.env_origins[:, 2] = 0.0
        else:
            num_cols = max(1.0, np.floor(np.sqrt(self.num_envs * self.terrain.env_length / self.terrain.env_width)))
            num_rows = np.ceil(self.num_envs / num_cols)
            xx, yy = torch.meshgrid(torch.arange(num_rows), torch.arange(num_cols), indexing="ij")
            self.env_origins[:, 0] = self.terrain.env_width / (num_rows + 1) * (xx.flatten()[: self.num_envs] + 1)
            self.env_origins[:, 1] = self.terrain.env_length / (num_cols + 1) * (yy.flatten()[: self.num_envs] + 1)
            self.env_origins[:, 2] = self.terrain.terrain_heights(self.env_origins)

    def _init_buffers(self):
        self.num_prop = self.cfg["env"]["num_proprioceptive"]
        self.hist_len = self.cfg["env"]["hist_len"]
        self.num_actions = self.cfg["env"]["num_actions"]
        self.num_privileged_obs = self.cfg["env"]["num_privileged_obs"]
        self.dt = self.cfg["control"]["decimation"] * self.cfg["sim"]["dt"]

        self.obs_buf = torch.zeros(self.num_envs, self.hist_len, self.num_prop, dtype=torch.float, device=self.device)
        self.privileged_obs_buf = torch.zeros(self.num_envs, self.num_privileged_obs, dtype=torch.float, device=self.device)
        self.rew_buf = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.reset_buf = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self.episode_length_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.time_out_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.extras = {}
        self.extras["rew_terms"] = {}
        self.extras["goal_hit"] = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.extras["max_ball_vel"] = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.extras["max_lin_vel"] = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.extras["max_ang_vel"] = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)

        # get gym state tensors
        actor_root_state = self.gym.acquire_actor_root_state_tensor(self.sim)
        dof_state_tensor = self.gym.acquire_dof_state_tensor(self.sim)
        net_contact_forces = self.gym.acquire_net_contact_force_tensor(self.sim)
        body_state = self.gym.acquire_rigid_body_state_tensor(self.sim)

        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_dof_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)

        # create some wrapper tensors for different slices
        # robot wrapper tensors
        self.root_states_all = gymtorch.wrap_tensor(actor_root_state).view(self.num_envs, -1, 13)
        self.root_states = self.root_states_all[:, 0, :]
        self.robot_init_state = self.root_states.clone()
        self.dof_state = gymtorch.wrap_tensor(dof_state_tensor)
        self.dof_pos = self.dof_state.view(self.num_envs, self.num_dofs, 2)[..., 0]
        self.dof_vel = self.dof_state.view(self.num_envs, self.num_dofs, 2)[..., 1]
        self.contact_forces = gymtorch.wrap_tensor(net_contact_forces).view(self.num_envs, -1, 3)[:, :self.num_bodies, :]  # shape: num_envs, num_bodies, xyz axis
        self.body_states = gymtorch.wrap_tensor(body_state).view(self.num_envs, -1, 13)[:, :self.num_bodies, :]  # shape: num_envs, num_bodies, 13 (xyz pos, quat, xyz vel, ang vel)
        self.base_pos = self.root_states[:, 0:3]
        self.base_quat = self.root_states[:, 3:7]
        self.feet_pos = self.body_states[:, self.feet_indices, 0:3]
        self.feet_quat = self.body_states[:, self.feet_indices, 3:7]

        # ball wrapper tensors
        self.ball_states = self.root_states_all[:, 1, :]
        self.ball_contact_forces = gymtorch.wrap_tensor(net_contact_forces).view(self.num_envs, -1, 3)[:, self.ball_indice, :]  # shape: num_envs, 1, 3
        self.ball_pos = self.ball_states[:, 0:3]
        self.ball_quat = self.ball_states[:, 3:7]
        self.ball_lin_vel = self.ball_states[:, 7:10]
        self.ball_ang_vel = self.ball_states[:, 10:13]

        #Initialize FOV from config (rectangular)
        camera_cfg = self.cfg.get("camera", {})
        fov_h_deg = camera_cfg.get("fov_horizontal", 110.0)
        fov_v_deg = camera_cfg.get("fov_vertical", 70.0)
        self.fov_half_angle_h = fov_h_deg * torch.pi / 180.0 / 2.0
        self.fov_half_angle_v = fov_v_deg * torch.pi / 180.0 / 2.0
    
        # goal wrapper tensors
        self.goal_states = self.root_states_all[:, 2, :]
        self.goal_pos = self.goal_states[:, 0:3]

        # Head wrapper tensors
        self.head_pos = self.body_states[:, self.head_link_indice, 0:3]
        self.head_quat = self.body_states[:, self.head_link_indice, 3:7]

        # initialize some data used later on
        self.common_step_counter = 0
        self.gravity_vec = to_torch(get_axis_params(-1.0, self.up_axis_idx), device=self.device).repeat((self.num_envs, 1))
        self.actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device)
        self.last_actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device)
        self.last_dof_vel = torch.zeros_like(self.dof_vel)
        self.last_root_vel = torch.zeros_like(self.root_states[:, 7:13])
        self.last_dof_targets = torch.zeros(self.num_envs, self.num_dofs, dtype=torch.float, device=self.device)
        self.delay_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.torques = torch.zeros(self.num_envs, self.num_dofs, dtype=torch.float, device=self.device)
        self.commands = torch.zeros(self.num_envs, self.cfg["commands"]["num_commands"], dtype=torch.float, device=self.device)
        self.cmd_resample_time = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.gait_frequency = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.gait_process = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.base_lin_vel = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.base_ang_vel = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        self.projected_gravity = quat_rotate_inverse(self.base_quat, self.gravity_vec)
        self.filtered_lin_vel = self.base_lin_vel.clone()
        self.filtered_ang_vel = self.base_ang_vel.clone()
        self.curriculum_prob = torch.zeros(
            1 + 2 * self.cfg["commands"]["lin_vel_levels"],
            1 + 2 * self.cfg["commands"]["ang_vel_levels"],
            dtype=torch.float,
            device=self.device,
        )
        self.curriculum_prob[self.cfg["commands"]["lin_vel_levels"], self.cfg["commands"]["ang_vel_levels"]] = 1.0
        self.env_curriculum_level = torch.zeros(self.num_envs, 2, dtype=torch.long, device=self.device)
        self.mean_lin_vel_level = 0.0
        self.mean_ang_vel_level = 0.0
        self.max_lin_vel_level = 0.0
        self.max_ang_vel_level = 0.0
        self.pushing_forces = torch.zeros(self.num_envs, self.num_bodies + 2, 3, dtype=torch.float, device=self.device)
        self.pushing_torques = torch.zeros(self.num_envs, self.num_bodies + 2, 3, dtype=torch.float, device=self.device)
        self.feet_roll = torch.zeros(self.num_envs, len(self.feet_indices), dtype=torch.float, device=self.device)
        self.feet_yaw = torch.zeros(self.num_envs, len(self.feet_indices), dtype=torch.float, device=self.device)
        self.last_feet_pos = torch.zeros_like(self.feet_pos)
        self.feet_contact = torch.zeros(self.num_envs, len(self.feet_indices), dtype=torch.bool, device=self.device)
        self.dof_pos_ref = torch.zeros(self.num_envs, self.num_dofs, dtype=torch.float, device=self.device)
        self.default_dof_pos = torch.zeros(1, self.num_dofs, dtype=torch.float, device=self.device)
        for i in range(self.num_dofs):
            found = False
            for name in self.cfg["init_state"]["default_joint_angles"].keys():
                if name in self.dof_names[i]:
                    self.default_dof_pos[:, i] = self.cfg["init_state"]["default_joint_angles"][name]
                    found = True
            if not found:
                self.default_dof_pos[:, i] = self.cfg["init_state"]["default_joint_angles"]["default"]

        # kick specific states
        self.robot_ball_pos = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device)  # ball's position in robot's frame
        self.robot_ball_vel = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device)  # ball velocity in robot frame
        self.robot_goal_pos = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device)  # goal's position in robot's frame
        self.head_forward_vec_local = to_torch([1.0, 0.0, 0.0], device=self.device).unsqueeze(0).repeat(self.num_envs, 1) # Assuming X is forward for the head
        
        self.perception_update_interval = self.cfg["env"]["perception_update_interval"]
        self.next_ball_pos_update_step = torch.ones(self.num_envs, dtype=torch.long, device=self.device) * self.perception_update_interval
        self.next_goal_pos_update_step = torch.ones(self.num_envs, dtype=torch.long, device=self.device) * self.perception_update_interval

        # prepare task sampler
        self.task_sampler = TaskSampler(self.cfg)  # tasks represented by ball and robot positions resampled at reset or ball out of bounds

    def _prepare_reward_function(self):
        """Prepares a list of reward functions, whcih will be called to compute the total reward.
        Looks for self._reward_<REWARD_NAME>, where <REWARD_NAME> are names of all non zero reward scales in the cfg.
        """
        # remove zero scales + multiply non-zero ones by dt
        self.reward_scales = self.cfg["rewards"]["scales"].copy()
        for key in list(self.reward_scales.keys()):
            scale = self.reward_scales[key]
            if scale == 0:
                self.reward_scales.pop(key)
            else:
                self.reward_scales[key] *= self.dt

        self.penalty_reward_scales = self.cfg["rewards"]["penalty_scales"].copy()
        for key in list(self.penalty_reward_scales.keys()):
            scale = self.penalty_reward_scales[key]
            if scale == 0:
                self.penalty_reward_scales.pop(key)
            else:
                self.penalty_reward_scales[key] *= self.dt

        # prepare list of functions
        self.reward_functions = []
        self.reward_names = []
        for name, scale in self.reward_scales.items():
            self.reward_names.append(name)
            name = "_reward_" + name
            self.reward_functions.append(getattr(self, name))

        self.penalty_reward_functions = []
        self.penalty_reward_names = []
        for name, scale in self.penalty_reward_scales.items():
            self.penalty_reward_names.append(name)
            name = "_reward_" + name
            self.penalty_reward_functions.append(getattr(self, name))
        self.penalty_schedule = self.cfg["rewards"]["penalty_schedule"]

    def reset(self):
        """Reset all robots"""
        self._reset_idx(torch.arange(self.num_envs, device=self.device))
        self._resample_commands()
        self._compute_observations()

        # initialize the ball and goal pos update steps
        self.next_ball_pos_update_step = torch.randint(0, self.perception_update_interval, (self.num_envs,), device=self.device) + 1
        self.next_goal_pos_update_step = torch.randint(0, self.perception_update_interval, (self.num_envs,), device=self.device) + 1
        # clear the observation history
        self.obs_buf = torch.zeros(self.num_envs, self.hist_len, self.num_prop, dtype=torch.float, device=self.device)

        return self.obs_buf, self.extras

    def _reset_idx(self, env_ids):
        if len(env_ids) == 0:
            return

        self._update_curriculum(env_ids)
        self._reset_dofs(env_ids)
        self._reset_root_states(env_ids)

        self.last_dof_targets[env_ids] = self.dof_pos[env_ids]
        self.last_root_vel[env_ids] = self.root_states[env_ids, 7:13]
        self.episode_length_buf[env_ids] = 0
        self.filtered_lin_vel[env_ids] = 0.0
        self.filtered_ang_vel[env_ids] = 0.0
        self.cmd_resample_time[env_ids] = 0

        self.delay_steps[env_ids] = torch.randint(0, self.cfg["control"]["decimation"], (len(env_ids),), device=self.device)
        self.extras["time_outs"] = self.time_out_buf

    def _reset_dofs(self, env_ids):
        self.dof_pos[env_ids] = apply_randomization(self.default_dof_pos, self.cfg["randomization"].get("init_dof_pos"))
        self.dof_vel[env_ids] = 0.0
        env_ids_int32 = env_ids.to(dtype=torch.int32) * 3  # two actors: robot and ball
        self.gym.set_dof_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self.dof_state), gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32)
        )

    def _reset_root_states(self, env_ids):
        # robot root states
        self.root_states[env_ids] = self.base_init_state
        # self.root_states[env_ids, 0] += torch.rand(len(env_ids), device=self.device) * FIELD_LENGTH * 0.35
        # self.root_states[env_ids, 1] += (torch.rand(len(env_ids), device=self.device) * 2.0 - 1.0) * FIELD_WIDTH * 0.35
        self.root_states[env_ids, :2] = self.task_sampler.get_ball_pos_center(env_ids)[:, :2]
        self.root_states[env_ids, :2] += self.env_origins[env_ids, :2]
        self.root_states[env_ids, 2] += self.terrain.terrain_heights(self.root_states[env_ids, :2])
        self.root_states[env_ids, 3:7] = quat_from_euler_xyz(
            torch.zeros(len(env_ids), dtype=torch.float, device=self.device),
            torch.zeros(len(env_ids), dtype=torch.float, device=self.device),
            torch.rand(len(env_ids), device=self.device) * (2 * torch.pi)
        )
        self.root_states[env_ids, 7:9] = apply_randomization(
            torch.zeros(len(env_ids), 2, dtype=torch.float, device=self.device),
            self.cfg["randomization"].get("init_base_lin_vel_xy"),
        )
        self.robot_init_state[env_ids] = self.root_states[env_ids].clone()

        # sample ball pos
        self.ball_states[env_ids, :3], self.root_states[env_ids, :] = \
            self.task_sampler.sample_task(env_ids, self.root_states[env_ids], self.env_origins[env_ids])
        # set ball velocity
        self.ball_states[env_ids, 7:] = 0.0
        self.ball_states[env_ids, 7:9] = apply_randomization(
            torch.zeros(len(env_ids), 2, dtype=torch.float, device=self.device),
            self.cfg["randomization"].get("init_ball_lin_vel_xy"),
        )
        self.gym.set_actor_root_state_tensor(self.sim, gymtorch.unwrap_tensor(self.root_states_all))

    def _reset_ball(self, env_ids):
        # sample ball pos
        self.ball_states[env_ids, :3], self.root_states[env_ids, :] = \
            self.task_sampler.sample_task(env_ids, self.root_states[env_ids], self.env_origins[env_ids])
        # set ball velocity
        self.ball_states[env_ids, 7:] = 0.0
        self.ball_states[env_ids, 7:9] = apply_randomization(
            torch.zeros(len(env_ids), 2, dtype=torch.float, device=self.device),
            self.cfg["randomization"].get("init_ball_lin_vel_xy"),
        )
        self.gym.set_actor_root_state_tensor(self.sim, gymtorch.unwrap_tensor(self.root_states_all))

    def _teleport_robot(self):
        if self.terrain.type == "plane":
            return
        out_x_min = self.root_states[:, 0] < -0.75 * self.terrain.border_size
        out_x_max = self.root_states[:, 0] > self.terrain.env_width + 0.75 * self.terrain.border_size
        out_y_min = self.root_states[:, 1] < -0.75 * self.terrain.border_size
        out_y_max = self.root_states[:, 1] > self.terrain.env_length + 0.75 * self.terrain.border_size
        self.root_states[out_x_min, 0] += self.terrain.env_width + self.terrain.border_size
        self.root_states[out_x_max, 0] -= self.terrain.env_width + self.terrain.border_size
        self.root_states[out_y_min, 1] += self.terrain.env_length + self.terrain.border_size
        self.root_states[out_y_max, 1] -= self.terrain.env_length + self.terrain.border_size
        self.body_states[out_x_min, :, 0] += self.terrain.env_width + self.terrain.border_size
        self.body_states[out_x_max, :, 0] -= self.terrain.env_width + self.terrain.border_size
        self.body_states[out_y_min, :, 1] += self.terrain.env_length + self.terrain.border_size
        self.body_states[out_y_max, :, 1] -= self.terrain.env_length + self.terrain.border_size
        if out_x_min.any() or out_x_max.any() or out_y_min.any() or out_y_max.any():
            self.gym.set_actor_root_state_tensor(self.sim, gymtorch.unwrap_tensor(self.root_states_all))
            self._refresh_feet_state()

    def _resample_commands(self):
        env_ids = (self.episode_length_buf == self.cmd_resample_time).nonzero(as_tuple=False).flatten()
        if len(env_ids) == 0:
            return
        if self.cfg["commands"]["curriculum"]:
            self._resample_curriculum_commands(env_ids)
        else:
            self.commands[env_ids, 0] = torch_rand_float(
                self.cfg["commands"]["lin_vel_x"][0], self.cfg["commands"]["lin_vel_x"][1], (len(env_ids), 1), device=self.device
            ).squeeze(1)
            self.commands[env_ids, 1] = torch_rand_float(
                self.cfg["commands"]["lin_vel_y"][0], self.cfg["commands"]["lin_vel_y"][1], (len(env_ids), 1), device=self.device
            ).squeeze(1)
            self.commands[env_ids, 2] = torch_rand_float(
                self.cfg["commands"]["ang_vel_yaw"][0], self.cfg["commands"]["ang_vel_yaw"][1], (len(env_ids), 1), device=self.device
            ).squeeze(1)
        self.gait_frequency[env_ids] = torch_rand_float(
            self.cfg["commands"]["gait_frequency"][0], self.cfg["commands"]["gait_frequency"][1], (len(env_ids), 1), device=self.device
        ).squeeze(1)
        still_envs = env_ids[torch.randperm(len(env_ids))[: int(self.cfg["commands"]["still_proportion"] * len(env_ids))]]
        self.commands[still_envs, :] = 0.0
        self.gait_frequency[still_envs] = 0.0
        self.cmd_resample_time[env_ids] += torch.randint(
            int(self.cfg["commands"]["resampling_time_s"][0] / self.dt),
            int(self.cfg["commands"]["resampling_time_s"][1] / self.dt),
            (len(env_ids),),
            device=self.device,
        )

    def _update_curriculum(self, env_ids):
        if not self.cfg["commands"]["curriculum"]:
            return
        success = self.episode_length_buf[env_ids] > np.ceil(self.cfg["rewards"]["episode_length_s"] / self.dt) * (
            1 - self.cfg["commands"]["episode_length_toler"]
        )
        success &= torch.abs(self.filtered_lin_vel[env_ids, 0] - self.commands[env_ids, 0]) < self.cfg["commands"]["lin_vel_x_toler"]
        success &= torch.abs(self.filtered_lin_vel[env_ids, 1] - self.commands[env_ids, 1]) < self.cfg["commands"]["lin_vel_y_toler"]
        success &= torch.abs(self.filtered_ang_vel[env_ids, 2] - self.commands[env_ids, 2]) < self.cfg["commands"]["ang_vel_yaw_toler"]
        for i in range(len(env_ids)):
            if success[i]:
                x = self.env_curriculum_level[env_ids[i], 0] + self.cfg["commands"]["lin_vel_levels"]
                y = self.env_curriculum_level[env_ids[i], 1] + self.cfg["commands"]["ang_vel_levels"]
                self.curriculum_prob[x, y] += self.cfg["commands"]["update_rate"]
                if x > 0:
                    self.curriculum_prob[x - 1, y] += self.cfg["commands"]["update_rate"]
                if x < self.curriculum_prob.shape[0] - 1:
                    self.curriculum_prob[x + 1, y] += self.cfg["commands"]["update_rate"]
                if y > 0:
                    self.curriculum_prob[x, y - 1] += self.cfg["commands"]["update_rate"]
                if y < self.curriculum_prob.shape[1] - 1:
                    self.curriculum_prob[x, y + 1] += self.cfg["commands"]["update_rate"]
        self.curriculum_prob.clamp_(max=1.0)

    def _resample_curriculum_commands(self, env_ids):
        grid_idx = torch.multinomial(self.curriculum_prob.flatten(), len(env_ids), replacement=True)
        lin_vel_level = grid_idx % self.curriculum_prob.shape[1] - self.cfg["commands"]["lin_vel_levels"]
        ang_vel_level = grid_idx // self.curriculum_prob.shape[1] - self.cfg["commands"]["ang_vel_levels"]
        self.env_curriculum_level[env_ids, 0] = lin_vel_level
        self.env_curriculum_level[env_ids, 1] = ang_vel_level
        self.mean_lin_vel_level = torch.mean(torch.abs(self.env_curriculum_level[:, 0]).float())
        self.mean_ang_vel_level = torch.mean(torch.abs(self.env_curriculum_level[:, 1]).float())
        self.max_lin_vel_level = torch.max(torch.abs(self.env_curriculum_level[:, 0]))
        self.max_ang_vel_level = torch.max(torch.abs(self.env_curriculum_level[:, 1]))
        self.commands[env_ids, 0] = (
            lin_vel_level + torch_rand_float(-0.5, 0.5, (len(env_ids), 1), device=self.device).squeeze(1)
        ) * self.cfg["commands"]["lin_vel_x_resolution"]
        self.commands[env_ids, 1] = (
            torch.abs(lin_vel_level)
            * torch_rand_float(-1.0, 1.0, (len(env_ids), 1), device=self.device).squeeze(1)
            * self.cfg["commands"]["lin_vel_y_resolution"]
        )
        self.commands[env_ids, 2] = (
            ang_vel_level + torch_rand_float(-0.5, 0.5, (len(env_ids), 1), device=self.device).squeeze(1)
        ) * self.cfg["commands"]["ang_vel_resolution"]

    def step(self, actions):
        # pre physics step
        self.actions[:] = torch.clip(actions, -self.cfg["normalization"]["clip_actions"], self.cfg["normalization"]["clip_actions"])
        dof_targets = self.default_dof_pos + self.cfg["control"]["action_scale"] * self.actions

        # perform physics step
        self.torques.zero_()
        for i in range(self.cfg["control"]["decimation"]):
            self.last_dof_targets[self.delay_steps == i] = dof_targets[self.delay_steps == i]
            dof_torques = self.dof_stiffness * (self.last_dof_targets - self.dof_pos) - self.dof_damping * self.dof_vel
            friction = torch.min(self.dof_friction, dof_torques.abs()) * torch.sign(dof_torques)
            dof_torques = torch.clip(dof_torques - friction, min=-self.torque_limits, max=self.torque_limits)
            self.torques += dof_torques
            self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(dof_torques))
            self.gym.simulate(self.sim)
            if self.device == "cpu":
                self.gym.fetch_results(self.sim, True)
            self.gym.refresh_dof_state_tensor(self.sim)
            self.gym.refresh_dof_force_tensor(self.sim)
        self.torques /= self.cfg["control"]["decimation"]
        self.render()

        # post physics step
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.base_pos[:] = self.root_states[:, 0:3]
        self.base_quat[:] = self.root_states[:, 3:7]
        self.base_lin_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.base_ang_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        self.projected_gravity[:] = quat_rotate_inverse(self.base_quat, self.gravity_vec)
        self.filtered_lin_vel[:] = self.base_lin_vel[:] * self.cfg["normalization"]["filter_weight"] + self.filtered_lin_vel[:] * (
            1.0 - self.cfg["normalization"]["filter_weight"]
        )
        self.filtered_ang_vel[:] = self.base_ang_vel[:] * self.cfg["normalization"]["filter_weight"] + self.filtered_ang_vel[:] * (
            1.0 - self.cfg["normalization"]["filter_weight"]
        )
        self._refresh_feet_state()
        # update kick states
        if self.cfg["env"].get("use_torso_base", True):
            base_pos = self.root_states[:, 0:3]
            base_quat = self.root_states[:, 3:7]
        else:
            # use middle point of the feet as the base
            base_pos = (self.feet_pos[:, 0, :] + self.feet_pos[:, 1, :]) / 2
            base_pos[:, 2] = self.root_states[:, 2]
            feet_yaw = (self.feet_yaw[:, 0] + self.feet_yaw[:, 1]) / 2
            base_quat = quat_from_euler_xyz(
                torch.zeros_like(self.feet_yaw[:, 0]),
                torch.zeros_like(self.feet_yaw[:, 0]),
                feet_yaw
            )
        self.robot_ball_pos[:] = quat_rotate_inverse(base_quat, self.ball_pos - base_pos)
        self.robot_ball_vel[:] = quat_rotate_inverse(base_quat, self.ball_lin_vel - self.base_lin_vel)
        self.robot_goal_pos[:] = quat_rotate_inverse(base_quat, self.goal_pos - base_pos)

        self.episode_length_buf += 1
        self.common_step_counter += 1
        self.gait_process[:] = torch.fmod(self.gait_process + self.dt * self.gait_frequency, 1.0)

        self._kick_robots()
        self._push_robots()
        self._check_termination()
        self._compute_reward()

        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self._reset_idx(env_ids)
        self._teleport_robot()
        self._teleport_ball()
        self._resample_commands()

        self._compute_observations()

        self.last_actions[:] = self.actions
        self.last_dof_vel[:] = self.dof_vel
        self.last_root_vel[:] = self.root_states[:, 7:13]
        self.last_feet_pos[:] = self.feet_pos

        self.extras["max_ball_vel"] = torch.max(
            self.extras["max_ball_vel"],
            torch.norm(self.ball_lin_vel[:, :2], dim=-1)
        )
        self.extras["max_lin_vel"] = torch.max(
            self.extras["max_lin_vel"],
            torch.norm(self.base_lin_vel[:, :2], dim=-1)
        )
        self.extras["max_ang_vel"] = torch.max(
            self.extras["max_ang_vel"],
            self.base_ang_vel[:, 2]
        )

        return self.obs_buf, self.rew_buf, self.reset_buf, self.extras
    
    def _teleport_ball(self):
        # if ball is outside the field, teleport it to a random position on the field
        if not self.cfg["env"]["teleport_ball"]:
            return
        ball_outside_field = torch.logical_or(
            torch.abs(self.ball_states[:, 0] - self.env_origins[:, 0]) > FIELD_LENGTH / 2,
            torch.abs(self.ball_states[:, 1] - self.env_origins[:, 1]) > FIELD_WIDTH / 2,
        )
        if torch.any(ball_outside_field):
            env_ids = ball_outside_field.nonzero(as_tuple=False).flatten()
            self._reset_ball(env_ids)

    def _kick_robots(self):
        """Random kick the robots. Emulates an impulse by setting a randomized base velocity."""
        if self.common_step_counter % np.ceil(self.cfg["randomization"]["kick_interval_s"] / self.dt) == 0:
            self.root_states[:, 7:10] = apply_randomization(self.root_states[:, 7:10], self.cfg["randomization"].get("kick_lin_vel"))
            self.root_states[:, 10:13] = apply_randomization(self.root_states[:, 10:13], self.cfg["randomization"].get("kick_ang_vel"))
            self.gym.set_actor_root_state_tensor(self.sim, gymtorch.unwrap_tensor(self.root_states_all))

        # randomly kick ball
        if self.common_step_counter % np.ceil(self.cfg["randomization"]["kick_ball_interval_s"] / self.dt) == 0:
            self.ball_states[:, 7:10] = apply_randomization(self.ball_states[:, 7:10], self.cfg["randomization"].get("kick_ball_lin_vel"))
            self.ball_states[:, 10:13] = apply_randomization(self.ball_states[:, 10:13], self.cfg["randomization"].get("kick_ball_ang_vel"))
            self.gym.set_actor_root_state_tensor(self.sim, gymtorch.unwrap_tensor(self.root_states_all))

    def _push_robots(self):
        """Random push the robots. Emulates an impulse by setting a randomized force."""
        if self.common_step_counter % np.ceil(self.cfg["randomization"]["push_interval_s"] / self.dt) == 0:
            self.pushing_forces[:, self.base_indice, :] = apply_randomization(
                torch.zeros_like(self.pushing_forces[:, 0, :]),
                self.cfg["randomization"].get("push_force"),
            )
            self.pushing_torques[:, self.base_indice, :] = apply_randomization(
                torch.zeros_like(self.pushing_torques[:, 0, :]),
                self.cfg["randomization"].get("push_torque"),
            )
        elif self.common_step_counter % np.ceil(self.cfg["randomization"]["push_interval_s"] / self.dt) == np.ceil(
            self.cfg["randomization"]["push_duration_s"] / self.dt
        ):
            self.pushing_forces[:, self.base_indice, :].zero_()
            self.pushing_torques[:, self.base_indice, :].zero_()
        self.gym.apply_rigid_body_force_tensors(
            self.sim,
            gymtorch.unwrap_tensor(self.pushing_forces),
            gymtorch.unwrap_tensor(self.pushing_torques),
            gymapi.LOCAL_SPACE,
        )

    def _refresh_feet_state(self):
        self.feet_pos[:] = self.body_states[:, self.feet_indices, 0:3]
        self.feet_quat[:] = self.body_states[:, self.feet_indices, 3:7]
        roll, _, yaw = get_euler_xyz(self.feet_quat.reshape(-1, 4))
        self.feet_roll[:] = (roll.reshape(self.num_envs, len(self.feet_indices)) + torch.pi) % (2 * torch.pi) - torch.pi
        self.feet_yaw[:] = (yaw.reshape(self.num_envs, len(self.feet_indices)) + torch.pi) % (2 * torch.pi) - torch.pi
        feet_edge_relative_pos = (
            to_torch(self.cfg["asset"]["feet_edge_pos"], device=self.device)
            .unsqueeze(0)
            .unsqueeze(0)
            .expand(self.num_envs, len(self.feet_indices), -1, -1)
        )
        expanded_feet_pos = self.feet_pos.unsqueeze(2).expand(-1, -1, feet_edge_relative_pos.shape[2], -1).reshape(-1, 3)
        expanded_feet_quat = self.feet_quat.unsqueeze(2).expand(-1, -1, feet_edge_relative_pos.shape[2], -1).reshape(-1, 4)
        feet_edge_pos = expanded_feet_pos + quat_rotate(expanded_feet_quat, feet_edge_relative_pos.reshape(-1, 3))
        self.feet_contact[:] = torch.any(
            (feet_edge_pos[:, 2] - self.terrain.terrain_heights(feet_edge_pos) < 0.01).reshape(
                self.num_envs, len(self.feet_indices), feet_edge_relative_pos.shape[2]
            ),
            dim=2,
        )

    def _check_termination(self):
        """Check if environments need to be reset"""
        self.reset_buf = torch.any(torch.norm(self.contact_forces[:, self.termination_contact_indices, :], dim=-1) > 1.0, dim=1)
        self.reset_buf |= self.root_states[:, 7:13].square().sum(dim=-1) > self.cfg["rewards"]["terminate_vel"]
        self.reset_buf |= self.base_pos[:, 2] - self.terrain.terrain_heights(self.base_pos) < self.cfg["rewards"]["terminate_height"]
        self.time_out_buf = self.episode_length_buf > np.ceil(self.cfg["rewards"]["episode_length_s"] / self.dt)
        self.reset_buf |= self.time_out_buf
        self.time_out_buf |= self.episode_length_buf == self.cmd_resample_time
        # reset when ball outside field
        if self.cfg["env"].get("reset_ball_outside_field", False):
            ball_outside_field = torch.logical_or(
                torch.abs(self.ball_states[:, 0] - self.env_origins[:, 0]) > FIELD_LENGTH / 2,
                torch.abs(self.ball_states[:, 1] - self.env_origins[:, 1]) > FIELD_WIDTH / 2,
            )
            self.reset_buf |= ball_outside_field
            # check hit goal
            ball_goal_dist = torch.norm(self.ball_states[:, :2] - self.goal_pos[:, :2], dim=-1)
            self.extras["goal_hit"] = torch.logical_and(
                ball_outside_field,
                ball_goal_dist < GOAL_WIDTH / 2
            )
            self.extras["ball_vel"] = self.ball_lin_vel[:, :2].clone()

    def _compute_reward(self):
        """Compute rewards
        Calls each reward function which had a non-zero scale (processed in self._prepare_reward_function())
        adds each terms to the episode sums and to the total reward
        """
        self.rew_buf[:] = 0.0
        for i in range(len(self.reward_functions)):
            name = self.reward_names[i]
            rew = self.reward_functions[i]() * self.reward_scales[name]
            self.rew_buf += rew
            self.extras["rew_terms"][name] = rew

        penalty_stage = min(max((self.common_step_counter / 24. - self.penalty_schedule[2]), 0) / self.penalty_schedule[3], 1)
        penalty_coef = (
            self.penalty_schedule[1] * penalty_stage + self.penalty_schedule[0] * (1 - penalty_stage)
        )  # linear interpolation between penalty_schedule[0] and penalty_schedule[1]
        for i in range(len(self.penalty_reward_functions)):
            name = self.penalty_reward_names[i]
            rew = self.penalty_reward_functions[i]() * self.penalty_reward_scales[name]
            self.rew_buf += rew * penalty_coef
            self.extras["rew_terms"][name] = rew

        if self.cfg["rewards"]["only_positive_rewards"]:
            self.rew_buf[:] = torch.clip(self.rew_buf[:], min=0.0)

    def _ball_within_fov(self, env_ids):
        v_world = self.ball_pos[env_ids] - self.head_pos[env_ids]
        v_head = quat_rotate_inverse(self.head_quat[env_ids], v_world)
        x, y, z = v_head[:, 0], v_head[:, 1], v_head[:, 2]

        yaw = torch.atan2(y, x)
        pitch = torch.atan2(z, torch.sqrt(x * x + y * y))

        within_h = torch.abs(yaw) <= self.fov_half_angle_h
        within_v = torch.abs(pitch) <= self.fov_half_angle_v
        return within_h & within_v
    
    def compute_odom(self, env_ids=None):
        """Get odom return x, y, z, theta 
        """
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        heading = calc_heading(self.base_quat[env_ids], w_last=True)
        return self.base_pos[env_ids, :], heading

    def _compute_observations(self):
        """Computes observations"""
        commands_scale = torch.tensor(
            [self.cfg["normalization"]["lin_vel"], self.cfg["normalization"]["lin_vel"], self.cfg["normalization"]["ang_vel"]],
            device=self.device,
        )

        # used to decide when to update the ball and goal pos
        self.next_ball_pos_update_step = torch.max(self.next_ball_pos_update_step - 1, torch.zeros_like(self.next_ball_pos_update_step))
        ball_pos_update = self.next_ball_pos_update_step == 0
        if self.perception_update_interval > 1:
            self.next_ball_pos_update_step[ball_pos_update] = \
                torch.randint(
                    int(self.perception_update_interval * 0.5),
                    int(self.perception_update_interval * 1.5),
                    (ball_pos_update.sum(),),
                    device=self.device
                ) + 1
        else:
            # update at every time step
            self.next_ball_pos_update_step[ball_pos_update] = 1

        # ball position is masked to be zeros if it is not received
        robot_ball_pos = torch.zeros_like(self.robot_ball_pos)
        # goal position depends on the odom information, whoose update frequency should match the policy inference
        robot_goal_pos = self.robot_goal_pos.clone()

        ball_pos_update_envs = ball_pos_update.nonzero(as_tuple=False).flatten()
        if ball_pos_update_envs.shape[0] > 0:
            new_robot_ball_pos = apply_perception_noise(
                self.robot_ball_pos[ball_pos_update_envs, :],
                self.robot_ball_vel[ball_pos_update_envs, :],
                self.dt,
                c_vel=self.cfg["noise"].get("ball_pos").get("c_vel"),
                c_min=self.cfg["noise"].get("ball_pos").get("c_min")
            )
            head_within_fov = self._ball_within_fov(ball_pos_update_envs)
            new_robot_ball_pos[~head_within_fov, :] = 0.0
            robot_ball_pos[ball_pos_update_envs, :] = new_robot_ball_pos

        # odom update frequency should be able to match the policy inference
        # use large odom noise so the robot won't rely on it
        robot_goal_pos = apply_perception_noise( 
            self.robot_goal_pos,
            self.base_lin_vel,
            self.dt,
            c_vel=self.cfg["noise"].get("goal_pos").get("c_vel"),
            c_min=self.cfg["noise"].get("goal_pos").get("c_min")
        )

        prop_buf = torch.cat(
            (   
                apply_randomization(self.projected_gravity, self.cfg["noise"].get("gravity")) * self.cfg["normalization"]["gravity"],
                apply_randomization(self.base_ang_vel, self.cfg["noise"].get("ang_vel")) * self.cfg["normalization"]["ang_vel"],
                self.commands[:, :3] * commands_scale,
                (torch.cos(2 * torch.pi * self.gait_process) * (self.gait_frequency > 1.0e-8).float()).unsqueeze(-1),
                (torch.sin(2 * torch.pi * self.gait_process) * (self.gait_frequency > 1.0e-8).float()).unsqueeze(-1),
                apply_randomization(self.dof_pos - self.default_dof_pos, self.cfg["noise"].get("dof_pos")) * self.cfg["normalization"]["dof_pos"],
                apply_randomization(self.dof_vel, self.cfg["noise"].get("dof_vel")) * self.cfg["normalization"]["dof_vel"],
                self.actions,
                robot_ball_pos[:, :2] * self.cfg["normalization"]["ball_pos"],  # [2]: ball pos in robot frame
                robot_goal_pos[:, :2] * self.cfg["normalization"]["goal_pos"],  # [2]: goal pos in robot frame
            ),
            dim=-1,
        )
        privileged_obs = [
            self.base_mass_scaled,  # [4]: mass, inertia_xx, inertia_yy, inertia_zz
            apply_randomization(self.base_lin_vel, self.cfg["noise"].get("lin_vel")) * self.cfg["normalization"]["lin_vel"],  # [3]
            apply_randomization(self.ball_lin_vel, self.cfg["noise"].get("ball_vel")) * self.cfg["normalization"]["lin_vel"], # [3] ball linear velocity
            apply_randomization(self.base_pos[:, 2] - self.terrain.terrain_heights(self.base_pos), self.cfg["noise"].get("height")).unsqueeze(-1),  # [1]
            self.pushing_forces[:, 0, :] * self.cfg["normalization"]["push_force"],  # [3]
            self.pushing_torques[:, 0, :] * self.cfg["normalization"]["push_torque"],  # [3]
            self.robot_ball_pos[:, :2] * self.cfg["normalization"]["ball_pos"],  # [2]: ball pos in robot frame
            self.robot_goal_pos[:, :2] * self.cfg["normalization"]["goal_pos"],  # [2]: goal pos in robot frame
        ]
        if self.num_privileged_obs == 23:
            privileged_obs.extend((self.ball_mass, self.ball_friction))
        elif self.num_privileged_obs != 21:
            raise ValueError(f"Expected 21 or 23 privileged observations, got {self.num_privileged_obs}")
        self.privileged_obs_buf = torch.cat(privileged_obs, dim=-1)

        # update the observation history
        self.obs_buf[:, :, :] = torch.cat([self.obs_buf[:, 1:, :], prop_buf.unsqueeze(1)], dim=1)
        self.extras["privileged_obs"] = self.extras["critic"] = self.privileged_obs_buf

    def get_odom_observations(self):
        # odom observation excludes ball pos and goal pos
        return torch.cat([
            self.obs_buf[:, :, :6],  # gravity and angular velocity
            self.obs_buf[:, :, 11:-4],  # dof pos, dof vel, and last action
        ], dim=-1)

    def get_observations(self):
        self._compute_observations()
        return self.obs_buf, self.extras

    # ------------ kick reward functions ------------
    def _reward_approach_ball_vel(self):
        # Reward for velocity approaching the ball
        robot_ball_pos_w = self.ball_pos - self.base_pos
        target_vel = robot_ball_pos_w[:, :2] / torch.norm(robot_ball_pos_w[:, :2], dim=-1, keepdim=True) * self.commands[:, [0]]  # only use x command here
        vel_error = torch.sum(torch.square(self.root_states[:, 7:9] - target_vel), dim=-1)
        return \
        torch.exp(
            -vel_error / self.cfg["rewards"]["tracking_sigma"]
        ) * (self.robot_ball_pos.norm(dim=-1) > self.cfg["rewards"]["approach_ball_dist_min"]).float()
    
    def _reward_approach_ball_ang_vel(self):
        robot_ball_pos_w = self.ball_pos - self.base_pos
        ball_yaw = torch.atan2((robot_ball_pos_w)[:, 1], robot_ball_pos_w[:, 0])
        _, _, robot_yaw = get_euler_xyz(self.base_quat)
        flipped_ball_yaw1 = ball_yaw + 2 * torch.pi
        flipped_ball_yaw2 = ball_yaw - 2 * torch.pi

        ball_yaw_all = torch.stack([ball_yaw, flipped_ball_yaw1, flipped_ball_yaw2], dim=-1)
        yaw_diff_select = torch.argmin(torch.abs(ball_yaw_all - robot_yaw.unsqueeze(-1)), dim=-1)
        yaw_diff = (ball_yaw_all - robot_yaw.unsqueeze(-1)).gather(-1, yaw_diff_select.unsqueeze(-1)).squeeze(-1)

        yaw_speed = self.commands[:, 2]

        yaw_speed_target = yaw_diff.sign() * yaw_speed * (yaw_diff.abs() > 0.1).float()
        yaw_speed_curr = self.root_states[:, -1]  # this is yaw speed
        yaw_speed_error = yaw_speed_target - yaw_speed_curr

        return torch.exp(-torch.square(yaw_speed_error) / self.cfg["rewards"]["tracking_sigma"])\
             * (self.robot_ball_pos.norm(dim=-1) > self.cfg["rewards"]["approach_ball_dist_min"]).float()
    
    def _reward_ball_vel(self):
        # Reward for larger ball velocity (kick the ball)
        return torch.norm(self.ball_lin_vel, dim=-1) #  * (self.robot_ball_pos.norm(dim=-1) > self.cfg["rewards"]["approach_ball_dist_min"]).float()

    def _reward_ball_vel_goal(self):
        # reward for larger ball velocity towards the goal
        ball_goal_pos = self.goal_pos - self.ball_pos
        ball_vel = self.ball_lin_vel
        # projection of ball velocity to the goal direction
        ball_vel_goal = ball_goal_pos / torch.norm(ball_goal_pos, dim=-1, keepdim=True) * ball_vel.norm(dim=-1, keepdim=True)
        ball_goal_rew = torch.sum(ball_vel_goal * ball_vel, dim=-1) * (torch.norm(ball_goal_pos, dim=-1) > 0.5).float()

        # Clipping to 6.0
        return ball_goal_rew.clip(min=0.0, max=6.0)

    def _reward_standstill(self):
        return self.feet_contact[:].all(dim=1) * (torch.norm(self.ball_lin_vel[:, :2], dim=-1) > 0.01)
    
    def _reward_head_tracks_ball(self):
        v_world = self.ball_pos - self.head_pos
        v_head = quat_rotate_inverse(self.head_quat, v_world)
        x, y, z = v_head[:, 0], v_head[:, 1], v_head[:, 2]
        
        yaw = torch.atan2(y, x)
        pitch = torch.atan2(z, torch.sqrt(x * x + y * y))
        
        within_fov = (torch.abs(yaw) <= self.fov_half_angle_h) & (torch.abs(pitch) <= self.fov_half_angle_v)
        
        yaw_norm = torch.abs(yaw) / self.fov_half_angle_h
        pitch_norm = torch.abs(pitch) / self.fov_half_angle_v
        angular_distance = torch.sqrt(yaw_norm**2 + pitch_norm**2)
        
        reward = torch.exp(-2.0 * angular_distance) * within_fov.float()
        
        return reward

    def get_head_tracking_debug_info(self):
        """Debug function to get head tracking information"""
        head_forward_world = quat_rotate(self.head_quat, self.head_forward_vec_local)
        head_to_ball_world = self.ball_pos - self.head_pos
        head_to_ball_distance = torch.norm(head_to_ball_world, dim=-1, keepdim=True)
        
        head_forward_world_norm = head_forward_world / (torch.norm(head_forward_world, dim=-1, keepdim=True) + 1e-8)
        head_to_ball_world_norm = head_to_ball_world / (head_to_ball_distance + 1e-8)
        cos_angle = torch.sum(head_forward_world_norm * head_to_ball_world_norm, dim=-1)
        angle = torch.acos(torch.clamp(cos_angle, -1.0 + 1e-7, 1.0 - 1e-7))
        
        return {
            "head_to_ball_angle_rad": angle,
            "head_to_ball_angle_deg": angle * 180.0 / 3.14159,
            "head_to_ball_distance": head_to_ball_distance.squeeze(-1),
            "head_forward_vector": head_forward_world,
            "head_to_ball_vector": head_to_ball_world,
        }

    # ------------ Whole-body functions ------------
    def _reward_upper_symmetry(self):
        # Penalize upper body joint symmetry (updated for 23 actions: 2 head + 21 body)
        dof_offset = self.dof_pos - self.default_dof_pos
        err = 0
        
        # Head joints are at indices 0 (AAHead_yaw) and 1 (Head_pitch)
        # Original body joint indices are shifted by +2
        
        # shoulder pitch symmetry (original indices 0,4 -> now 2,6)
        left_shoulder_pitch_idx = 2  # was 0
        right_shoulder_pitch_idx = 6  # was 4
        # shoulder pitch default
        err += torch.square(dof_offset[:, left_shoulder_pitch_idx]) + torch.square(dof_offset[:, right_shoulder_pitch_idx])
        
        # shoulder roll symmetry (original indices 1,5 -> now 3,7)
        left_shoulder_roll_idx = 3  # was 1
        right_shoulder_roll_idx = 7  # was 5
        
        # shoulder roll default
        err += torch.square(dof_offset[:, left_shoulder_roll_idx]) + torch.square(dof_offset[:, right_shoulder_roll_idx])
        
        # elbow pitch (original indices 2,6 -> now 4,8)
        left_elbow_pitch_idx = 4  # was 2
        right_elbow_pitch_idx = 8  # was 6
        err += torch.square(dof_offset[:, left_elbow_pitch_idx]) + torch.square(dof_offset[:, right_elbow_pitch_idx])
        
        # elbow yaw (original indices 3,7 -> now 5,9)
        left_elbow_yaw_idx = 5  # was 3
        right_elbow_yaw_idx = 9  # was 7
        err += torch.square(dof_offset[:, left_elbow_yaw_idx]) + torch.square(dof_offset[:, right_elbow_yaw_idx])
        
        # waist (original index 8 -> now 10)
        waist_idx = 10  # was 8
        err += torch.square(dof_offset[:, waist_idx]) * 2
        
        return err

    # ------------ base reward functions ------------
    def _reward_survival(self):
        # Reward survival
        return torch.ones(self.num_envs, dtype=torch.float, device=self.device)

    def _reward_tracking_lin_vel_x(self):
        # Tracking of linear velocity commands (x axes)
        return torch.exp(-torch.square(self.commands[:, 0] - self.filtered_lin_vel[:, 0]) / self.cfg["rewards"]["tracking_sigma"])

    def _reward_tracking_lin_vel_y(self):
        # Tracking of linear velocity commands (y axes)
        return torch.exp(-torch.square(self.commands[:, 1] - self.filtered_lin_vel[:, 1]) / self.cfg["rewards"]["tracking_sigma"])

    def _reward_tracking_ang_vel(self):
        # Tracking of angular velocity commands (yaw)
        return torch.exp(-torch.square(self.commands[:, 2] - self.filtered_ang_vel[:, 2]) / self.cfg["rewards"]["tracking_sigma"])

    def _reward_base_height(self):
        # Tracking of base height
        base_height = self.base_pos[:, 2] - self.terrain.terrain_heights(self.base_pos)
        return torch.square(base_height - self.cfg["rewards"]["base_height_target"])

    def _reward_collision(self):
        # Penalize collisions on selected bodies
        return torch.sum(torch.norm(self.contact_forces[:, self.penalized_contact_indices, :], dim=-1) > 1.0, dim=-1)

    def _reward_lin_vel_z(self):
        # Penalize z axis base linear velocity
        return torch.square(self.filtered_lin_vel[:, 2])

    def _reward_ang_vel_xy(self):
        # Penalize xy axes base angular velocity
        return torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=-1)

    def _reward_orientation(self):
        # Penalize non flat base orientation
        return torch.sum(torch.square(self.projected_gravity[:, :2]), dim=-1)

    def _reward_torques(self):
        # Penalize torques
        return torch.sum(torch.square(self.torques), dim=-1)

    def _reward_dof_vel(self):
        # Penalize dof velocities
        return torch.sum(torch.square(self.dof_vel), dim=-1)

    def _reward_dof_acc(self):
        # Penalize dof accelerations
        return torch.sum(torch.square((self.last_dof_vel - self.dof_vel) / self.dt), dim=-1)

    def _reward_root_acc(self):
        # Penalize root accelerations
        return torch.sum(torch.square((self.last_root_vel - self.root_states[:, 7:13]) / self.dt), dim=-1)

    def _reward_action_rate(self):
        # Penalize changes in actions
        return torch.sum(torch.square(self.last_actions - self.actions), dim=-1)

    def _reward_dof_pos_limits(self):
        # Penalize dof positions too close to the limit
        lower = self.dof_pos_limits[:, 0] + 0.5 * (1 - self.cfg["rewards"]["soft_dof_pos_limit"]) * (
            self.dof_pos_limits[:, 1] - self.dof_pos_limits[:, 0]
        )
        upper = self.dof_pos_limits[:, 1] - 0.5 * (1 - self.cfg["rewards"]["soft_dof_pos_limit"]) * (
            self.dof_pos_limits[:, 1] - self.dof_pos_limits[:, 0]
        )
        return torch.sum(((self.dof_pos < lower) | (self.dof_pos > upper)).float(), dim=-1)

    def _reward_dof_vel_limits(self):
        # Penalize dof velocities too close to the limit
        # clip to max error = 1 rad/s per joint to avoid huge penalties
        return torch.sum(
            (torch.abs(self.dof_vel) - self.dof_vel_limits * self.cfg["rewards"]["soft_dof_vel_limit"]).clip(min=0.0, max=1.0),
            dim=-1,
        )

    def _reward_torque_limits(self):
        # Penalize torques too close to the limit
        return torch.sum(
            (torch.abs(self.torques) - self.torque_limits * self.cfg["rewards"]["soft_torque_limit"]).clip(min=0.0),
            dim=-1,
        )

    def _reward_torque_tiredness(self):
        # Penalize torque tiredness
        return torch.sum(torch.square(self.torques / self.torque_limits).clip(max=1.0), dim=-1)

    def _reward_power(self):
        # Penalize power
        return torch.sum((self.torques * self.dof_vel).clip(min=0.0), dim=-1)

    def _reward_feet_slip(self):
        # Penalize feet velocities when contact
        return (
            torch.sum(
                torch.square((self.last_feet_pos - self.feet_pos) / self.dt).sum(dim=-1) * self.feet_contact.float(),
                dim=-1,
            )
            * (self.episode_length_buf > 1).float()
        )

    def _reward_feet_vel_z(self):
        return torch.sum(torch.square((self.last_feet_pos - self.feet_pos) / self.dt)[:, :, 2], dim=-1)

    def _reward_feet_roll(self):
        return torch.sum(torch.square(self.feet_roll), dim=-1)

    def _reward_feet_yaw_diff(self):
        return torch.square((self.feet_yaw[:, 1] - self.feet_yaw[:, 0] + torch.pi) % (2 * torch.pi) - torch.pi)

    def _reward_feet_yaw_mean(self):
        feet_yaw_mean = self.feet_yaw.mean(dim=-1) + torch.pi * (torch.abs(self.feet_yaw[:, 1] - self.feet_yaw[:, 0]) > torch.pi)
        return torch.square((get_euler_xyz(self.base_quat)[2] - feet_yaw_mean + torch.pi) % (2 * torch.pi) - torch.pi)

    def _reward_feet_distance(self):
        _, _, base_yaw = get_euler_xyz(self.base_quat)
        feet_distance = torch.abs(
            torch.cos(base_yaw) * (self.feet_pos[:, 1, 1] - self.feet_pos[:, 0, 1])
            - torch.sin(base_yaw) * (self.feet_pos[:, 1, 0] - self.feet_pos[:, 0, 0])
        )
        return torch.clip(self.cfg["rewards"]["feet_distance_ref"] - feet_distance, min=0.0, max=0.1)

    def _reward_feet_swing(self):
        left_swing = (torch.abs(self.gait_process - 0.25) < 0.5 * self.cfg["rewards"]["swing_period"]) & (self.gait_frequency > 1.0e-8)
        right_swing = (torch.abs(self.gait_process - 0.75) < 0.5 * self.cfg["rewards"]["swing_period"]) & (self.gait_frequency > 1.0e-8)
        return (left_swing & ~self.feet_contact[:, 0]).float() + (right_swing & ~self.feet_contact[:, 1]).float()

    def _reward_arm_swing(self):
        left_shoulder_pitch = self.dof_pos[:, 2]
        right_shoulder_pitch = self.dof_pos[:, 6]
        left_swing = (torch.abs(self.gait_process - 0.25) < 0.5 * self.cfg["rewards"]["swing_period"]) & (self.gait_frequency > 1.0e-8)
        right_swing = (torch.abs(self.gait_process - 0.75) < 0.5 * self.cfg["rewards"]["swing_period"]) & (self.gait_frequency > 1.0e-8)
        return (
            (left_swing & (left_shoulder_pitch > 0.05) & (right_shoulder_pitch < -0.05)).float() + \
            (right_swing & (right_shoulder_pitch > 0.05) & (left_shoulder_pitch < -0.05)).float()
        )

    def _reward_head_joint_limits(self):
        """Penalize head joint positions too close to their limits"""
        
        head_yaw_pos = self.dof_pos[:, self.head_yaw_idx]
        head_pitch_pos = self.dof_pos[:, self.head_pitch_idx]
        
        # Define safety margins (10% of range)
        yaw_range = 3.14  # 1.57 - (-1.57) = 3.14
        pitch_range = 1.57  # 1.22 - (-0.35) = 1.57
        yaw_margin = 0.1 * yaw_range  # 0.314 rad
        pitch_margin = 0.1 * pitch_range  # 0.157 rad
        
        # Calculate penalties when approaching limits
        yaw_penalty = torch.zeros_like(head_yaw_pos)
        pitch_penalty = torch.zeros_like(head_pitch_pos)
        
        # Yaw penalties
        yaw_upper_violation = torch.clamp(head_yaw_pos - (1.57 - yaw_margin), min=0.0)
        yaw_lower_violation = torch.clamp((-1.57 + yaw_margin) - head_yaw_pos, min=0.0)
        yaw_penalty = yaw_upper_violation + yaw_lower_violation
        
        # Pitch penalties  
        pitch_upper_violation = torch.clamp(head_pitch_pos - (1.22 - pitch_margin), min=0.0)
        pitch_lower_violation = torch.clamp((-0.35 + pitch_margin) - head_pitch_pos, min=0.0)
        pitch_penalty = pitch_upper_violation + pitch_lower_violation
        
        return yaw_penalty + pitch_penalty

    def _reward_head_vel_smoothness(self):
        """Penalize excessive head joint velocities for smooth movement"""
        head_yaw_vel = self.dof_vel[:, self.head_yaw_idx]
        head_pitch_vel = self.dof_vel[:, self.head_pitch_idx]
        
        # Penalize squared velocities to encourage smooth movement
        return torch.square(head_yaw_vel) + torch.square(head_pitch_vel)

    def _reward_capture_point(self):
        """
        Penalize when Capture Point is far from support polygon
        """
        # natural frequency
        omega = torch.sqrt(9.81 / torch.clamp(self.base_pos[:, 2], min=0.3))
        
        # CP
        world_lin_vel = self.root_states[:, 7:9]
        capture_point = self.base_pos[:, :2] + world_lin_vel / omega.unsqueeze(-1)
        
        # support polygon
        left_foot_pos = self.feet_pos[:, 0, :2]   
        right_foot_pos = self.feet_pos[:, 1, :2]  
        
        # distance from cp to foot
        dist_to_left = torch.norm(capture_point - left_foot_pos, dim=-1)
        dist_to_right = torch.norm(capture_point - right_foot_pos, dim=-1)
        
        # closest foot
        return torch.min(dist_to_left, dist_to_right)

    def _reward_searching_yaw_penalty(self):
        #penalize yaw when searching for ball
        env_ids = torch.arange(self.num_envs, device=self.device)
        searching = torch.logical_not(self._ball_within_fov(env_ids).bool())
        yaw = self.base_ang_vel[:, 2].abs()
        thr = 1.2 # used 0.8 for training b4 09-04-15-47
        excess = (yaw - thr).clamp_min(0.0)
        penalty = excess * excess * searching.float()
        
        #logging
        self.extras["rew_terms"]["searching_pct"] = searching.float()
        self.extras["rew_terms"]["avg_yaw_penalty"] = penalty
        self.extras["rew_terms"]["max_yaw_speed"] = yaw

        return penalty
