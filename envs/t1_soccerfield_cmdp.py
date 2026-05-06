import torch

from .t1_soccerfield import T1SoccerField

class T1SoccerFieldCMDP(T1SoccerField):
    def __init__(self, cfg):
        super().__init__(cfg)

    def _init_buffers(self):
        super()._init_buffers()
        self.multi_rew_buf = torch.zeros(self.num_envs, 2, device=self.device)
        self.extras["multi_rew"] = self.multi_rew_buf

    def _compute_reward(self):
        """Compute rewards
        Calls each reward function which had a non-zero scale (processed in self._prepare_reward_function())
        adds each terms to the episode sums and to the total reward
        """
        self.rew_buf[:] = 0.0
        self.multi_rew_buf[:] = 0.0
        for i in range(len(self.reward_functions)):
            name = self.reward_names[i]
            rew = self.reward_functions[i]() * self.reward_scales[name]
            self.rew_buf += rew
            self.multi_rew_buf[:, 0] += rew
            self.extras["rew_terms"][name] = rew

        penalty_stage = min(max((self.common_step_counter / 24. - self.penalty_schedule[2]), 0) / self.penalty_schedule[3], 1)
        penalty_coef = (
            self.penalty_schedule[1] * penalty_stage + self.penalty_schedule[0] * (1 - penalty_stage)
        )  # linear interpolation between penalty_schedule[0] and penalty_schedule[1]
        for i in range(len(self.penalty_reward_functions)):
            name = self.penalty_reward_names[i]
            rew = self.penalty_reward_functions[i]() * self.penalty_reward_scales[name]
            self.rew_buf += rew * penalty_coef
            self.multi_rew_buf[:, 1] += rew * penalty_coef
            self.extras["rew_terms"][name] = rew

        if self.cfg["rewards"]["only_positive_rewards"]:
            self.rew_buf[:] = torch.clip(self.rew_buf[:], min=0.0)