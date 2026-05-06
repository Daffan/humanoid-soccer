import torch


class TeacherActorCritic(torch.nn.Module):

    def __init__(self, num_act, num_prop, hist_len, num_privileged_obs, init_logstd=-2.0, update_logstd=True):
        super().__init__()
        self.critic = torch.nn.Sequential(
            torch.nn.Linear(num_prop + num_privileged_obs, 256),
            torch.nn.ELU(),
            torch.nn.Linear(256, 256),
            torch.nn.ELU(),
            torch.nn.Linear(256, 128),
            torch.nn.ELU(),
            torch.nn.Linear(128, 1),
        )
        self.actor = torch.nn.Sequential(
            torch.nn.Linear(num_prop + num_privileged_obs, 256),
            torch.nn.ELU(),
            torch.nn.Linear(256, 128),
            torch.nn.ELU(),
            torch.nn.Linear(128, 128),
            torch.nn.ELU(),
            torch.nn.Linear(128, num_act),
        )
        self.logstd = torch.nn.parameter.Parameter(torch.full((1, num_act), fill_value=init_logstd), requires_grad=update_logstd)

        print(f"Actor MLP: {self.actor}")
        print(f"Critic MLP: {self.critic}")

    def act(self, obs, privileged_obs):
        '''
        obs: (batch_size, hist_len, num_prop) / (horizon_length, num_envs, hist_len, num_prop)
        privileged_obs: (batch_size, num_privileged_obs) / (horizon_length, num_envs, num_privileged_obs)
        '''
        out = torch.cat((obs[..., -1, :], privileged_obs), dim=-1)
        action_mean = self.actor(out)
        action_std = torch.exp(self.logstd).expand_as(action_mean)
        return torch.distributions.Normal(action_mean, action_std)

    def est_value(self, obs, privileged_obs):
        '''
        obs: (batch_size, hist_len, num_prop) / (horizon_length, num_envs, hist_len, num_prop)
        privileged_obs: (batch_size, num_privileged_obs) / (horizon_length, num_envs, num_privileged_obs)
        '''
        critic_input = torch.cat((obs[..., -1, :], privileged_obs), dim=-1)
        return self.critic(critic_input).squeeze(-1)
    

class TeacherActorMultiCritic(torch.nn.Module):

    def __init__(self, num_act, num_prop, hist_len, num_privileged_obs, num_rewards):
        super().__init__()
        self.critics = []
        for i in range(num_rewards):
            self.critics.append(
                torch.nn.Sequential(
                    torch.nn.Linear(num_prop + num_privileged_obs, 256),
                    torch.nn.ELU(),
                    torch.nn.Linear(256, 256),
                    torch.nn.ELU(),
                    torch.nn.Linear(256, 128),
                    torch.nn.ELU(),
                    torch.nn.Linear(128, 1),
                )
            )
        self.critics = torch.nn.ModuleList(self.critics)
        self.actor = torch.nn.Sequential(
            torch.nn.Linear(num_prop + num_privileged_obs, 256),
            torch.nn.ELU(),
            torch.nn.Linear(256, 128),
            torch.nn.ELU(),
            torch.nn.Linear(128, 128),
            torch.nn.ELU(),
            torch.nn.Linear(128, num_act),
        )
        self.logstd = torch.nn.parameter.Parameter(torch.full((1, num_act), fill_value=-2.0), requires_grad=True)

        print(f"Actor MLP: {self.actor}")
        print(f"Critic MLP: {self.critics}")

    def act(self, obs, privileged_obs):
        '''
        obs: (batch_size, hist_len, num_prop) / (horizon_length, num_envs, hist_len, num_prop)
        privileged_obs: (batch_size, num_privileged_obs) / (horizon_length, num_envs, num_privileged_obs)
        '''
        out = torch.cat((obs[..., -1, :], privileged_obs), dim=-1)
        action_mean = self.actor(out)
        action_std = torch.exp(self.logstd).expand_as(action_mean)
        return torch.distributions.Normal(action_mean, action_std)

    def est_value(self, obs, privileged_obs):
        '''
        obs: (batch_size, hist_len, num_prop) / (horizon_length, num_envs, hist_len, num_prop)
        privileged_obs: (batch_size, num_privileged_obs) / (horizon_length, num_envs, num_privileged_obs)
        '''
        critic_input = torch.cat((obs[..., -1, :], privileged_obs), dim=-1)
        values = []
        for critic in self.critics:
            values.append(critic(critic_input).squeeze(-1))
        return torch.stack(values, dim=-1)
