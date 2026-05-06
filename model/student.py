import torch
import torch.nn as nn


class StateHistoryEncoder(nn.Module):
    """CNN-based temporal encoder for proprioceptive observation history."""
    
    def __init__(self, activation_fn, input_size, tsteps, output_size, tanh_encoder_output=False):
        super().__init__()
        self.activation_fn = activation_fn
        self.input_size = input_size
        self.tsteps = tsteps
        self._debug_printed = False
        
        # Build encoder architecture
        channel_size = 10
        self.encoder = nn.Sequential(
            nn.Linear(input_size, 3 * channel_size), 
            self.activation_fn,
        )
        
        self.conv_layers = self._build_conv_layers(channel_size)
        self.linear_output = nn.Sequential(
            nn.Linear(channel_size * 3, output_size), 
            self.activation_fn
        )

    def _build_conv_layers(self, channel_size):
        """Build convolutional layers based on timestep configuration."""
        conv_configs = {
            50: [
                (3 * channel_size, 2 * channel_size, 8, 4),
                (2 * channel_size, channel_size, 5, 1),
                (channel_size, channel_size, 5, 1),
            ],
            20: [
                (3 * channel_size, 2 * channel_size, 6, 2),
                (2 * channel_size, channel_size, 4, 2),
            ],
            10: [
                (3 * channel_size, 2 * channel_size, 4, 2),
                (2 * channel_size, channel_size, 2, 1),
            ]
        }
        
        if self.tsteps not in conv_configs:
            raise ValueError(f"tsteps must be one of {list(conv_configs.keys())}")
        
        layers = []
        for in_ch, out_ch, kernel, stride in conv_configs[self.tsteps]:
            layers.extend([
                nn.Conv1d(in_ch, out_ch, kernel, stride),
                self.activation_fn,
            ])
        layers.append(nn.Flatten())
        
        return nn.Sequential(*layers)

    def forward(self, obs):
        """
        Forward pass for history encoding.
        
        Args:
            obs: (B,L,D) or (H,N,L,D) observation tensor
            
        Returns:
            Encoded history features: (B, output_size) or (H*N, output_size)
        """
        obs = self._normalize_input_shape(obs)
        obs = self._validate_and_debug(obs)
        
        # Time-distributed projection
        batch_size, seq_len, feature_dim = obs.shape
        x = obs.contiguous().view(batch_size * seq_len, feature_dim)
        projection = self.encoder(x)
        projection = projection.view(batch_size, seq_len, -1)

        # Apply temporal convolutions
        output = self.conv_layers(projection.permute(0, 2, 1))
        output = self.linear_output(output)
        
        return output

    def _normalize_input_shape(self, obs):
        """Normalize input to 3D (B,L,D) format."""
        if obs.dim() == 4:
            H, N, L, D = obs.shape
            return obs.contiguous().view(H * N, L, D)
        elif obs.dim() == 3:
            return obs
        else:
            raise ValueError(f"Expected 3D/4D obs, got {obs.shape}")

    def _validate_and_debug(self, obs):
        """Validate input dimensions and print debug info once."""
        if not self._debug_printed:
            print(f"history encoder debug: obs.shape={obs.shape}, expected D={self.input_size}")
            self._debug_printed = True
        return obs


class StudentActorCritic(nn.Module):
    """Student actor-critic network with history encoding and asymmetric observation access."""
    
    def __init__(self, num_act, num_prop, hist_len, num_privileged_obs, init_logstd=-2.0, update_logstd=True):
        super().__init__()
        self.num_latent = 64
        self.hist_len = hist_len
        self.num_prop = num_prop
        
        # Networks
        self.hist_encoder = StateHistoryEncoder(nn.ELU(), num_prop, hist_len, self.num_latent)
        self.actor = self._build_actor_network(num_prop, num_act)
        self.critic = self._build_critic_network(num_prop, num_privileged_obs)
        self.logstd = nn.Parameter(torch.full((1, num_act), fill_value=init_logstd), requires_grad=update_logstd)
        
        self._print_network_info()

    def _build_actor_network(self, num_prop, num_act):
        """Build actor network (proprioceptive + history encoding only)."""
        return nn.Sequential(
            nn.Linear(num_prop + self.num_latent, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 128), nn.ELU(),
            nn.Linear(128, num_act),
        )

    def _build_critic_network(self, num_prop, num_privileged_obs):
        """Build critic network (proprioceptive + privileged observations)."""
        return nn.Sequential(
            nn.Linear(num_prop + num_privileged_obs, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 1),
        )

    def _print_network_info(self):
        """Print network architecture information."""
        print(f"Actor MLP: {self.actor}")
        print(f"Critic MLP: {self.critic}")

    def act(self, obs, privileged_obs=None, hist_encoding=True):
        """
        Generate action distribution.
        
        Args:
            obs: (N,L,D) or (H,N,L,D) observation tensor
            privileged_obs: Optional privileged observations
            hist_encoding: Whether to use history encoder. Ture for rollouts, false for BC.
            
        Returns:
            torch.distributions.Normal: Action distribution with proper shape
        """
        # Handle shape normalization
        shape_info = self._parse_input_shape(obs, privileged_obs)
        obs_flat = shape_info['obs_flat']
        
        # Get latent features
        latent = self._get_latent_features(obs_flat, hist_encoding)
        
        # Compute action distribution
        last_obs = obs_flat[:, -1, :]
        feats = torch.cat([last_obs, latent], dim=-1)
        loc = self.actor(feats)
        scale = torch.exp(self.logstd).expand_as(loc)
        
        # Reshape back to original format if needed
        if shape_info['was_4d']:
            loc, scale = self._reshape_outputs_4d(loc, scale, shape_info)
            self._debug_assert_action_shape(loc, shape_info)
        
        return torch.distributions.Normal(loc, scale)

    def est_value(self, obs, privileged_obs):
        
        # Estimate state values.
        
        # shape normalization
        shape_info = self._parse_input_shape(obs, privileged_obs)
        obs_flat = shape_info['obs_flat']
        priv_flat = shape_info['priv_flat']
        
        last_obs = obs_flat[:, -1, :]
        critic_input = torch.cat([last_obs, priv_flat], dim=-1)
        values = self.critic(critic_input).squeeze(-1)
        
        # reshape back to original if needed
        if shape_info['was_4d']:
            values = self._reshape_values_4d(values, shape_info)
            self._debug_assert_value_shape(values, shape_info)
        
        return values

    def _parse_input_shape(self, obs, privileged_obs):
        """Parse and normalize input tensor shapes."""
        was_4d = (obs.dim() == 4)
        
        if was_4d:
            H, N, L, D = obs.shape
            obs_flat = obs.contiguous().view(H * N, L, D)
            priv_flat = privileged_obs.contiguous().view(H * N, -1) if privileged_obs is not None else None
        elif obs.dim() == 3:
            N, L, D = obs.shape
            H = None
            obs_flat = obs
            priv_flat = privileged_obs
        else:
            raise ValueError(f"Unexpected obs shape: {obs.shape}")
        
        return {
            'was_4d': was_4d,
            'H': H, 'N': N, 'L': L, 'D': D,
            'obs_flat': obs_flat,
            'priv_flat': priv_flat
        }

    def _get_latent_features(self, obs, hist_encoding):
        # Get latent features
        if hist_encoding:
            return self.hist_encoder(obs)
        else:
            # stateless path
            return torch.zeros(obs.size(0), self.num_latent, device=obs.device, dtype=obs.dtype)

    def _reshape_outputs_4d(self, loc, scale, shape_info):
        """Reshape actor outputs back to 4D format."""
        H, N = shape_info['H'], shape_info['N']
        loc = loc.view(H, N, -1)
        scale = scale.view(H, N, -1)
        return loc, scale

    def _reshape_values_4d(self, values, shape_info):
        """Reshape critic values back to 4D format."""
        H, N = shape_info['H'], shape_info['N']
        return values.view(H, N)

    def _debug_assert_action_shape(self, loc, shape_info):
        """Debug assertion for action shape (can be removed later)."""
        H, N = shape_info['H'], shape_info['N']
        expected_actions = getattr(self, 'num_actions', loc.shape[-1])
        assert loc.shape == (H, N, expected_actions), \
            f"Expected (H={H}, N={N}, A={expected_actions}), got {loc.shape}"

    def _debug_assert_value_shape(self, values, shape_info):
        """Debug assertion for value shape (can be removed later)."""
        H, N = shape_info['H'], shape_info['N']
        assert values.shape == (H, N), f"Expected (H={H}, N={N}), got {values.shape}"

    @torch.jit.export
    def act_mj(self, obs):
        # (batch_size, history_length * num_prop)
        obs = obs.view(-1, self.hist_len, self.num_prop)
        latent = self.hist_encoder(obs)
        actor_input = torch.cat([obs[:, -1], latent], dim=-1)
        return self.actor(actor_input)


class StudentActorMultiCritic(StudentActorCritic):
    """Student actor-multi-critic network with history encoding and asymmetric observation access."""
    
    def __init__(self, num_act, num_prop, hist_len, num_privileged_obs, init_logstd=-2.0, update_logstd=True):
        super().__init__(num_act, num_prop, hist_len, num_privileged_obs, init_logstd, update_logstd)
        self.num_rewards = 2
        critics = []
        for i in range(self.num_rewards):
            critics.append(self._build_critic_network(num_prop, num_privileged_obs))
        self.critics = nn.ModuleList(critics)

    def _reshape_values_4d(self, values, shape_info):
        """Reshape critic values back to 4D format."""
        H, N, C = shape_info['H'], shape_info['N'], values.shape[-1]
        return values.view(H, N, C)
    
    def _debug_assert_value_shape(self, values, shape_info):
        """Debug assertion for value shape (can be removed later)."""
        H, N = shape_info['H'], shape_info['N']
        assert values.shape == (H, N, self.num_rewards), f"Expected (H={H}, N={N}, C={self.num_rewards}), got {values.shape}"

    def est_value(self, obs, privileged_obs):
        
        # Estimate state values.
        
        # shape normalization
        shape_info = self._parse_input_shape(obs, privileged_obs)
        obs_flat = shape_info['obs_flat']
        priv_flat = shape_info['priv_flat']
        
        last_obs = obs_flat[:, -1, :]
        critic_input = torch.cat([last_obs, priv_flat], dim=-1)
        values = []
        for critic in self.critics:
            values.append(critic(critic_input).squeeze(-1))
        values = torch.stack(values, dim=-1)
        
        # reshape back to original if needed
        if shape_info['was_4d']:
            values = self._reshape_values_4d(values, shape_info)
            self._debug_assert_value_shape(values, shape_info)
        
        return values