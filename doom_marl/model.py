import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .config import FRAME_STACK, HIDDEN_SIZE, GROUP_SIZES  # e.g. [5, 3, 2, 2]


class RecurrentActorCritic(nn.Module):
    def __init__(self, in_ch=FRAME_STACK, group_sizes=GROUP_SIZES,
                 hidden=HIDDEN_SIZE):
        super().__init__()
        self.hidden_size = hidden
        self.group_sizes = group_sizes  # e.g. [5, 3, 2, 2] -> movement, turn, attack, speed

        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 32, 8, 4), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 4, 2), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, 1), nn.ReLU(inplace=True),
        )
        self.flatten_dim = 64 * 7 * 7
        self.fc = nn.Linear(self.flatten_dim, hidden)
        self.gru = nn.GRUCell(hidden, hidden)

        # one Linear head per action group
        self.actor_heads = nn.ModuleList([
            nn.Linear(hidden, n) for n in group_sizes
        ])
        self.critic = nn.Linear(hidden, 1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # small gain on each actor head, same rationale as before: start
        # close to uniform so early policy doesn't collapse onto one action
        for head in self.actor_heads:
            nn.init.orthogonal_(head.weight, gain=0.01)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)

    def encode(self, obs):
        x = obs.float() / 255.0
        z = self.conv(x).flatten(1)
        return F.relu(self.fc(z), inplace=True)

    def forward(self, obs, h):
        z = self.encode(obs)
        h_new = self.gru(z, h)
        logits_per_group = [head(h_new) for head in self.actor_heads]  # list of [B, n_i]
        value = self.critic(h_new).squeeze(-1)
        return logits_per_group, value, h_new

    def init_hidden(self, batch_size=1, device=None):
        return torch.zeros(batch_size, self.hidden_size, device=device)


    def act(self, obs, h, deterministic=False):
        """Sample one action per group. Returns actions [B, num_groups],
        summed log_prob [B], value [B], new hidden state."""
        logits_per_group, value, h_new = self.forward(obs, h)
        actions, log_probs = [], []
        for logits in logits_per_group:
            dist = torch.distributions.Categorical(logits=logits)
            a = logits.argmax(dim=-1) if deterministic else dist.sample()
            actions.append(a)
            log_probs.append(dist.log_prob(a))
        actions = torch.stack(actions, dim=-1)            # [B, num_groups]
        log_prob = torch.stack(log_probs, dim=-1).sum(-1)  # [B] -- IMPORTANT: sum, not mean
        return actions, log_prob, value, h_new

    def evaluate_actions(self, obs, h, actions):
        """For the PPO update: recompute log_prob/entropy of stored actions
        under the current policy. actions: [B, num_groups] (same order as
        group_sizes/actor_heads)."""
        logits_per_group, value, h_new = self.forward(obs, h)
        log_probs, entropies = [], []
        for i, logits in enumerate(logits_per_group):
            dist = torch.distributions.Categorical(logits=logits)
            log_probs.append(dist.log_prob(actions[:, i]))
            entropies.append(dist.entropy())
        log_prob = torch.stack(log_probs, dim=-1).sum(-1)      # [B]
        entropy = torch.stack(entropies, dim=-1).sum(-1)       # [B] -- sum entropy bonus too
        return log_prob, entropy, value, h_new