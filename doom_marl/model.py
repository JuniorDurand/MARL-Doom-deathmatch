import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import FRAME_STACK, HIDDEN_SIZE, NUM_ACTIONS


class RecurrentActorCritic(nn.Module):
    def __init__(self, in_ch=FRAME_STACK, n_actions=NUM_ACTIONS,
                 hidden=HIDDEN_SIZE):
        super().__init__()
        self.hidden_size = hidden
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 32, 8, 4), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 4, 2), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, 1), nn.ReLU(inplace=True),
        )
        self.flatten_dim = 64 * 7 * 7
        self.fc = nn.Linear(self.flatten_dim, hidden)
        self.gru = nn.GRUCell(hidden, hidden)
        self.actor = nn.Linear(hidden, n_actions)
        self.critic = nn.Linear(hidden, 1)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)

    def encode(self, obs):
        x = obs.float() / 255.0
        z = self.conv(x).flatten(1)
        return F.relu(self.fc(z), inplace=True)

    def forward(self, obs, h):
        z = self.encode(obs)
        h_new = self.gru(z, h)
        logits = self.actor(h_new)
        value = self.critic(h_new).squeeze(-1)
        return logits, value, h_new

    def init_hidden(self, batch_size=1, device=None):
        return torch.zeros(batch_size, self.hidden_size, device=device)
