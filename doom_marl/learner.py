import os

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from .model import RecurrentActorCritic


class PPOLearner:
    def __init__(self, device, lr=3e-4, gamma=0.99, gae_lambda=0.95,
                 clip=0.1, vf_coef=0.5, ent_coef=0.005, max_grad_norm=0.5,
                 ppo_epochs=4, minibatch_rollouts=4, value_clip=0.2):
        self.device = device
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip = clip
        self.vf_coef = vf_coef
        self.ent_coef = ent_coef
        self.max_grad_norm = max_grad_norm
        self.ppo_epochs = ppo_epochs
        self.minibatch_rollouts = minibatch_rollouts
        self.value_clip = value_clip
        self.net = RecurrentActorCritic().to(device)
        self.optimizer = optim.AdamW(self.net.parameters(), lr=lr,
                                     eps=1e-5, weight_decay=1e-6)
        self.updates = 0

    def save(self, path):
        torch.save({
            'model': self.net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'updates': self.updates,
        }, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.net.load_state_dict(ckpt['model'])
        if 'optimizer' in ckpt:
            try:
                self.optimizer.load_state_dict(ckpt['optimizer'])
            except Exception:
                pass
        self.updates = ckpt.get('updates', 0)

    def publish(self, path):
        tmp = path + '.tmp'
        torch.save({'model': {k: v.detach().cpu()
                              for k, v in self.net.state_dict().items()}}, tmp)
        os.replace(tmp, path)

    def _compute_gae(self, rollouts):
        for r in rollouts:
            T = len(r['rewards'])
            adv = np.zeros(T, dtype=np.float32)
            gae = 0.0
            next_value = r['last_value']
            next_nonterm = 1.0 - r['last_done']
            for t in reversed(range(T)):
                delta = r['rewards'][t] + self.gamma * next_value * next_nonterm - r['values'][t]
                gae = delta + self.gamma * self.gae_lambda * next_nonterm * gae
                adv[t] = gae
                next_value = r['values'][t]
                next_nonterm = 1.0 - r['dones'][t]
            r['advantages'] = adv
            r['returns'] = adv + r['values']

    def update(self, rollouts):
        self._compute_gae(rollouts)
        all_adv = np.concatenate([r['advantages'] for r in rollouts])
        adv_mean = float(all_adv.mean())
        adv_std = float(all_adv.std()) + 1e-8

        B = len(rollouts)
        T = len(rollouts[0]['rewards'])
        device = self.device

        obs = torch.from_numpy(np.stack([r['obs'] for r in rollouts])).to(device)
        actions = torch.from_numpy(np.stack([r['actions'] for r in rollouts])).to(device)
        old_logp = torch.from_numpy(np.stack([r['logprobs'] for r in rollouts])).to(device)
        adv = torch.from_numpy(np.stack([r['advantages'] for r in rollouts])).to(device)
        returns = torch.from_numpy(np.stack([r['returns'] for r in rollouts])).to(device)
        dones = torch.from_numpy(np.stack([r['dones'] for r in rollouts])).to(device)
        old_values = torch.from_numpy(np.stack([r['values'] for r in rollouts])).to(device)
        h_init = torch.from_numpy(np.stack([r['h_init'] for r in rollouts])).to(device)
        adv = (adv - adv_mean) / adv_std

        stats = {'policy_loss': 0.0, 'value_loss': 0.0, 'entropy': 0.0,
                 'approx_kl': 0.0, 'clipfrac': 0.0}
        n_minibatches = 0
        for _ in range(self.ppo_epochs):
            perm = torch.randperm(B, device=device)
            for start in range(0, B, self.minibatch_rollouts):
                idx = perm[start:start + self.minibatch_rollouts]
                if idx.numel() == 0:
                    continue
                mb_obs = obs[idx]
                mb_act = actions[idx]
                mb_old_logp = old_logp[idx]
                mb_adv = adv[idx]
                mb_ret = returns[idx]
                mb_dones = dones[idx]
                mb_old_v = old_values[idx]
                mb_h = h_init[idx]

                mb_B = idx.numel()
                logits_seq = []
                value_seq = []
                h = mb_h
                for t in range(T):
                    if t > 0:
                        mask = (1.0 - mb_dones[:, t - 1]).unsqueeze(-1)
                        h = h * mask
                    logits, value, h = self.net(mb_obs[:, t], h)
                    logits_seq.append(logits)
                    value_seq.append(value)
                logits_all = torch.stack(logits_seq, dim=1)
                values_all = torch.stack(value_seq, dim=1)

                dist = Categorical(logits=logits_all)
                new_logp = dist.log_prob(mb_act)
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_logp - mb_old_logp)
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - self.clip, 1.0 + self.clip) * mb_adv
                policy_loss = -torch.min(surr1, surr2).mean()

                v_clipped = mb_old_v + torch.clamp(values_all - mb_old_v,
                                                   -self.value_clip, self.value_clip)
                vloss_unclipped = (values_all - mb_ret).pow(2)
                vloss_clipped = (v_clipped - mb_ret).pow(2)
                value_loss = 0.5 * torch.max(vloss_unclipped, vloss_clipped).mean()

                loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = (mb_old_logp - new_logp).mean().item()
                    clipfrac = ((ratio - 1.0).abs() > self.clip).float().mean().item()
                stats['policy_loss'] += float(policy_loss.item())
                stats['value_loss'] += float(value_loss.item())
                stats['entropy'] += float(entropy.item())
                stats['approx_kl'] += float(approx_kl)
                stats['clipfrac'] += float(clipfrac)
                n_minibatches += 1
        n_minibatches = max(1, n_minibatches)
        for k in stats:
            stats[k] /= n_minibatches
        self.updates += 1
        return stats
