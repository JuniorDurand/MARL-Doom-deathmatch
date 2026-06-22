# MARL-Doom-deathmatch

Multi-agent reinforcement learning on the ViZDoom **`cig`** deathmatch map. Up to
8 agents share a single recurrent policy trained with **PPO**, optionally playing
against past versions of themselves (a self-play **league**).

## Quick start

```bash
pip install -r requirements.txt

# Train + evaluate with the defaults in config.yaml
python run.py
```

The entrypoint is [run.py](run.py); all logic lives in the `doom_marl` package.

## Configuration

Settings are resolved from three layers, in increasing order of precedence:

```
built-in DEFAULTS  <  config file (config.yaml)  <  command-line flags
```

- Built-in defaults live in `DEFAULTS` in [doom_marl/settings.py](doom_marl/settings.py).
- The config file is [config.yaml](config.yaml) by default. Use another file with
  `--config my.yaml`, or disable it entirely with `--config ""`.
- Any CLI flag (e.g. `--lr 1e-4`) overrides both.

Every key in `config.yaml` has a matching `--key` flag. Unknown keys in the
config file are rejected.

## Default behaviour (`python run.py`)

With no flags, `run.py` performs a **train → evaluate → bundle** pipeline:

1. **Training** ([`train`](doom_marl/train.py)).
2. **Evaluation** ([`evaluate`](doom_marl/train.py)) on the trained policy.
3. **Bundling** all videos and checkpoints into a results zip.

You can skip either stage with `--skip_train` or `--skip_eval`.

### Training

8 ViZDoom players are spawned on the `cig` map and play a continuous deathmatch.
Player 0 hosts the multiplayer session; the rest join it.

- **Contributors vs. league.** The first `n_contributors` players (default **5**)
  collect rollouts that train the shared policy. The remaining players (default
  **3**) are **league opponents**: each episode they have a `league_prob`
  (default **0.6**) chance of loading a random recent snapshot of the policy,
  otherwise they mirror the current policy. This provides non-stationary,
  self-improving opposition.
- **Recurrent PPO.** A single `RecurrentActorCritic` (CNN encoder + GRU) is
  optimized by [`PPOLearner`](doom_marl/learner.py). Workers run inference on CPU
  with stale weights and periodically reload the latest policy every
  `refresh_every` env steps (default **200**); the learner trains on GPU when
  available.
- **Rollouts.** Each contributor emits fixed-length rollouts of `rollout_length`
  steps (default **128**). The learner waits until `rollouts_per_update` of them
  (default **16**) are queued, then runs `ppo_epochs` (default **4**) of updates
  with `minibatch_rollouts` (default **4**) sequences per minibatch.
- **Episodes.** Each deathmatch episode lasts `episode_minutes` (default **4.0**)
  before the map resets. Training runs for `total_updates` PPO updates
  (default **4000**).

Key PPO hyperparameters (defaults): `lr=2.5e-4`, `gamma=0.99`,
`gae_lambda=0.95`, `clip=0.1`, `vf_coef=0.5`, `ent_coef=0.005`.

### Reward shaping

Per-step reward is a weighted sum of in-game deltas (defaults shown):

| Component | Key | Default |
|---|---|---|
| Frag (kill) | `frag_reward` | `1.0` |
| Damage dealt | `damage_reward` | `0.01` |
| Damage taken | `damage_taken_penalty` | `-0.005` |
| Hit landed | `hit_reward` | `0.02` |
| Item picked up | `item_reward` | `0.05` |
| Health gained | `health_reward` | `0.001` |
| Death | `death_penalty` | `0.5` (subtracted) |
| Ammo gained | `ammo_reward` | `0.005` |
| Living bonus | `living_bonus` | `0.0005` per step |

The total per-step reward is clipped to `[-3.0, 5.0]`.

### Checkpointing & outputs

Everything is written under `save_dir` (default `./doom_marl_runs/run01`):

- `policy_latest.pt` — latest weights, hot-reloaded by workers.
- `snapshots/snapshot_XXXX.pt` — periodic snapshots every `snapshot_every`
  updates (default **50**), used as league opponents; capped at `max_snapshots`
  (default **20**).
- `checkpoint_latest.pt` / `checkpoint_final.pt` — full learner state (model +
  optimizer) saved every `checkpoint_every` updates (default **100**) and at the
  end of training. Resume with `--resume path/to/checkpoint.pt`.
- `videos/` — best training gameplay clips per agent.
- `eval_videos/` — evaluation clips.
- `doom_marl_results.zip` — bundle of videos + final checkpoints.

Progress is printed every `log_every` updates (default **5**).

### Evaluation

After training (unless `--skip_eval`), the policy plays `eval_episodes`
(default **3**) deathmatch episodes of `eval_episode_minutes` (default **5.0**)
each, at a higher screen resolution, recording videos to `eval_videos/`.

### Weights & Biases (optional)

Logging is **off** unless you pass `--wandb_run_name NAME`. Set `WANDB_API_KEY`
(e.g. in a `.env` file) to enable login; episode metrics, training stats,
gameplay videos and snapshot/model artifacts are then logged.

### Common overrides

```bash
# Train without a league (all players contribute)
python run.py --league_prob 0.0 --n_contributors 8

# Shorter run, name the W&B run
python run.py --total_updates 500 --wandb_run_name smoke_test

# Only evaluate an existing checkpoint
python run.py --skip_train --resume ./doom_marl_runs/run01/checkpoint_final.pt
```

## PvP roster match

Pit several saved agents against each other. Drop `*.pt` checkpoints into
[agents/](agents) and select a PvP mode with `--mode`:

```bash
python run.py --mode pvp
```

Each checkpoint is seated as one player and a frag scoreboard is printed at the
end. This mode **skips training and evaluation**.

Use `--mode tournament` to run a pairwise round-robin (every `a vs b` 1v1) and
finish with a single all-vs-all match, printing tournament standings:

```bash
python run.py --mode tournament
```

See [agents/README.md](agents/README.md) for details (roster rules, accepted
formats, match modes, and action-selection behaviour).