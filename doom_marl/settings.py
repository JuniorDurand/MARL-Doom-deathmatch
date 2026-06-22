import argparse
from pathlib import Path

try:
    import yaml
except ImportError:
    yaml = None

# Single source of truth for every tunable. CLI flags and config files are
# merged on top of these, in increasing order of precedence:
#   DEFAULTS  <  config file  <  command-line args
DEFAULTS = {
    'scenario': 'cig',
    'n_players': 8,
    'n_contributors': 5,
    'league_prob': 0.6,
    'port': 5029,
    'eval_port': 5039,
    'episode_minutes': 4.0,
    'eval_episode_minutes': 5.0,
    'total_updates': 4000,
    'rollout_length': 128,
    'rollouts_per_update': 16,
    'queue_size': 64,
    'ppo_epochs': 4,
    'minibatch_rollouts': 4,
    'lr': 2.5e-4,
    'gamma': 0.99,
    'gae_lambda': 0.95,
    'clip': 0.1,
    'vf_coef': 0.5,
    'ent_coef': 0.005,
    'refresh_every': 200,
    'save_dir': './doom_marl_runs/run01',
    'log_every': 5,
    'snapshot_every': 50,
    'checkpoint_every': 100,
    'max_snapshots': 20,
    'resume': None,
    'seed': 42,
    'frag_reward': 1.0,
    'damage_reward': 0.01,
    'damage_taken_penalty': -0.005,
    'hit_reward': 0.02,
    'item_reward': 0.05,
    'health_reward': 0.001,
    'death_penalty': 0.5,
    'ammo_reward': 0.005,
    'living_bonus': 0.0005,
    'skip_train': False,
    'skip_eval': False,
    'eval_episodes': 3,
    'wandb_run_name': None,
    # --- Run mode: 'train' | 'pvp' | 'tournament' ---
    'mode': 'train',
    # --- PvP roster match ---
    'agents_dir': './agents',
    'pvp_port': 5049,
    'pvp_episodes': 100,
}


def load_config_file(path):
    """Load a YAML/JSON config file into a dict. Returns {} when path is None."""
    if path is None:
        return {}
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Config file not found: {path}')
    text = path.read_text()
    if path.suffix.lower() in ('.yaml', '.yml'):
        if yaml is None:
            raise RuntimeError(
                'PyYAML is required to read YAML config files. '
                'Install it with `pip install pyyaml`.')
        data = yaml.safe_load(text) or {}
    else:
        import json
        data = json.loads(text) if text.strip() else {}
    if not isinstance(data, dict):
        raise ValueError(f'Config file {path} must define a mapping at the top level.')
    unknown = set(data) - set(DEFAULTS)
    if unknown:
        raise ValueError(f'Unknown config keys in {path}: {sorted(unknown)}')
    return data


def build_argparser():
    p = argparse.ArgumentParser(
        description='8-agent MARL ViZDoom deathmatch (recurrent PPO + league).')
    # Only explicitly-passed flags land in the namespace; everything else is
    # SUPPRESS-ed so we can layer config-file values underneath CLI overrides.
    p.add_argument('--config', type=str, default='config.yaml',
                   help='Path to a YAML/JSON config file with default values '
                        '(CLI flags override it). Pass "" to disable.')
    p.add_argument('--scenario', type=str)
    p.add_argument('--n_players', type=int,
                   help='Total ViZDoom players (max 8 for cig map).')
    p.add_argument('--n_contributors', type=int,
                   help='Players whose rollouts train the policy; rest are league opponents.')
    p.add_argument('--league_prob', type=float,
                   help='Per-episode chance a league worker loads a fresh snapshot.')
    p.add_argument('--port', type=int)
    p.add_argument('--eval_port', type=int)
    p.add_argument('--episode_minutes', type=float)
    p.add_argument('--eval_episode_minutes', type=float)
    p.add_argument('--total_updates', type=int)
    p.add_argument('--rollout_length', type=int)
    p.add_argument('--rollouts_per_update', type=int)
    p.add_argument('--queue_size', type=int)
    p.add_argument('--ppo_epochs', type=int)
    p.add_argument('--minibatch_rollouts', type=int)
    p.add_argument('--lr', type=float)
    p.add_argument('--gamma', type=float)
    p.add_argument('--gae_lambda', type=float)
    p.add_argument('--clip', type=float)
    p.add_argument('--vf_coef', type=float)
    p.add_argument('--ent_coef', type=float)
    p.add_argument('--refresh_every', type=int,
                   help='Worker weight reload cadence (in env steps).')
    p.add_argument('--save_dir', type=str)
    p.add_argument('--log_every', type=int)
    p.add_argument('--snapshot_every', type=int)
    p.add_argument('--checkpoint_every', type=int)
    p.add_argument('--max_snapshots', type=int)
    p.add_argument('--resume', type=str)
    p.add_argument('--seed', type=int)
    p.add_argument('--frag_reward', type=float)
    p.add_argument('--damage_reward', type=float)
    p.add_argument('--damage_taken_penalty', type=float)
    p.add_argument('--hit_reward', type=float)
    p.add_argument('--item_reward', type=float)
    p.add_argument('--health_reward', type=float)
    p.add_argument('--death_penalty', type=float)
    p.add_argument('--ammo_reward', type=float)
    p.add_argument('--living_bonus', type=float)
    p.add_argument('--skip_train', action='store_true', default=None,
                   help='Skip training and only run evaluation on --resume.')
    p.add_argument('--skip_eval', action='store_true', default=None)
    p.add_argument('--eval_episodes', type=int)
    p.add_argument('--wandb_run_name', type=str)
    p.add_argument('--mode', choices=('train', 'pvp', 'tournament'),
                   help="Run mode: 'train' (train + evaluate), 'pvp' (single "
                        'all-vs-all match between checkpoints in --agents_dir), '
                        "or 'tournament' (pairwise round-robin then all-vs-all).")
    p.add_argument('--agents_dir', type=str,
                   help='Folder containing *.pt agents to seat in the PvP match.')
    p.add_argument('--pvp_port', type=int)
    p.add_argument('--pvp_episodes', type=int)
    return p


def parse_config(argv=None):
    """Resolve the final config from DEFAULTS, an optional config file and CLI args."""
    args = build_argparser().parse_args(argv)
    cli_overrides = {k: v for k, v in vars(args).items()
                     if k != 'config' and v is not None}

    config_path = args.config if args.config else None
    file_values = load_config_file(config_path)

    merged = {**DEFAULTS, **file_values, **cli_overrides}
    return argparse.Namespace(**merged)
