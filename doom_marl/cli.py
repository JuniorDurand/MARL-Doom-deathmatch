import os
import time
from pathlib import Path

from dotenv import load_dotenv

from .checkpoint import _kill_stale
from .pvp import run_pvp
from .settings import build_argparser, parse_config
from .train import evaluate, train
from .wandb_logging import _init_wandb

load_dotenv()


__all__ = ['build_argparser', 'parse_config', 'main']


def main():
    cfg = parse_config()
    run = _init_wandb(cfg)

    if cfg.mode in ('pvp', 'tournament'):
        run_pvp(cfg, run=run)
    
    if cfg.mode in ('train', 'resume', 'evaluate'):
        assert 2 <= cfg.n_players <= 8, 'cig scenario seats 2..8 players.'
        assert 1 <= cfg.n_contributors <= cfg.n_players

        save_dir = Path(cfg.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        model_path = str(save_dir / 'checkpoint_latest.pt')


        if cfg.mode in ('train', 'resume'):
            model_path = train(cfg, run=run)

        if cfg.mode in ('evaluate'):
            eval_source = cfg.resume if os.path.isfile(model_path) else model_path
            evaluate(cfg, eval_source, run=run)

    time.sleep(0.5)
    _kill_stale()
    return