import os
import time
from pathlib import Path

from dotenv import load_dotenv

from .checkpoint import _kill_stale
from .pvp import run_pvp
from .settings import build_argparser, parse_config
from .train import bundle_results, evaluate, train
from .wandb_logging import _init_wandb

load_dotenv()

"""
TODO
Trocar o nome da run do wandb para algo mais identificável, tipo "doom_marl_run_no_league"
Botar o arg de league_prob como 0.0 para rodar sem league, e talvez um "league_only" que desliga os contribs e deixa só os league workers.

> python run.py --league_prob 0.0 --n_contributors 8 --wandb_run_name "doom_marl_run_no_league"

TODO
Analisar como a mudança da matriz de acões impacta no problema. E outras formas de decode de acões, tipo usar o esquema de botões do vizdoom (que é mais esparso mas talvez mais fácil de aprender).
"""

__all__ = ['build_argparser', 'parse_config', 'main']


def main():
    cfg = parse_config()

    if cfg.mode in ('pvp', 'tournament'):
        run = _init_wandb(cfg)
        run_pvp(cfg, run=run)
        time.sleep(0.5)
        _kill_stale()
        return

    assert 2 <= cfg.n_players <= 8, 'cig scenario seats 2..8 players.'
    assert 1 <= cfg.n_contributors <= cfg.n_players

    save_dir = Path(cfg.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    model_path = str(save_dir / 'policy_latest.pt')

    run = _init_wandb(cfg)

    if not cfg.skip_train:
        model_path = train(cfg, run=run)

    if not cfg.skip_eval:
        eval_source = model_path if os.path.isfile(model_path) else (cfg.resume or model_path)
        evaluate(cfg, eval_source, run=run)

    bundle = bundle_results(cfg.save_dir)
    print(f'\nBundle written: {bundle}')

    # kill ViZDoom orphan process
    time.sleep(0.5)
    _kill_stale()
