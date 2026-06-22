"""Entrypoint for the MARL ViZDoom deathmatch trainer.

Configuration precedence (lowest to highest):
    built-in DEFAULTS  <  config file (--config, default config.yaml)  <  CLI flags

The implementation lives in the ``doom_marl`` package:

- ``doom_marl.config``        -- constants (actions, buttons, resolutions, ...)
- ``doom_marl.settings``      -- DEFAULTS, config-file loading, argparser
- ``doom_marl.env``           -- ``DeathmatchEnv``
- ``doom_marl.model``         -- ``RecurrentActorCritic``
- ``doom_marl.learner``       -- ``PPOLearner``
- ``doom_marl.checkpoint``    -- snapshot / weight loading helpers
- ``doom_marl.video``         -- video writing process
- ``doom_marl.wandb_logging`` -- W&B logging helpers
- ``doom_marl.workers``       -- ``actor_worker`` / ``eval_worker``
- ``doom_marl.train``         -- ``train`` / ``evaluate`` / ``bundle_results``
- ``doom_marl.cli``           -- ``main`` entrypoint
"""

from doom_marl.cli import main

if __name__ == '__main__':
    main()
