# Agents roster (PvP)

Drop trained policy checkpoints here as `*.pt` (or `*.pth`) files, then run:

```bash
python run.py --mode pvp
```

## How it works

- Every `*.pt` file in this folder is loaded as **one player** in a ViZDoom
  deathmatch (the `cig` map seats up to **8** players).
- Filenames become the agent's display name on the scoreboard, so name them
  clearly, e.g. `league_v3.pt`, `no_league_baseline.pt`, `checkpoint_final.pt`.
- At least **2** checkpoints are required; if more than 8 are present, only the
  first 8 (alphabetical) are seated.

## Accepted checkpoint formats

Either of the formats produced during training works:

- a raw `state_dict`, or
- a dict containing a `"model"` key (e.g. `policy_latest.pt`, `checkpoint_final.pt`,
  `snapshots/snapshot_XXXX.pt`).

## Match modes

The run mode is selected with `--mode` (or `mode:` in `config.yaml`):

- `--mode pvp` runs a single **all-vs-all** deathmatch with the whole roster and
  prints one frag scoreboard.
- `--mode tournament` runs a **pairwise round-robin** first — every `a vs b`
  pairing (1v1) — and **finishes with a single all-vs-all** match:

```bash
python run.py --mode tournament
```

Tournament mode prints a per-pairing scoreboard, running **tournament standings**
(wins / losses / draws ranked by wins then frags, where each 1v1 is won by the
higher frag count), and finally the all-vs-all scoreboard. With `n` agents this
runs `n*(n-1)/2` 1v1 matches plus 1 all-vs-all match.

## Useful options

```bash
# More rounds and a different roster folder
python run.py --mode pvp --pvp_episodes 5 --agents_dir ./agents

# Round-robin + all-vs-all tournament
python run.py --mode tournament
```

## Action selection during PvP

Agents act **greedily** (they pick the most likely action, `argmax` over the
policy) on most steps. On a small fraction of steps (~4%, fixed in
`doom_marl/pvp.py` as `PVP_SAMPLE_PROB`) they instead **sample** an action from
the policy distribution. This injects a little exploration noise so matches
don't collapse into identical deterministic loops while still reflecting each
agent's learned behaviour. The value is intentionally not exposed as a CLI flag;
adjust `PVP_SAMPLE_PROB` directly if you need fully deterministic (`0.0`) or
more stochastic play.

Recorded match videos are written to `<save_dir>/pvp_videos/` and a frag
scoreboard is printed when the match finishes.

## Results & logging

Every PvP/tournament run writes results to `<save_dir>/pvp_results/`:

- `tournament_<timestamp>.json` (or `match_<timestamp>.json`) — full structured
  results.
- CSV scoreboards: `_standings.csv`, `_pairwise.csv`, `_all_vs_all.csv` (single
  matches get a single `.csv`).
- `tournament_<timestamp>_frag_matrix.png` — a **head-to-head frag-differential
  heatmap**. Cell `(i, j)` is `frags_i - frags_j` from their 1v1 (blue = agent
  `i` won, red = lost); the matrix is antisymmetric with a blank diagonal. This
  reveals non-transitive ("rock-paper-scissors") dynamics that a single ranked
  table hides.
- `pvp_bundle.zip` — all of the above plus the match videos, in one archive.

When `--wandb_run_name` is set, the standings, pairwise results and all-vs-all
board are logged as **W&B Tables**, the heatmap as a **W&B Image**, the champion
and all-vs-all winner as run **summary** values, and `pvp_bundle.zip` as a
versioned **W&B artifact**.
