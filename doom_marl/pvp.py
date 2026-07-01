"""Player-vs-player deathmatch between a roster of saved agents.

Drop ``*.pt`` checkpoints into the ``agents`` directory (configurable via
``--agents_dir``) and run::

    python run.py --mode pvp         # single all-vs-all match
    python run.py --mode tournament  # pairwise round-robin + all-vs-all

Each checkpoint is seated as one ViZDoom player; they fight a deathmatch and a
frag scoreboard is printed at the end.
"""

import csv
import itertools
import json
import multiprocessing as mp
import os
import platform
import queue
import random
import time
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

from .checkpoint import _kill_stale, _try_load_state
from .config import EVAL_REC_FRAMES, EVAL_SCREEN_RES
from .env import DeathmatchEnv
from .model import RecurrentActorCritic
from .video import video_writer_proc
from .wandb_logging import (
    log_pvp_artifact,
    track_pvp_image,
    track_pvp_match,
    track_tournament,
)

AGENT_GLOBS = ('*.pt', '*.pth')

# Per-step probability of sampling a stochastic action from the policy instead
# of taking the greedy argmax. A small amount of noise keeps matches from
# collapsing into identical deterministic loops while still showcasing each
# agent's learned behaviour. Mirrors the value used during evaluation.
PVP_SAMPLE_PROB = 0.04


def discover_agents(agents_dir):
    """Return a sorted list of (name, path) for every checkpoint in agents_dir."""
    agents_dir = Path(agents_dir)
    if not agents_dir.is_dir():
        raise FileNotFoundError(
            f'Agents directory not found: {agents_dir}. '
            f'Create it and drop *.pt checkpoints inside.')
    paths = []
    for pattern in AGENT_GLOBS:
        paths.extend(agents_dir.glob(pattern))
    paths = sorted({p.resolve() for p in paths})
    if not paths:
        raise FileNotFoundError(
            f'No agent checkpoints (*.pt) found in {agents_dir}.')
    return [(p.stem, str(p)) for p in paths]


def pvp_worker(rank, n_players, port, scenario, episode_minutes,
               model_path, agent_name, video_dir, seed, n_episodes,
               video_q, result_q, stop_event,
               match_tag='match', ready_event=None):
    random.seed(seed + rank * 7919)
    np.random.seed(seed + rank * 7919)
    torch.manual_seed(seed + rank * 7919)
    torch.set_num_threads(1)

    try:
        env = DeathmatchEnv(rank=rank, n_players=n_players, port=port,
                            scenario=scenario, episode_minutes=episode_minutes,
                            screen_res=EVAL_SCREEN_RES, record=True,
                            max_rec=EVAL_REC_FRAMES, reward_kwargs=None)
    except Exception as exc:
        print(f'[pvp {rank}:{agent_name}] env init failed: {exc}', flush=True)
        if ready_event is not None:
            ready_event.set()
        return

    if ready_event is not None:
        ready_event.set()

    net = RecurrentActorCritic().eval()
    if _try_load_state(net, model_path) is None:
        print(f'[pvp {rank}:{agent_name}] failed to load {model_path}', flush=True)

    best_frag = -np.inf

    cumulative_data = {
        'frags': 0.0,
        'kills': 0.0,
        'suicides': 0.0,
        'deaths': 0.0,
        'reward': 0.0,
    }
    try:
        for ep in range(n_episodes):
            episode_data = {
                'frags': 0.0,
                'kills': 0.0,
                'suicides': 0.0,
                'deaths': 0.0,
                'reward': 0.0,
            }
            env.start_recording()
            state = env.reset()
            h = net.init_hidden(1)
            done = False
            ep_reward = 0.0
            while not done and not stop_event.is_set():
                with torch.no_grad():
                    obs_t = torch.from_numpy(np.asarray(state)).unsqueeze(0).float()
                    logits, _, h = net(obs_t, h)
                    action = int(logits.argmax(dim=1).item())

                state, reward, done, info = env.step(action)

                # These variables need to be kept per step
                episode_data['reward'] += reward
                episode_data['kills'] += float(info.get('kills', 0.0))
                episode_data['suicides'] += float(info.get('suicides', 0.0))
                episode_data['deaths'] += float(info.get('d_deaths', 0.0))
                
                # These are per episode and can be overwritten
                episode_data['frags'] = float(info.get('frags', 0.0))
                
            cumulative_data['frags'] += episode_data['frags']
            cumulative_data['deaths'] += episode_data['deaths']
            cumulative_data['reward'] += episode_data['reward']
            cumulative_data['kills'] += episode_data['kills']
            cumulative_data['suicides'] += episode_data['suicides']
            frames = env.stop_recording()

            # If the agent has the current best frag count, save the video with a descriptive filename and log it to W&B. This allows us to easily review the best-performing episodes after the match.
            frags = episode_data['frags']
            if frames and frags > best_frag:
                best_frag = frags
                path = os.path.join(
                    video_dir,
                    f'pvp_{match_tag}_{rank:02d}_{agent_name}_ep{ep}_frags{int(frags)}.mp4')
                if video_q is not None:
                    try:
                        video_q.put_nowait((rank, path, frames, frags, ep_reward))
                    except queue.Full:
                        pass
            print(f'[pvp {rank}:{agent_name}] ep {ep} frags={frags:.0f} '
                  f'kills={episode_data["kills"]:.0f} '
                  f'suicides={episode_data["suicides"]:.0f} '
                  f'deaths={episode_data["deaths"]:.0f} '
                  f'reward={episode_data["reward"]:.2f}', flush=True)
            time.sleep(0.2)
    except Exception as exc:
        print(f'[pvp {rank}:{agent_name}] stopped: {exc}', flush=True)
    finally:
        if result_q is not None:
            try:
                result_q.put_nowait({
                    'rank': rank,
                    'agent': agent_name,
                    'frags': cumulative_data['frags'],
                    'deaths': cumulative_data['deaths'],
                    'reward': cumulative_data['reward'],
                    'kills': cumulative_data['kills'],
                    'suicides': cumulative_data['suicides'],
                    'episodes': n_episodes,
                })
            except queue.Full:
                pass
        env.close()


def _print_scoreboard(results, title='PVP SCOREBOARD'):
    if not results:
        print('[pvp] no results collected.', flush=True)
        return
    ordered = sorted(results, key=lambda r: r['frags'], reverse=True)
    width = max(len(r['agent']) for r in ordered)
    bar = '=' * (max(len(title) + 2, 47))
    print(f'\n{bar}')
    print(f'{title}')
    print(f'{"#":>2}  {"agent":<{width}}  {"frags":>7}  {"deaths":>7}  '
          f'{"K/D":>6}  {"reward":>9}')
    for i, r in enumerate(ordered, 1):
        kd = r['frags'] / r['deaths'] if r['deaths'] > 0 else r['frags']
        print(f'{i:>2}  {r["agent"]:<{width}} {r["kills"]:>7.0f} {r["suicides"]:>7.0f} {r["frags"]:>7.0f}  '
              f'{r["deaths"]:>7.0f}  {kd:>6.2f}  {r["reward"]:>9.2f}')
    print(f'{bar}\n')


def _run_match(cfg, roster, run, video_dir, match_tag):
    """Seat ``roster`` agents in one deathmatch and return their results."""
    n_players = len(roster)
    _kill_stale()

    ctx = mp.get_context('fork' if platform.system() != 'Windows' else 'spawn')
    video_q = ctx.Queue(maxsize=64)
    result_q = ctx.Queue(maxsize=max(2, n_players))
    stop_event = ctx.Event()

    video_proc = ctx.Process(target=video_writer_proc,
                             args=(video_q, stop_event, run, f'pvp_{match_tag}'),
                             daemon=True)
    video_proc.start()

    procs = []
    for rank, (name, path) in enumerate(roster):
        rev = ctx.Event()
        p = ctx.Process(
            target=pvp_worker,
            kwargs=dict(
                rank=rank, n_players=n_players, port=cfg.pvp_port,
                scenario=cfg.scenario, episode_minutes=cfg.eval_episode_minutes,
                model_path=path, agent_name=name, video_dir=str(video_dir),
                seed=cfg.seed + 54321, n_episodes=cfg.pvp_episodes,
                video_q=video_q, result_q=result_q, stop_event=stop_event,
                match_tag=match_tag, ready_event=rev,
            ),
            daemon=True,
        )
        p.start()
        procs.append(p)
        if rank == 0:
            time.sleep(2.5)
        else:
            time.sleep(0.4)

    for p in procs:
        p.join()

    results = []
    while True:
        try:
            results.append(result_q.get_nowait())
        except queue.Empty:
            break

    time.sleep(2.0)
    stop_event.set()
    video_proc.join(timeout=30)
    return results


def _new_standing(name):
    return {'agent': name, 'frags': 0.0, 'deaths': 0.0, 'reward': 0.0,
            'wins': 0, 'losses': 0, 'draws': 0, 'matches': 0}


def _print_tournament_standings(standings):
    ordered = sorted(standings.values(),
                     key=lambda s: (s['wins'], s['frags']), reverse=True)
    width = max(len(s['agent']) for s in ordered)
    bar = '=' * (max(len('TOURNAMENT STANDINGS') + 2, 64))
    print(f'\n{bar}')
    print('TOURNAMENT STANDINGS (pairwise round-robin)')
    print(f'{"#":>2}  {"agent":<{width}}  {"W":>3}  {"L":>3}  {"D":>3}  '
          f'{"matches":>7}  {"frags":>7}  {"deaths":>7}')
    for i, s in enumerate(ordered, 1):
        print(f'{i:>2}  {s["agent"]:<{width}}  {s["wins"]:>3}  {s["losses"]:>3}  '
              f'{s["draws"]:>3}  {s["matches"]:>7}  {s["frags"]:>7.0f}  '
              f'{s["deaths"]:>7.0f}')
    print(f'{bar}\n')


def _write_csv(path, columns, rows):
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c) for c in columns})


def _persist_results(save_dir, payload, prefix):
    """Dump match/tournament results to timestamped JSON (+ CSV scoreboards)."""
    results_dir = Path(save_dir) / 'pvp_results'
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    base = results_dir / f'{prefix}_{stamp}'

    with open(f'{base}.json', 'w') as f:
        json.dump(payload, f, indent=2)

    if prefix == 'tournament':
        _write_csv(f'{base}_standings.csv',
                   ['agent', 'wins', 'losses', 'draws', 'matches',
                    'frags', 'deaths', 'reward'],
                   sorted(payload['standings'],
                          key=lambda s: (s['wins'], s['frags']), reverse=True))
        _write_csv(f'{base}_pairwise.csv',
                   ['match', 'agent_a', 'frags_a', 'agent_b', 'frags_b', 'winner'],
                   payload['pairwise'])
        _write_csv(f'{base}_all_vs_all.csv',
                   ['agent', 'frags', 'deaths', 'reward', 'episodes'],
                   sorted(payload['all_vs_all'],
                          key=lambda r: r['frags'], reverse=True))
    else:
        _write_csv(f'{base}.csv',
                   ['agent', 'frags', 'deaths', 'reward', 'episodes'],
                   sorted(payload['results'],
                          key=lambda r: r['frags'], reverse=True))
    print(f'[pvp] results saved to {base}.json', flush=True)
    return str(base)


def _build_frag_matrix(roster, pair_records):
    """Antisymmetric frag-differential matrix: M[i, j] = frags_i - frags_j."""
    names = [name for name, _ in roster]
    index = {name: i for i, name in enumerate(names)}
    n = len(names)
    mat = np.full((n, n), np.nan, dtype=np.float64)
    for rec in pair_records:
        a, b = rec['agent_a'], rec['agent_b']
        if a not in index or b not in index:
            continue
        diff = float(rec['frags_a']) - float(rec['frags_b'])
        i, j = index[a], index[b]
        mat[i, j] = diff
        mat[j, i] = -diff
    return names, mat


def _save_heatmap(names, mat, path):
    """Render the frag-differential matrix to a PNG. Returns path or None."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('[pvp] matplotlib not installed, skipping heatmap', flush=True)
        return None

    n = len(names)
    finite = mat[np.isfinite(mat)]
    vmax = float(np.abs(finite).max()) if finite.size else 1.0
    vmax = max(vmax, 1.0)

    fig, ax = plt.subplots(figsize=(max(4, 0.9 * n + 2), max(3.5, 0.9 * n + 1.5)))
    im = ax.imshow(np.ma.masked_invalid(mat), cmap='RdBu',
                   vmin=-vmax, vmax=vmax, aspect='equal')
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel('opponent (j)')
    ax.set_ylabel('agent (i)')
    ax.set_title('Head-to-head frag differential (frags_i - frags_j)')
    for i in range(n):
        for j in range(n):
            v = mat[i, j]
            if np.isfinite(v):
                ax.text(j, i, f'{v:+.0f}', ha='center', va='center',
                        fontsize=8,
                        color='white' if abs(v) > 0.6 * vmax else 'black')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='frag differential')
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return str(path)


def _bundle_pvp_results(save_dir, run=None):
    """Zip pvp_results + pvp_videos and optionally log them as a W&B artifact."""
    save_dir = Path(save_dir)
    results_dir = save_dir / 'pvp_results'
    video_dir = save_dir / 'pvp_videos'
    out_zip = results_dir / 'pvp_bundle.zip'
    results_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(out_zip, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(results_dir.glob('*')):
            if f.is_file() and f.name != out_zip.name:
                z.write(f, f'pvp_results/{f.name}')
        if video_dir.is_dir():
            for mp4 in sorted(video_dir.glob('*.mp4')):
                z.write(mp4, f'pvp_videos/{mp4.name}')

    log_pvp_artifact(run, [str(out_zip)], name='pvp_results')
    print(f'[pvp] bundle written: {out_zip}', flush=True)
    return str(out_zip)



def _run_tournament(cfg, roster, run, video_dir):
    """Run every 1v1 pairing (round-robin), then a final all-vs-all match."""
    standings = {name: _new_standing(name) for name, _ in roster}
    pairs = list(itertools.combinations(roster, 2))
    pair_records = []

    print(f'\n--- Pairwise round-robin: {len(pairs)} matches ---')
    for idx, (a, b) in enumerate(pairs, 1):
        tag = f'pair_{idx:03d}_{a[0]}_vs_{b[0]}'
        print(f'\n[pair {idx}/{len(pairs)}] {a[0]} vs {b[0]}')
        results = _run_match(cfg, [a, b], run, video_dir, tag)
        track_pvp_match(run, tag, results)
        by_name = {r['agent']: r for r in results}

        for name in (a[0], b[0]):
            r = by_name.get(name)
            if r is None:
                continue
            s = standings[name]
            s['frags'] += r['frags']
            s['deaths'] += r['deaths']
            s['reward'] += r['reward']
            s['matches'] += 1

        ra, rb = by_name.get(a[0]), by_name.get(b[0])
        if ra is not None and rb is not None:
            if ra['frags'] > rb['frags']:
                standings[a[0]]['wins'] += 1
                standings[b[0]]['losses'] += 1
                winner = a[0]
            elif rb['frags'] > ra['frags']:
                standings[b[0]]['wins'] += 1
                standings[a[0]]['losses'] += 1
                winner = b[0]
            else:
                standings[a[0]]['draws'] += 1
                standings[b[0]]['draws'] += 1
                winner = 'draw'
            pair_records.append({
                'match': tag, 'agent_a': a[0], 'frags_a': ra['frags'],
                'agent_b': b[0], 'frags_b': rb['frags'], 'winner': winner,
            })
            print(f'  result: {a[0]}={ra["frags"]:.0f} frags, '
                  f'{b[0]}={rb["frags"]:.0f} frags -> '
                  f'{winner if winner != "draw" else "draw"}')
        _print_scoreboard(results, title=f'1v1: {a[0]} vs {b[0]}')

    _print_tournament_standings(standings)

    print('\n--- Final all-vs-all match ---')
    final_results = _run_match(cfg, roster, run, video_dir, 'allvsall')
    track_pvp_match(run, 'allvsall', final_results)
    _print_scoreboard(final_results, title='ALL-VS-ALL SCOREBOARD')

    standings_list = list(standings.values())
    track_tournament(run, standings_list, final_results, pair_records)

    payload = {
        'standings': standings_list,
        'pairwise': pair_records,
        'all_vs_all': final_results,
    }
    base = _persist_results(cfg.save_dir, payload, 'tournament')

    names, mat = _build_frag_matrix(roster, pair_records)
    heatmap_path = _save_heatmap(names, mat, f'{base}_frag_matrix.png')
    if heatmap_path is not None:
        track_pvp_image(run, 'tournament/frag_matrix', heatmap_path,
                        caption='Head-to-head frag differential')

    _bundle_pvp_results(cfg.save_dir, run)
    return payload


def run_pvp(cfg, run=None):
    print('\n========== PVP DEATHMATCH ==========')
    roster = discover_agents(cfg.agents_dir)

    max_seats = 8
    if len(roster) > max_seats:
        print(f'[pvp] {len(roster)} agents found; cig seats {max_seats}. '
              f'Using the first {max_seats}.', flush=True)
        roster = roster[:max_seats]
    if len(roster) < 2:
        raise ValueError('PvP needs at least 2 agent checkpoints.')

    n_players = len(roster)
    save_dir = Path(cfg.save_dir)
    pvp_video_dir = save_dir / 'pvp_videos'
    pvp_video_dir.mkdir(parents=True, exist_ok=True)

    print(f'Roster ({n_players} agents):')
    for rank, (name, path) in enumerate(roster):
        print(f'  player {rank}: {name}  ({path})')

    if cfg.mode == 'tournament':
        out = _run_tournament(cfg, roster, run, pvp_video_dir)
        print('========== PVP COMPLETE ==========\n')
        return out

    results = _run_match(cfg, roster, run, pvp_video_dir, 'allvsall')
    track_pvp_match(run, 'allvsall', results)
    _print_scoreboard(results)
    _persist_results(cfg.save_dir, {'results': results}, 'match')
    _bundle_pvp_results(cfg.save_dir, run)
    print('========== PVP COMPLETE ==========\n')
    return results
