import glob
import multiprocessing as mp
import os
import platform
import queue
import time
import zipfile
from collections import deque
from pathlib import Path

import numpy as np
import torch

from .checkpoint import _kill_stale
from .learner import PPOLearner
from .video import video_writer_proc
from .wandb_logging import _log_wandb_artifact, track_train
from .workers import actor_worker, eval_worker


def _spawn_worker(ctx, **kw):
    p = ctx.Process(target=actor_worker, kwargs=kw, daemon=True)
    p.start()
    return p


def train(cfg, run=None):
    save_dir = Path(cfg.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    snapshot_dir = save_dir / 'snapshots'
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    video_dir = save_dir / 'videos'
    video_dir.mkdir(parents=True, exist_ok=True)
    model_path = str(save_dir / 'policy_latest.pt')

    _kill_stale()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'torch={torch.__version__} device={device}')
    if device.type == 'cuda':
        print(f'GPU: {torch.cuda.get_device_name(0)}')
        torch.backends.cudnn.benchmark = True

    learner = PPOLearner(
        device=device, lr=cfg.lr, gamma=cfg.gamma, gae_lambda=cfg.gae_lambda,
        clip=cfg.clip, vf_coef=cfg.vf_coef, ent_coef=cfg.ent_coef,
        ppo_epochs=cfg.ppo_epochs, minibatch_rollouts=cfg.minibatch_rollouts,
    )
    if cfg.resume and os.path.isfile(cfg.resume):
        learner.load(cfg.resume)
        print(f'Resumed from {cfg.resume} at update {learner.updates}')
    learner.publish(model_path)
    learner.publish(str(snapshot_dir / 'snapshot_0000.pt'))

    ctx = mp.get_context('fork' if platform.system() != 'Windows' else 'spawn')
    rollout_q = ctx.Queue(maxsize=cfg.queue_size)
    video_q = ctx.Queue(maxsize=64)
    stop_event = ctx.Event()

    reward_kwargs = {
        'frag_reward': cfg.frag_reward,
        'damage_reward': cfg.damage_reward,
        'damage_taken_penalty': cfg.damage_taken_penalty,
        'hit_reward': cfg.hit_reward,
        'item_reward': cfg.item_reward,
        'health_reward': cfg.health_reward,
        'death_penalty': cfg.death_penalty,
        'ammo_reward': cfg.ammo_reward,
        'living_bonus': cfg.living_bonus,
    }

    video_proc = ctx.Process(target=video_writer_proc,
                             args=(video_q, stop_event, run, "train"), daemon=True)
    video_proc.start()

    n_players = cfg.n_players
    n_contrib = cfg.n_contributors
    procs = []
    ready_events = []

    for rank in range(n_players):
        contribute = rank < n_contrib
        league_prob = 0.0 if contribute else cfg.league_prob
        rev = ctx.Event()
        ready_events.append(rev)
        p = _spawn_worker(
            ctx,
            rank=rank, n_players=n_players, port=cfg.port,
            scenario=cfg.scenario, episode_minutes=cfg.episode_minutes,
            model_path=model_path, snapshot_dir=str(snapshot_dir),
            video_dir=str(video_dir), seed=cfg.seed,
            rollout_q=rollout_q, video_q=video_q, stop_event=stop_event,
            rollout_length=cfg.rollout_length, contribute=contribute,
            league_prob=league_prob, refresh_every=cfg.refresh_every,
            reward_kwargs=reward_kwargs, ready_event=rev, wandb_run=run
        )
        procs.append(p)
        role = 'CONTRIB' if contribute else f'LEAGUE(p={league_prob:.2f})'
        print(f'  spawned agent {rank} ({role})')
        if rank == 0:
            # Host opens the listen socket inside game.init(); give the cold
            # process time to import torch/cv2/vizdoom before joiners connect.
            time.sleep(6.0)
        else:
            time.sleep(0.4)

    # Barrier: every worker's ViZDoom env must come up. The host's ready_event
    # only fires after the full multiplayer handshake completes, so if any
    # joiner failed to connect we'd otherwise deadlock here forever. Detect it
    # and abort loudly instead.
    handshake_deadline = time.time() + 120
    for rank, rev in enumerate(ready_events):
        if not rev.wait(timeout=max(0.0, handshake_deadline - time.time())):
            print(f'[train] agent {rank} never initialized (multiplayer '
                  f'handshake failed); aborting.', flush=True)
            stop_event.set()
            for p in procs:
                if p.is_alive():
                    p.terminate()
            for p in procs:
                p.join(timeout=5)
            if video_proc.is_alive():
                video_proc.terminate()
            return model_path
    print('All agents connected; deathmatch underway.')

    print(f'\nGathering {cfg.rollouts_per_update} rollouts per PPO update.')
    print(f'Snapshotting every {cfg.snapshot_every} updates, '
          f'training for {cfg.total_updates} updates.\n')

    pending = []
    t_start = time.time()
    total_steps = 0
    snapshot_idx = 1
    recent_loss = deque(maxlen=20)
    recent_kl = deque(maxlen=20)
    recent_ent = deque(maxlen=20)

    try:
        while learner.updates < cfg.total_updates:
            try:
                roll = rollout_q.get(timeout=5.0)
                pending.append(roll)
                total_steps += cfg.rollout_length
            except queue.Empty:
                if not any(p.is_alive() for p in procs):
                    print('[train] all workers died; aborting', flush=True)
                    break
                continue

            if len(pending) >= cfg.rollouts_per_update:
                batch = pending[:cfg.rollouts_per_update]
                pending = pending[cfg.rollouts_per_update:]
                stats = learner.update(batch)
                recent_loss.append(stats['policy_loss'])
                recent_kl.append(stats['approx_kl'])
                recent_ent.append(stats['entropy'])
                learner.publish(model_path)

                track_train(run, step=learner.updates, train_info=stats)

                if learner.updates % cfg.log_every == 0:
                    elapsed = time.time() - t_start
                    sps = total_steps / max(elapsed, 1e-6)
                    print(
                        f'upd={learner.updates:>5} steps={total_steps:>9} '
                        f'sps={sps:6.0f} '
                        f'pi_loss={np.mean(recent_loss):+.4f} '
                        f'v_loss={stats["value_loss"]:.4f} '
                        f'ent={np.mean(recent_ent):.3f} '
                        f'kl={np.mean(recent_kl):.4f} '
                        f'clipf={stats["clipfrac"]:.2f} '
                        f'qsize={rollout_q.qsize()}',
                        flush=True)

                if learner.updates % cfg.snapshot_every == 0:
                    snap_path = snapshot_dir / f'snapshot_{snapshot_idx:04d}.pt'
                    learner.publish(str(snap_path))
                    _log_wandb_artifact(run, str(snap_path), f'snapshot_{snapshot_idx:04d}.pt', "snapshot")
                    snapshot_idx += 1
                    snaps = sorted(glob.glob(str(snapshot_dir / 'snapshot_*.pt')))
                    while len(snaps) > cfg.max_snapshots:
                        try:
                            os.remove(snaps[0])
                        except OSError:
                            pass
                        snaps = snaps[1:]
                    print(f'[snapshot] saved {snap_path.name}', flush=True)

                if learner.updates % cfg.checkpoint_every == 0:
                    learner.save(str(save_dir / 'checkpoint_latest.pt'))
                    print(f'[ckpt] update {learner.updates}', flush=True)
    finally:
        stop_event.set()
        learner.save(str(save_dir / 'checkpoint_final.pt'))
        learner.publish(model_path)
        _log_wandb_artifact(run, str(save_dir / 'checkpoint_final.pt'), "checkpoint_final", "model")
        time.sleep(1.0)
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            p.join(timeout=5)
        # if video_proc.is_alive():
        #     video_proc.terminate()
        video_proc.join(timeout=30)
        print('Training shutdown complete.')

    return model_path


def evaluate(cfg, model_path, run=None):
    print('\n========== EVALUATION PASS (1280x720) ==========')
    save_dir = Path(cfg.save_dir)
    eval_video_dir = save_dir / 'eval_videos'
    eval_video_dir.mkdir(parents=True, exist_ok=True)

    _kill_stale()

    ctx = mp.get_context('fork' if platform.system() != 'Windows' else 'spawn')
    video_q = ctx.Queue(maxsize=64)
    stop_event = ctx.Event()

    video_proc = ctx.Process(target=video_writer_proc,
                             args=(video_q, stop_event, run, "eval"), daemon=True)
    video_proc.start()

    n_players = cfg.n_players
    procs = []
    for rank in range(n_players):
        rev = ctx.Event()
        p = ctx.Process(
            target=eval_worker,
            kwargs=dict(
                rank=rank, n_players=n_players, port=cfg.eval_port,
                scenario=cfg.scenario, episode_minutes=cfg.eval_episode_minutes,
                model_path=model_path, video_dir=str(eval_video_dir),
                seed=cfg.seed + 12345, n_episodes=cfg.eval_episodes,
                video_q=video_q, stop_event=stop_event, ready_event=rev, wandb_run=run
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

    time.sleep(2.0)
    stop_event.set()
    # if video_proc.is_alive():
    #     video_proc.terminate()
    video_proc.join(timeout=30)
    print('========== EVALUATION COMPLETE ==========\n')


def bundle_results(save_dir):
    save_dir = Path(save_dir)
    out_zip = save_dir / 'doom_marl_results.zip'
    with zipfile.ZipFile(out_zip, 'w', zipfile.ZIP_DEFLATED) as z:
        for mp4 in sorted((save_dir / 'eval_videos').glob('*.mp4')):
            z.write(mp4, f'eval_videos/{mp4.name}')
        for mp4 in sorted((save_dir / 'videos').glob('*.mp4')):
            z.write(mp4, f'train_videos/{mp4.name}')
        final = save_dir / 'checkpoint_final.pt'
        if final.is_file():
            z.write(final, 'checkpoint_final.pt')
        latest = save_dir / 'policy_latest.pt'
        if latest.is_file():
            z.write(latest, 'policy_latest.pt')
    return str(out_zip)
