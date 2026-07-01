import os
import queue
import random
import time
import numpy as np
import torch
from torch.distributions import Categorical
from .checkpoint import _pick_snapshot, _try_load_state
from .config import (
    GROUP_SIZES,
    EVAL_REC_FRAMES,
    EVAL_SCREEN_RES,
    FRAME_STACK,
    MAX_REC_FRAMES,
    OBS_RES,
    TRAIN_SCREEN_RES,
)
from .env import DeathmatchEnv
from .model import RecurrentActorCritic
from .wandb_logging import track_eval_episode, track_train_episode


NUM_ACTION_GROUPS = len(GROUP_SIZES)


def actor_worker(rank, n_players, port, scenario, episode_minutes,
                  model_path, snapshot_dir, video_dir, seed,
                  rollout_q, video_q, stop_event,
                  rollout_length, contribute, league_prob, refresh_every,
                  ready_event=None, wandb_run=None):
    random.seed(seed + rank * 1000)
    np.random.seed(seed + rank * 1000)
    torch.manual_seed(seed + rank * 1000)
    torch.set_num_threads(1)

    try:
        env = DeathmatchEnv(rank=rank, n_players=n_players, port=port,
                             scenario=scenario, episode_minutes=episode_minutes,
                             screen_res=TRAIN_SCREEN_RES, record=True,
                             max_rec=MAX_REC_FRAMES)
    except Exception as exc:
        print(f'[agent {rank}] env init failed: {exc}', flush=True)
        if ready_event is not None:
            ready_event.set()
        return
    if ready_event is not None:
        ready_event.set()

    net = RecurrentActorCritic().eval()
    loaded_mtime = None
    best_frags = -1.0
    video_path = os.path.join(video_dir, f'agent{rank}_best.mp4')

    def reload_latest():
        nonlocal loaded_mtime
        if not os.path.isfile(model_path):
            return False
        try:
            mtime = os.path.getmtime(model_path)
            if mtime != loaded_mtime:
                mt = _try_load_state(net, model_path)
                if mt is not None:
                    loaded_mtime = mt
                    return True
        except Exception:
            return False

    state = env.reset()
    h = net.init_hidden(1)
    using_league = False
    step = 0
    ep_reward = 0.0
    chosen = None

    obs_buf = np.zeros((rollout_length, FRAME_STACK, *OBS_RES), dtype=np.uint8)
    act_buf = np.zeros((rollout_length, NUM_ACTION_GROUPS), dtype=np.int64)
    lp_buf = np.zeros(rollout_length, dtype=np.float32)
    rew_buf = np.zeros(rollout_length, dtype=np.float32)
    done_buf = np.zeros(rollout_length, dtype=np.float32)
    val_buf = np.zeros(rollout_length, dtype=np.float32)
    h_init = h.squeeze(0).detach().cpu().numpy().copy()
    rollout_step = 0
    ep_count = 0

    try:
        while not stop_event.is_set():
            if step % refresh_every == 0 and not using_league:
                reload_latest()

            with torch.no_grad():
                obs_t = torch.from_numpy(np.asarray(state)).unsqueeze(0).float()
                # CHANGED: replaced manual Categorical(logits=logits) with
                # model.act(), which handles sampling + summed log_prob
                # across all action groups internally.
                action_t, logp_t, value_t, h_new = net.act(obs_t, h)
                action_np = action_t.squeeze(0).cpu().numpy()  # shape (NUM_ACTION_GROUPS,)
                logp = float(logp_t.item())
                v = float(value_t.item())

            next_state, reward, done, info = env.step(action_np)

            if contribute and not using_league:
                obs_buf[rollout_step] = state
                act_buf[rollout_step] = action_np
                lp_buf[rollout_step] = logp
                rew_buf[rollout_step] = reward
                done_buf[rollout_step] = float(done)
                val_buf[rollout_step] = v
                rollout_step += 1

                if rollout_step == rollout_length:
                    with torch.no_grad():
                        ns_t = torch.from_numpy(np.asarray(next_state)).unsqueeze(0).float()
                        h_for_bootstrap = h_new * (1.0 - float(done))
                        _, last_v, _ = net(ns_t, h_for_bootstrap)
                        last_value = float(last_v.item())
                    payload = {
                        'obs': obs_buf.copy(),
                        'actions': act_buf.copy(),
                        'logprobs': lp_buf.copy(),
                        'rewards': rew_buf.copy(),
                        'dones': done_buf.copy(),
                        'values': val_buf.copy(),
                        'h_init': h_init.copy(),
                        'last_value': last_value,
                        'last_done': float(done),
                        'rank': rank,
                    }
                    try:
                        rollout_q.put(payload, timeout=2.0)
                    except queue.Full:
                        pass
                    rollout_step = 0
                    h_init = h_new.squeeze(0).detach().cpu().numpy().copy()

            if done:
                h = net.init_hidden(1)
            else:
                h = h_new
            state = next_state
            step += 1
            ep_reward += reward

            if done:
                ep_count += 1
                frags = info.get('frags', 0.0)
                frames = env.stop_recording()
                chosen_id = -1 if chosen is None else int(chosen.split("_")[-1].split(".")[0])
                ep_info = {
                    "reward": ep_reward,
                    "using_league": int(using_league),
                    "contribute": int(contribute),
                    "league_snapshot": int(chosen_id),
                    **info
                }

                track_train_episode(wandb_run, rank, ep_count, ep_info)

                if frags > best_frags and frames:
                    best_frags = frags
                    if video_q is not None:
                        try:
                            video_q.put_nowait((rank, video_path, frames, float(frags), float(ep_reward)))
                        except queue.Full:
                            pass
                if league_prob > 0.0 and random.random() < league_prob:
                    chosen = _pick_snapshot(snapshot_dir)
                    if chosen is not None:
                        _try_load_state(net, chosen)
                        using_league = True
                    else:
                        using_league = False
                        reload_latest()
                else:
                    using_league = False
                    chosen = None
                    reload_latest()
                ep_reward = 0.0
                rollout_step = 0
                h_init = np.zeros_like(h_init)
                env.start_recording()
                state = env.reset()
    except Exception as exc:
        print(f'[agent {rank}] stopped: {exc}', flush=True)
    finally:
        env.close()


def eval_worker(rank, n_players, port, scenario, episode_minutes,
                model_path, video_dir, seed, n_episodes,
                video_q, stop_event, ready_event=None, wandb_run=None):
    random.seed(seed + rank * 7919)
    np.random.seed(seed + rank * 7919)
    torch.manual_seed(seed + rank * 7919)
    torch.set_num_threads(1)

    try:
        env = DeathmatchEnv(rank=rank, n_players=n_players, port=port,
                             scenario=scenario, episode_minutes=episode_minutes,
                             screen_res=EVAL_SCREEN_RES, record=True,
                             max_rec=EVAL_REC_FRAMES)
    except Exception as exc:
        print(f'[eval {rank}] env init failed: {exc}', flush=True)
        if ready_event is not None:
            ready_event.set()
        return
    
    if ready_event is not None:
        ready_event.set()

    net = RecurrentActorCritic().eval()
    _try_load_state(net, model_path)

    best_per_agent = -1.0
    try:
        for ep in range(n_episodes):
            env.start_recording()
            state = env.reset()
            h = net.init_hidden(1)
            done = False
            ep_reward = 0.0
            while not done and not stop_event.is_set():
                with torch.no_grad():
                    obs_t = torch.from_numpy(np.asarray(state)).unsqueeze(0).float()
                    # deterministic=True -> argmax per group; 
                    # deterministic=False -> sample per group.
                    explore = random.random() < 0.04
                    action_t, _, _, h = net.act(obs_t, h, deterministic=not explore)
                    action_np = action_t.squeeze(0).cpu().numpy()

                state, reward, done, info = env.step(action_np)
                ep_reward += reward
            frags = float(info.get('frags', 0.0))
            frames = env.stop_recording()
            info["reward"] = ep_reward
            track_eval_episode(wandb_run, rank, ep, info)
            if frames:
                path = os.path.join(video_dir, f'eval_agent{rank}_ep{ep}_frags{int(frags)}.mp4')
                if video_q is not None:
                    try:
                        video_q.put_nowait((rank, path, frames, frags, ep_reward))
                    except queue.Full:
                        pass
            print(f'[eval {rank}] ep {ep} frags={frags:.0f} reward={ep_reward:.2f}', flush=True)
            time.sleep(0.2)
    except Exception as exc:
        print(f'[eval {rank}] stopped: {exc}', flush=True)
    finally:
        env.close()
