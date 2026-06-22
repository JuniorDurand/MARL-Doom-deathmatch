from collections import deque
from pathlib import Path

import cv2
import numpy as np
import vizdoom as vzd

from .config import (
    ACTIONS,
    BUTTONS,
    FRAME_SKIP,
    FRAME_STACK,
    GAME_VARS,
    MAX_REC_FRAMES,
    NUM_ACTIONS,
    OBS_RES,
    TRAIN_SCREEN_RES,
)


class DeathmatchEnv:
    def __init__(self, rank, n_players, port=5029, scenario='cig',
                 episode_minutes=4.0, frame_skip=FRAME_SKIP,
                 frame_stack=FRAME_STACK, resolution=OBS_RES,
                 screen_res=TRAIN_SCREEN_RES, record=False, max_rec=MAX_REC_FRAMES,
                 reward_kwargs=None):
        self.rank = rank
        self.frame_skip = frame_skip
        self.frame_stack = frame_stack
        self.resolution = resolution
        self.record = record
        self.max_rec = max_rec
        rk = reward_kwargs or {}
        self.frag_reward = rk.get('frag_reward', 1.0)
        self.damage_reward = rk.get('damage_reward', 0.01)
        self.damage_taken_penalty = rk.get('damage_taken_penalty', -0.005)
        self.hit_reward = rk.get('hit_reward', 0.02)
        self.item_reward = rk.get('item_reward', 0.05)
        self.health_reward = rk.get('health_reward', 0.001)
        self.death_penalty = rk.get('death_penalty', 0.5)
        self.ammo_reward = rk.get('ammo_reward', 0.005)
        self.living_bonus = rk.get('living_bonus', 0.0005)

        self.game = vzd.DoomGame()
        cfg_path = Path(vzd.scenarios_path) / f'{scenario}.cfg'
        if not cfg_path.is_file():
            raise FileNotFoundError(f'Scenario config not found: {cfg_path}')
        self.game.load_config(str(cfg_path))

        self.game.set_available_buttons(BUTTONS)
        self.game.set_available_game_variables(GAME_VARS)
        self.game.set_screen_format(vzd.ScreenFormat.RGB24)
        self.game.set_screen_resolution(screen_res)
        self.game.set_window_visible(False)
        self.game.set_console_enabled(False)
        self.game.set_mode(vzd.Mode.PLAYER)
        self.game.set_doom_skill(4)

        if rank == 0:
            self.game.add_game_args(
                f'-host {n_players} -port {port} -netmode 0 -deathmatch '
                f'+timelimit {episode_minutes} '
                '+sv_forcerespawn 1 +sv_noautoaim 1 +sv_respawnprotect 1 '
                '+sv_spawnfarthest 1 +sv_nocrouch 1 +viz_respawn_delay 2 '
                '+viz_nocheat 1 +sv_losefrag 1')
            self.game.add_game_args('+name AGENT0 +colorset 0')
        else:
            self.game.add_game_args(f'-join 127.0.0.1 -port {port}')
            self.game.add_game_args(f'+name AGENT{rank} +colorset {rank % 8}')

        self.game.init()

        self.actions = ACTIONS
        self.num_actions = NUM_ACTIONS
        self.frames = deque(maxlen=frame_stack)
        self.recorded_frames = []
        self._last = {v: 0.0 for v in GAME_VARS}

    def _var(self, var):
        try:
            return float(self.game.get_game_variable(var))
        except Exception:
            return 0.0

    def _current_screen(self):
        state = self.game.get_state()
        return state.screen_buffer if state is not None else None

    def _preprocess(self, frame):
        if frame is None:
            return np.zeros(self.resolution, dtype=np.uint8)
        frame = np.asarray(frame)
        if frame.ndim == 3:
            if frame.shape[0] == 3:
                frame = np.transpose(frame, (1, 2, 0))
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        frame = cv2.resize(frame, (self.resolution[1], self.resolution[0]),
                           interpolation=cv2.INTER_AREA)
        return frame.astype(np.uint8)

    def _grab(self):
        if len(self.recorded_frames) >= self.max_rec:
            return
        buf = self._current_screen()
        if buf is None:
            return
        buf = np.asarray(buf)
        if buf.ndim == 3 and buf.shape[0] == 3:
            buf = np.transpose(buf, (1, 2, 0))
        if buf.ndim == 3 and buf.shape[-1] >= 3:
            self.recorded_frames.append(
                np.ascontiguousarray(buf[..., :3], dtype=np.uint8).copy())

    def _snapshot_vars(self):
        return {v: self._var(v) for v in GAME_VARS}

    def start_recording(self):
        self.recorded_frames = []
        self.record = True

    def stop_recording(self):
        self.record = False
        return self.recorded_frames

    def reset(self):
        self.game.new_episode()
        self._last = self._snapshot_vars()
        frame = self._preprocess(self._current_screen())
        self.frames.clear()
        for _ in range(self.frame_stack):
            self.frames.append(frame)
        if self.record:
            self._grab()
        return np.stack(self.frames, axis=0)

    def step(self, action_idx):
        self.game.make_action(self.actions[action_idx], self.frame_skip)
        done = self.game.is_episode_finished()
        dead = self.game.is_player_dead()

        cur = self._snapshot_vars()
        d_frag = cur[vzd.GameVariable.FRAGCOUNT] - self._last[vzd.GameVariable.FRAGCOUNT]
        d_damage = cur[vzd.GameVariable.DAMAGECOUNT] - self._last[vzd.GameVariable.DAMAGECOUNT]
        d_taken = cur[vzd.GameVariable.DAMAGE_TAKEN] - self._last[vzd.GameVariable.DAMAGE_TAKEN]
        d_hit = cur[vzd.GameVariable.HITCOUNT] - self._last[vzd.GameVariable.HITCOUNT]
        d_item = cur[vzd.GameVariable.ITEMCOUNT] - self._last[vzd.GameVariable.ITEMCOUNT]
        d_health = cur[vzd.GameVariable.HEALTH] - self._last[vzd.GameVariable.HEALTH]
        d_ammo = cur[vzd.GameVariable.SELECTED_WEAPON_AMMO] - self._last[vzd.GameVariable.SELECTED_WEAPON_AMMO]

        reward = self.living_bonus
        reward += d_frag * self.frag_reward
        reward += max(0.0, d_damage) * self.damage_reward
        reward += max(0.0, d_taken) * self.damage_taken_penalty
        reward += max(0.0, d_hit) * self.hit_reward
        reward += max(0.0, d_item) * self.item_reward
        if d_health > 0:
            reward += d_health * self.health_reward
        reward += max(0.0, d_ammo) * self.ammo_reward
        if dead:
            reward -= self.death_penalty
        reward = float(np.clip(reward, -3.0, 5.0))

        self._last = cur

        if dead and not done:
            self.game.respawn_player()
            self._last = self._snapshot_vars()

        if done:
            frame = np.zeros(self.resolution, dtype=np.uint8)
        else:
            frame = self._preprocess(self._current_screen())
            if self.record:
                self._grab()
        self.frames.append(frame)
        info = {
            'frags': cur[vzd.GameVariable.FRAGCOUNT],
            'damage': cur[vzd.GameVariable.DAMAGECOUNT],
            'hits': cur[vzd.GameVariable.HITCOUNT],
            'deaths': cur[vzd.GameVariable.DEATHCOUNT],
        }
        return np.stack(self.frames, axis=0), reward, done, info

    def close(self):
        try:
            self.game.close()
        except Exception:
            pass
