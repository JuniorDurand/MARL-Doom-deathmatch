from collections import deque
from pathlib import Path

import cv2
import numpy as np
import vizdoom as vzd

from .config import (
    GROUP_SIZES,   # NEW: e.g. [5, 3, 2, 2] -- replaces NUM_ACTIONS/ACTIONS
    BUTTONS,
    FRAME_SKIP,
    FRAME_STACK,
    GAME_VARS,
    MAX_REC_FRAMES,
    OBS_RES,
    TRAIN_SCREEN_RES,
)

from .action_space import multi_discrete_to_button_vector


class DeathmatchEnv:
    def __init__(self, rank, n_players, port=5029, scenario='cig',
                 episode_minutes=4.0, frame_skip=FRAME_SKIP,
                 frame_stack=FRAME_STACK, resolution=OBS_RES,
                 screen_res=TRAIN_SCREEN_RES, record=False, max_rec=MAX_REC_FRAMES,
                 reward_fn=None):
        self.rank = rank
        self.frame_skip = frame_skip
        self.frame_stack = frame_stack
        self.resolution = resolution
        self.record = record
        self.max_rec = max_rec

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

        # REMOVED: self.actions = ACTIONS / self.num_actions = NUM_ACTIONS
        # The flat action table is gone -- action_idx is now a sequence of
        # per-group indices (e.g. [1, 0, 1, 0]) converted to a button vector
        # via multi_discrete_to_button_vector() at step() time.
        self.action_group_sizes = GROUP_SIZES
        self.frames = deque(maxlen=frame_stack)
        self.recorded_frames = []
        self.last_gamestate = {v: 0.0 for v in GAME_VARS}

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
        self.last_gamestate = self._snapshot_vars()
        frame = self._preprocess(self._current_screen())
        self.frames.clear()
        for _ in range(self.frame_stack):
            self.frames.append(frame)
        if self.record:
            self._grab()
        return np.stack(self.frames, axis=0)

    def fired(self, action):
        # Assuming the attack button is in the last group and is the first button in that group
        attack_group_idx = len(self.action_group_sizes) - 1
        return action[attack_group_idx] == 0  # Index 0 corresponds to "fire" in the attack group

    def pick_environment_changes(self, fired):
        '''
        Returns a dict of changes in the environment since the last call to
        this function. The changes are computed based on the difference between
        the current game state and the last recorded game state.
        '''

        current_gamestate = self._snapshot_vars()

        dead = self.game.is_player_dead()
        d_frag = current_gamestate[vzd.GameVariable.FRAGCOUNT] - self.last_gamestate[vzd.GameVariable.FRAGCOUNT]
        d_damage = current_gamestate[vzd.GameVariable.DAMAGECOUNT] - self.last_gamestate[vzd.GameVariable.DAMAGECOUNT]
        d_taken = current_gamestate[vzd.GameVariable.DAMAGE_TAKEN] - self.last_gamestate[vzd.GameVariable.DAMAGE_TAKEN]
        d_hit = current_gamestate[vzd.GameVariable.HITCOUNT] - self.last_gamestate[vzd.GameVariable.HITCOUNT]
        d_item = current_gamestate[vzd.GameVariable.ITEMCOUNT] - self.last_gamestate[vzd.GameVariable.ITEMCOUNT]
        d_health = current_gamestate[vzd.GameVariable.HEALTH] - self.last_gamestate[vzd.GameVariable.HEALTH]
        d_deaths = current_gamestate[vzd.GameVariable.DEATHCOUNT] - self.last_gamestate[vzd.GameVariable.DEATHCOUNT]
        total_ammo = sum([
            current_gamestate[vzd.GameVariable.AMMO2],
            current_gamestate[vzd.GameVariable.AMMO3],
            current_gamestate[vzd.GameVariable.AMMO4],
            current_gamestate[vzd.GameVariable.AMMO5],
        ])

        last_total_ammo = sum([
            self.last_gamestate[vzd.GameVariable.AMMO2],
            self.last_gamestate[vzd.GameVariable.AMMO3],
            self.last_gamestate[vzd.GameVariable.AMMO4],
            self.last_gamestate[vzd.GameVariable.AMMO5],
        ])
        d_total_ammo = total_ammo - last_total_ammo
        d_ammo = max(0, d_total_ammo)

        suicide = int(d_deaths > 0 and d_frag < 0)
        kills = max(0, d_frag)
        wasted_shot = int(fired and d_hit <= 0) 

        self.last_gamestate = current_gamestate

        changes = {
            'd_frag': d_frag,
            'd_damage': d_damage,
            'd_taken': d_taken,
            'd_hit': d_hit,
            'd_item': d_item,
            'd_health': d_health,
            'd_ammo': d_ammo,
            'step_deaths': d_deaths,
            'suicide': suicide,
            'kills': kills,
            'dead': dead,
            'wasted_shot': wasted_shot
        }
        return changes


    def reward_fn(self, changes):
        """
        Baseline reward function that returns the reward as is from the environment.
        """

        reward_weights = {
            'frag_reward': 1.0,
            'damage_reward': 0.01,
            'damage_taken_penalty': -0.005,
            'hit_reward': 0.02,
            'item_reward': 0.05,
            'health_reward': 0.001,
            'death_penalty': -0.5,
            'ammo_reward': 0.005,
            'living_bonus': 0.0005,
            'wasted_shots': -0.01,
            'suicide_penalty': -0.5
        }

        reward = reward_weights['living_bonus']
        reward += changes['d_frag'] * reward_weights['frag_reward']
        reward += max(0.0, changes['d_damage']) * reward_weights['damage_reward']
        reward += max(0.0, changes['d_taken']) * reward_weights['damage_taken_penalty']
        reward += max(0.0, changes['d_hit']) * reward_weights['hit_reward']
        reward += max(0.0, changes['d_item']) * reward_weights['item_reward']
        reward += max(0.0, changes['wasted_shot']) * reward_weights['wasted_shots']
        reward += max(0.0, changes['d_ammo']) * reward_weights['ammo_reward']
        
        if changes['d_health'] > 0:
            reward += changes['d_health'] * reward_weights['health_reward']
        if changes['dead']:
            reward += reward_weights['death_penalty']
        if changes['suicide']:
            reward += reward_weights['suicide_penalty']
        reward = float(np.clip(reward, -3.0, 5.0))
        return reward



    def step(self, action):
        '''
        action: sequence of per-group indices, e.g. [1, 0, 1, 0] meaning
        [movement=forward, turn=noop, attack=fire, speed=noop]. Converted to
        the binary button vector ViZDoom expects before make_action(). This
        is the only structural change from your original step() -- it took
        a flat action_idx into self.actions before; now it takes the
        multi-discrete group indices directly.
        '''
        button_vec = multi_discrete_to_button_vector(list(action))
        self.game.make_action(button_vec, self.frame_skip)
        done = self.game.is_episode_finished()
        fired = self.fired(action)
        changes = self.pick_environment_changes(fired)
        reward = self.reward_fn(changes)

        if changes['dead']:
            self.game.respawn_player()
            self.last_gamestate = self._snapshot_vars()

        if done:
            frame = np.zeros(self.resolution, dtype=np.uint8)
        else:
            frame = self._preprocess(self._current_screen())
            if self.record:
                self._grab()

        self.frames.append(frame)
        info = {
            'frags': self.last_gamestate[vzd.GameVariable.FRAGCOUNT],
            'damage': self.last_gamestate[vzd.GameVariable.DAMAGECOUNT],
            'hits': self.last_gamestate[vzd.GameVariable.HITCOUNT],
            'cumulative_deaths': self.last_gamestate[vzd.GameVariable.DEATHCOUNT],
            'step_deaths': changes['step_deaths'],
            'suicides': changes['suicide'],
            'kills': changes['kills'],
            'wasted_shots': changes['wasted_shot']
        }
        return np.stack(self.frames, axis=0), reward, done, info

    def close(self):
        try:
            self.game.close()
        except Exception:
            pass