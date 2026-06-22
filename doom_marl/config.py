import vizdoom as vzd

OBS_RES = (84, 84)
FRAME_STACK = 4
FRAME_SKIP = 4
HIDDEN_SIZE = 256
VIDEO_FPS = max(1, round(35 / FRAME_SKIP))
MAX_REC_FRAMES = 400
EVAL_REC_FRAMES = 800

TRAIN_SCREEN_RES = vzd.ScreenResolution.RES_256X144
EVAL_SCREEN_RES = vzd.ScreenResolution.RES_640X360

WANDB_PROJECT = "ViZDoom-marl-ippo"

BUTTONS = [
    vzd.Button.ATTACK,
    vzd.Button.SPEED,
    vzd.Button.MOVE_FORWARD,
    vzd.Button.MOVE_BACKWARD,
    vzd.Button.TURN_LEFT,
    vzd.Button.TURN_RIGHT,
    vzd.Button.MOVE_LEFT,
    vzd.Button.MOVE_RIGHT,
    vzd.Button.SELECT_NEXT_WEAPON,
]

ACTIONS = [
    [0, 0, 1, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 1, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 1, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 1, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 1, 0],
    [0, 0, 1, 0, 1, 0, 0, 0, 0],
    [0, 0, 1, 0, 0, 1, 0, 0, 0],
    [0, 1, 1, 0, 0, 0, 0, 0, 0],
    [0, 1, 1, 0, 1, 0, 0, 0, 0],
    [0, 1, 1, 0, 0, 1, 0, 0, 0],
    [1, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 0, 1, 0, 0, 0, 0, 0, 0],
    [1, 0, 0, 1, 0, 0, 0, 0, 0],
    [1, 0, 0, 0, 0, 0, 1, 0, 0],
    [1, 0, 0, 0, 0, 0, 0, 1, 0],
    [1, 0, 0, 0, 1, 0, 0, 0, 0],
    [1, 0, 0, 0, 0, 1, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 1],
]
NUM_ACTIONS = len(ACTIONS)

GAME_VARS = [
    vzd.GameVariable.FRAGCOUNT,
    vzd.GameVariable.HEALTH,
    vzd.GameVariable.ARMOR,
    vzd.GameVariable.DAMAGECOUNT,
    vzd.GameVariable.DAMAGE_TAKEN,
    vzd.GameVariable.HITCOUNT,
    vzd.GameVariable.ITEMCOUNT,
    vzd.GameVariable.SELECTED_WEAPON_AMMO,
    vzd.GameVariable.DEATHCOUNT,
]
