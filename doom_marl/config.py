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

GAME_VARS = [
    vzd.GameVariable.FRAGCOUNT,
    vzd.GameVariable.HEALTH,
    vzd.GameVariable.ARMOR,
    vzd.GameVariable.DAMAGECOUNT,
    vzd.GameVariable.DAMAGE_TAKEN,
    vzd.GameVariable.HITCOUNT,
    vzd.GameVariable.ITEMCOUNT,
    vzd.GameVariable.DEATHCOUNT,
    vzd.GameVariable.AMMO2,
    vzd.GameVariable.AMMO3,
    vzd.GameVariable.AMMO4,
    vzd.GameVariable.AMMO5,
]

MOVEMENT_GROUP = [
    [],                         # 0: noop
    [vzd.Button.MOVE_FORWARD],  # 1
    [vzd.Button.MOVE_BACKWARD], # 2
    [vzd.Button.MOVE_LEFT],     # 3: strafe left
    [vzd.Button.MOVE_RIGHT],    # 4: strafe right
]
 
TURN_GROUP = [
    [],                         # 0: noop
    [vzd.Button.TURN_LEFT],     # 1
    [vzd.Button.TURN_RIGHT],    # 2
]
 
ATTACK_GROUP = [
    [],                         # 0: noop
    [vzd.Button.ATTACK],        # 1
]
 
SPEED_GROUP = [
    [],                         # 0: noop
    [vzd.Button.SPEED],         # 1: sprint
]
 
ACTION_GROUPS = [MOVEMENT_GROUP, TURN_GROUP, ATTACK_GROUP, SPEED_GROUP]
GROUP_SIZES = [len(g) for g in ACTION_GROUPS]  # -> [5, 3, 2, 2]
BUTTONS = [
    vzd.Button.MOVE_FORWARD,
    vzd.Button.MOVE_BACKWARD,
    vzd.Button.MOVE_LEFT,
    vzd.Button.MOVE_RIGHT,
    vzd.Button.TURN_LEFT,
    vzd.Button.TURN_RIGHT,
    vzd.Button.ATTACK,
    vzd.Button.SPEED,
]
BUTTON_INDEX = {b: i for i, b in enumerate(BUTTONS)}
 
 