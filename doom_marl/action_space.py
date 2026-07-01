try:
    import gymnasium as gym
except ImportError:
    import gym
from .config import ACTION_GROUPS, BUTTONS, BUTTON_INDEX, GROUP_SIZES


def multi_discrete_to_button_vector(group_choices: list[int]) -> list[float]:
    """
    group_choices: e.g. [1, 2, 1, 0] meaning
        movement=forward, turn=turn_right, attack=fire, speed=noop
 
    Returns a binary vector of length len(BUTTONS), in the exact order
    ViZDoom expects for game.make_action().
    """
    vec = [0.0] * len(BUTTONS)
    for group, choice in zip(ACTION_GROUPS, group_choices):
        for button in group[choice]:
            vec[BUTTON_INDEX[button]] = 1.0
    return vec
 
 
def make_action_space():
    """gym MultiDiscrete space matching GROUP_SIZES, for your policy's action head."""
    return gym.spaces.MultiDiscrete(GROUP_SIZES)