import glob
import os
import platform
import random
import time

import torch


def _kill_stale():
    if platform.system() != 'Windows':
        os.system('pkill -9 -f vizdoom > /dev/null 2>&1')
        time.sleep(1.5)


def _try_load_state(net, path):
    try:
        ckpt = torch.load(path, map_location='cpu')
        net.load_state_dict(ckpt['model'] if 'model' in ckpt else ckpt)
        return os.path.getmtime(path)
    except Exception:
        return None


def _pick_snapshot(snapshot_dir):
    snaps = sorted(glob.glob(os.path.join(snapshot_dir, 'snapshot_*.pt')))
    if not snaps:
        return None
    pool = snaps[-10:] if len(snaps) > 10 else snaps
    return random.choice(pool)
