import os
import queue

import numpy as np

from .config import VIDEO_FPS
from .wandb_logging import save_gameplay


def _save_video(frames, path, fps=VIDEO_FPS):
    try:
        import imageio
    except ImportError:
        print('[video] imageio not installed, skipping', flush=True)
        return False
    if not frames:
        return False
    clean, shape0 = [], None
    for f in frames:
        a = np.asarray(f, dtype=np.uint8)
        if a.ndim != 3 or a.shape[-1] < 3:
            continue
        a = np.ascontiguousarray(a[..., :3])
        if shape0 is None:
            shape0 = a.shape
        if a.shape != shape0:
            continue
        clean.append(a)
    if not clean:
        return False
    tmp = path + '.tmp.mp4'
    try:
        imageio.mimsave(tmp, clean, fps=fps, codec='libx264', quality=9,
                        macro_block_size=1,
                        output_params=['-pix_fmt', 'yuv420p',
                                       '-preset', 'medium',
                                       '-crf', '18'])
        os.replace(tmp, path)
        return True
    except Exception as exc:
        print(f'[video] save failed: {exc}', flush=True)
        return False


def video_writer_proc(video_q, stop_event, run=None, prefix="train"):
    while not stop_event.is_set():
        try:
            rank, path, frames, frags, ep_reward = video_q.get(timeout=1.0)
        except queue.Empty:
            continue
        ok = _save_video(frames, path)
        if ok:
            print(f'[video] agent{rank} frags={frags:.0f} reward={ep_reward:.2f} -> {os.path.basename(path)}',
                  flush=True)
            save_gameplay(run, rank, path, prefix)
