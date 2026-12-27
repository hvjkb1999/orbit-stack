"""用快门声找出每张照片在第一视角视频里的时间，剪辑时可以直接挑镜头。"""
import numpy as np

from . import ff


def onset(x, rate=16000, hop=0.01):
    """高频能量的突增曲线：快门声是短促的高频声。"""
    n = int(rate * hop)
    d = np.diff(x, prepend=x[:1])
    d = np.diff(d, prepend=d[:1])                       # 二阶差分相当于高通
    e = np.sqrt((d[:len(d) // n * n].reshape(-1, n) ** 2).mean(1) + 1e-12)
    e = np.log(e)
    k = 30
    pad = np.pad(e, (k, 0), mode="edge")
    base = np.convolve(pad, np.ones(k) / k, "valid")[:len(e)]
    return np.clip(e - base, 0, 3)


def find_offset(video, times, log=print):
    """times：每张照片相对第一张的秒数。返回（每张照片在视频里的秒数, 可信度）。"""
    x = ff.audio(video)
    o, hop = onset(x), 0.01
    t = np.asarray(times, float)
    # 照片时间只精确到 1 秒，所以每张在 1 秒窗口内取最强的一下
    win = int(1 / hop)
    pad = np.pad(o, (0, win), constant_values=0)
    peak = np.lib.stride_tricks.sliding_window_view(pad, win)[:len(o)].max(1)
    lo, hi = -t[-1], len(o) * hop
    offs = np.arange(lo, hi, 0.05)
    idx = np.round((offs[:, None] + t[None]) / hop).astype(int)
    ok = (idx >= 0) & (idx < len(peak))
    enough = ok.sum(1) >= max(5, 0.3 * len(t))
    score = np.where(enough, (np.where(ok, peak[np.clip(idx, 0, len(peak) - 1)], 0).sum(1)) / np.maximum(ok.sum(1), 1), -1)
    score = score - np.where(enough, 0.6 * (1 - ok.mean(1)), 0)
    b = int(score.argmax())
    far = abs(offs - offs[b]) > 1.5
    good = score[enough & far]
    z = float((score[b] - good.mean()) / (good.std() + 1e-9)) if len(good) else 0.0
    out = []
    for ti in t:
        i = int(round((offs[b] + ti) / hop))
        seg = o[max(i, 0):max(i + win, 0)] if i < len(o) else []
        out.append(round((max(i, 0) + int(np.argmax(seg))) * hop, 2) if len(seg) else None)
    return out, z
