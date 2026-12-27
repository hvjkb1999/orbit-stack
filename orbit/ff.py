"""ffmpeg 小工具。没装 ffmpeg 时使用 imageio-ffmpeg 自带的那份。"""
import re
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

BT709 = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]


@lru_cache
def exe():
    for p in (shutil.which("ffmpeg"), "/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        if p and Path(p).exists():
            return p
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise SystemExit("没有找到 ffmpeg，请先运行：pip install imageio-ffmpeg")


def run(args, **kw):
    p = subprocess.run([exe(), "-y", "-hide_banner", "-v", "error", *map(str, args)], capture_output=True, **kw)
    if p.returncode:
        raise RuntimeError("ffmpeg 出错：" + p.stderr.decode("utf-8", "replace")[-1500:])
    return p.stdout


@lru_cache(maxsize=256)
def probe(path):
    t = subprocess.run([exe(), "-hide_banner", "-i", str(path)], capture_output=True).stderr.decode("utf-8", "replace")
    d = re.search(r"Duration: (\d+):(\d+):([\d.]+)", t)
    if not d:
        raise SystemExit(f"读不了这个文件：{path}")
    v = re.search(r"Video: (\w+).*?, (\d{2,5})x(\d{2,5})", t)
    f = re.search(r"([\d.]+) fps", t)
    return dict(dur=int(d[1]) * 3600 + int(d[2]) * 60 + float(d[3]), codec=v[1] if v else None,
                w=int(v[2]) if v else 0, h=int(v[3]) if v else 0, fps=float(f[1]) if f else 0, audio="Audio:" in t)


def audio(path, rate=16000, ss=None, t=None):
    """解码成单声道 float32 数组。"""
    import numpy as np
    a = (["-ss", ss] if ss is not None else []) + (["-t", t] if t is not None else [])
    return np.frombuffer(run([*a, "-i", path, "-vn", "-ac", 1, "-ar", rate, "-f", "f32le", "-"]), np.float32)


def keyframe_before(path, t):
    """返回 t 之前最近的关键帧时间：无损截取时，片段会从这里开始。"""
    out = run(["-ss", f"{t:.3f}", "-copyts", "-i", path, "-map", "0:v:0", "-c", "copy", "-frames:v", 1,
               "-f", "framecrc", "-"]).decode()
    tb = re.search(r"#tb 0: (\d+)/(\d+)", out)
    pts = [l for l in out.splitlines() if l and not l.startswith("#")][0].split(",")[2]
    return int(pts) * int(tb[1]) / int(tb[2])


def cut(src, a, dur, out):
    """无损截取一段，返回 a 在新片段里的位置（秒）。"""
    k = min(keyframe_before(src, a), a)
    tag = ["-tag:v", "hvc1"] if probe(src)["codec"] == "hevc" else []
    run(["-ss", f"{k + 0.002:.4f}", "-i", src, "-map", "0:v:0", "-map", "0:a:0?", "-t", f"{a - k + dur + 1:.3f}",
         "-c", "copy", *tag, "-map_metadata", "-1", "-write_tmcd", "0", out])
    return a - k


class Writer:
    """逐帧写 H.264（输入 BGR uint8）。"""

    def __init__(self, path, w, h, fps, crf=16, preset="veryfast"):
        self.p = subprocess.Popen(
            [exe(), "-y", "-hide_banner", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
             "-r", str(fps), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264",
             "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p", *BT709, "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE)
        self.n = 0

    def write(self, bgr, times=1):
        import cv2
        b = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).tobytes()
        for _ in range(times):
            self.p.stdin.write(b)
        self.n += times

    def close(self):
        self.p.stdin.close()
        if self.p.wait():
            raise RuntimeError("写视频失败，请看上面的 ffmpeg 错误")
