"""把 120 帧视频转成 60 帧：速度、时长、分辨率、声音都不变，原视频不改动。
第一次使用先在 PyCharm 终端运行：pip install imageio-ffmpeg
然后直接运行本脚本。想先试效果，把 TEST_SECONDS 改成 10。"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

SRC = Path("/Volumes/存储卡/DCIM/DJI_001/视频.MP4")
OUT_DIR = Path(__file__).resolve().parent   # 输出位置，默认和本脚本同一文件夹
BITRATE_M = 30                              # 码率（Mbps）：越大越清楚，文件也越大
TEST_SECONDS = 0                            # 0 = 转整段；填 10 = 只转前 10 秒


def find_ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        pass
    for p in (shutil.which("ffmpeg"), "/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        if p and Path(p).exists():
            return p
    sys.exit("没有找到 ffmpeg，请先运行：pip install imageio-ffmpeg")


def probe(ff, path):
    """返回（时长秒数, 帧率文字）。"""
    t = subprocess.run([ff, "-hide_banner", "-i", str(path)], capture_output=True, text=True,
                       encoding="utf-8", errors="replace").stderr
    d = re.search(r"Duration: (\d+):(\d+):([\d.]+)", t)
    f = re.search(r"([\d.]+) fps", t)
    if not d:
        sys.exit(f"读不了这个视频：{path}")
    return int(d[1]) * 3600 + int(d[2]) * 60 + float(d[3]), f[1] if f else "未知"


def main():
    if not SRC.exists():
        sys.exit(f"找不到视频，请确认存储卡已插好：{SRC}")
    ff = find_ffmpeg()
    total, fps = probe(ff, SRC)
    dur = min(total, TEST_SECONDS) if TEST_SECONDS else total
    need = dur * (BITRATE_M + 0.4) / 8 * 1.1 / 1000
    free = shutil.disk_usage(OUT_DIR).free / 1e9
    print(f"原视频 {fps} 帧，{total / 60:.1f} 分钟；预计输出约 {need / 1.1:.1f} GB，硬盘剩余 {free:.1f} GB")
    if free < need + 1:
        sys.exit("硬盘空间不够，请先清理，或把 OUT_DIR 改到别的硬盘。")

    enc = subprocess.run([ff, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    hw = sys.platform == "darwin" and "hevc_videotoolbox" in enc
    codec = ["-c:v", "hevc_videotoolbox", "-allow_sw", "1"] if hw else ["-c:v", "libx265", "-preset", "ultrafast"]
    print("使用 Mac 硬件编码" if hw else "没有硬件编码，改用软件编码（很慢）")

    out = OUT_DIR / f"{SRC.stem}_60fps{'_测试' if TEST_SECONDS else ''}.mp4"
    part = out.with_name(out.stem + "_未完成.mp4")
    cmd = [ff, "-y", "-hide_banner", "-loglevel", "error", "-nostats", "-progress", "pipe:1"]
    cmd += ["-hwaccel", "videotoolbox"] if hw else []
    cmd += ["-i", str(SRC), "-map", "0:v:0", "-map", "0:a:0?"]
    cmd += ["-t", str(dur)] if TEST_SECONDS else []
    cmd += ["-vf", "fps=60000/1001", *codec, "-b:v", f"{BITRATE_M}M", "-pix_fmt", "yuv420p", "-tag:v", "hvc1",
            "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-c:a", "copy", "-movflags", "+faststart", str(part)]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
    last, speed = -1, ""
    for line in p.stdout:
        key, _, val = line.strip().partition("=")
        if key == "speed":
            speed = val.strip()
        elif key == "out_time_us" and val.isdigit():
            pct = min(100, int(int(val) / 1e6 / dur * 100))
            if pct != last:
                print(f"\r进度 {pct}%  速度 {speed}   ", end="", flush=True)
                last = pct
    if p.wait() != 0:
        sys.exit("\n转换失败，请看上面的错误信息。")
    d2, f2 = probe(ff, part)
    if abs(d2 - dur) > 0.5:
        sys.exit(f"\n输出时长不对（{d2:.1f} 秒，应为 {dur:.1f} 秒），请检查：{part}")
    part.replace(out)
    print(f"\n完成：{out}\n{f2} 帧，{d2 / 60:.1f} 分钟，{out.stat().st_size / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
