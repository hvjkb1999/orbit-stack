"""配音：剪映朗读（可用“曼波讲故事”等剪映专属音色）或 edge-tts（全自动，但音色不同）。"""
import difflib
import json
import shutil
import tarfile
import urllib.request
import zlib
from pathlib import Path

import numpy as np

from . import ff

MODEL = "sherpa-onnx-paraformer-zh-small-2024-03-09"
MODEL_URL = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{MODEL}.tar.bz2"
CACHE = Path.home() / ".cache" / "orbit-stack"


def table(project):
    f = project.voice_dir / "配音表.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def _save(project, rows):
    old = table(project)
    old.update(rows)
    (project.voice_dir / "配音表.json").write_text(json.dumps(old, ensure_ascii=False, indent=1), encoding="utf-8")


def voiced(path):
    """返回（总长, 开始出声, 结束出声）。"""
    x = ff.audio(path)
    i = np.where(np.abs(x) > 0.01)[0]
    if not len(i):
        raise SystemExit(f"这个配音文件没有声音：{path}")
    return round(len(x) / 16000, 3), round(i[0] / 16000, 3), round(i[-1] / 16000, 3)


def guess_seconds(text):
    """还没有配音时，按字数估计时长，方便先排节奏。"""
    return max(0.8, len(text.replace(" ", "")) * 0.185)


def make_edge(project, log=print):
    try:
        import asyncio
        import edge_tts
    except ImportError:
        raise SystemExit("缺少 edge-tts，请先运行：pip install edge-tts")
    project.voice_dir.mkdir(exist_ok=True)
    have, rows = table(project), {}
    for i, t in enumerate(project.lines(), 1):
        if t in have:
            continue
        f = project.voice_dir / f"edge_{i:02d}_{zlib.crc32(t.encode()):08x}.mp3"
        asyncio.run(edge_tts.Communicate(t, project["配音"]["音色"]).save(str(f)))
        d, a, b = voiced(f)
        rows[t] = dict(文件=f.name, 总长=d, 开始=a, 结束=b)
        log(f"  已配音：{t}")
    _save(project, rows)


def _recognizer(log):
    try:
        import sherpa_onnx
    except ImportError:
        return None
    d = CACHE / MODEL
    if not (d / "tokens.txt").exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        f = CACHE / "model.tar.bz2"
        log("  第一次使用，下载中文语音识别模型（约 78 MB）…")
        try:
            urllib.request.urlretrieve(MODEL_URL, f)
            with tarfile.open(f) as t:
                base = CACHE.resolve()
                for m in t.getmembers():
                    if not (base / m.name).resolve().is_relative_to(base) or m.issym() or m.islnk():
                        raise SystemExit("模型压缩包内容异常，已停止")
                t.extractall(CACHE)
            f.unlink()
        except OSError as e:
            log(f"  模型下载失败（{e}），改用生成顺序匹配")
            return None
    return sherpa_onnx.OfflineRecognizer.from_paraformer(
        paraformer=str(d / "model.int8.onnx"), tokens=str(d / "tokens.txt"), num_threads=4)


def collect(project, folder, log=print):
    """把剪映生成的朗读文件收进项目，并和每句旁白对上号。"""
    lines = [t for t in dict.fromkeys(project.lines())]
    files = [f for f in Path(folder).iterdir() if f.suffix.lower() in (".wav", ".mp3", ".m4a") and f.stat().st_size > 1000]
    files.sort(key=lambda f: (f.stat().st_mtime_ns, f.name))
    if len(files) < len(lines):
        raise SystemExit(f"旁白有 {len(lines)} 句，但只找到 {len(files)} 个朗读文件。请确认剪映里全部生成完，并已返回首页保存。")
    info = [voiced(f) for f in files]
    rec = _recognizer(log)
    if rec:
        heard = []
        for f in files:
            s = rec.create_stream()
            s.accept_waveform(16000, ff.audio(f))
            rec.decode_stream(s)
            heard.append(s.result.text.replace(" ", ""))
        S = np.array([[difflib.SequenceMatcher(None, a.replace(" ", ""), h).ratio() for h in heard] for a in lines])
        pick, used = {}, set()
        for i, j in sorted(np.ndindex(S.shape), key=lambda x: -S[x]):
            if i not in pick and j not in used:
                pick[i] = j
                used.add(j)
        for i, t in enumerate(lines):
            if S[i, pick[i]] < 0.45:
                log(f"  请听一下这句对不对：“{t}” 识别成了 “{heard[pick[i]]}”")
    else:
        if len(files) != len(lines):
            raise SystemExit("朗读文件比旁白多，需要语音识别才能对上号，请运行：pip install sherpa-onnx")
        pick = {i: i for i in range(len(lines))}
        r = np.corrcoef([len(t.replace(" ", "")) for t in lines], [b - a for _, a, b in info])[0, 1]
        if len(lines) > 4 and r < 0.8:
            raise SystemExit("按生成顺序对不上旁白，请运行 pip install sherpa-onnx 后重试")
    project.voice_dir.mkdir(exist_ok=True)
    rows = {}
    for i, t in enumerate(lines):
        f, (d, a, b) = files[pick[i]], info[pick[i]]
        name = f"剪映_{i + 1:02d}{'.mp3' if f.read_bytes()[:3] == b'ID3' or f.read_bytes()[0] == 0xFF else f.suffix}"
        shutil.copyfile(f, project.voice_dir / name)
        rows[t] = dict(文件=name, 总长=d, 开始=a, 结束=b)
    _save(project, rows)
    return len(rows)
