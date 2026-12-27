"""时间线 → 剪映草稿 / 预览视频。"""
import json
import os
import shutil
import sys
import tempfile
import uuid
from datetime import date
from pathlib import Path

import cv2
import numpy as np

from . import ff
from .photos import imread, imwrite, list_photos, read_photo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "vendor"))


def stills(project, tl, folder):
    """准备静态素材：模糊背景、黑场、照片、红圈。返回 {名称: 路径}。"""
    folder.mkdir(parents=True, exist_ok=True)
    made = {}
    for it in tl["画面"]:
        n = it["名称"]
        if n in made or it["类"] == "视频":
            continue
        f = folder / f"{n.replace('/', '_')}.jpg"
        if it["类"] == "黑场":
            im = np.zeros((1080, 1920, 3), np.uint8)
        elif it["类"] == "照片":
            ph = list_photos(project.path(project["照片"]["文件夹"]))
            src = ph.get(it["文件"]) or project.path(it["文件"])
            if not Path(src).is_file():
                raise SystemExit(f"分镜里的照片找不到：{it['文件']}")
            im = read_photo(src)
            h, w = im.shape[:2]                            # 裁成 16:9，建筑一般在画面中间
            z = max(3840 / w, 2160 / h)
            im = cv2.resize(im, (round(w * z), round(h * z)), interpolation=cv2.INTER_AREA)
            y, x = (im.shape[0] - 2160) // 2, (im.shape[1] - 3840) // 2
            im = im[y:y + 2160, x:x + 3840]
        else:
            cand = [project.out / "2_整圈印象版.jpg", *sorted(project.out.glob("*版.jpg"))]
            s = cv2.resize(imread(next(c for c in cand if c.exists())), (480, 320), interpolation=cv2.INTER_AREA)[25:295]
            s = cv2.convertScaleAbs(cv2.GaussianBlur(s, (0, 0), 16), alpha=0.72)
            im = cv2.resize(s, (1920, 1080), interpolation=cv2.INTER_CUBIC)
        made[n] = imwrite(f, im)
    for i, it in enumerate(tl["标记"]):
        cx, cy, rx, ry = np.array(it["圈"]) * [1920, 1080, 1920, 1080]
        a = np.linspace(-1.5, -1.5 + 2 * np.pi + 0.25, 240)
        p = np.stack([cx + (rx + 10 * np.sin(a * 2)) * np.cos(a),
                      cy + (ry + 8 * np.cos(a * 3)) * np.sin(a) + 6 * np.linspace(0, 1, 240)], 1)
        im = np.zeros((1080, 1920, 4), np.uint8)
        im[..., :3] = (40, 40, 225)
        alpha = np.zeros((1080, 1920), np.uint8)
        cv2.polylines(alpha, [(p * 16).astype(np.int32)], False, 255, 11, cv2.LINE_AA, 4)
        im[..., 3] = alpha
        it["文件"] = made[f"红圈{i}"] = imwrite(folder / f"红圈{i + 1}.png", im)
    return made


def us(t):
    return int(round(t * 1e6))


def span(t, dur):
    """用首尾相减算时长，避免相邻片段因取整重叠 1 微秒。"""
    return us(t), us(t + dur) - us(t)


def _new_draft(project, name, w=1920, h=1080):
    """只新建草稿，从不覆盖已有的；重名时自动加编号。"""
    import pyJianYingDraft as jy
    root, base, i = project.drafts_root(), name, 1
    while (root / name).exists():
        i += 1
        name = f"{base}_{i}"
    return jy, root, name, jy.DraftFolder(str(root)).create_draft(name, w, h)


def _finish(root, name, script, seconds):
    script.save()
    d = root / name
    # Claude 在隔离环境里生成草稿时，写进 JSON 的路径要换成电脑上的真实路径
    real = os.environ.get("ORBIT_JY_REAL_ROOT", str(root))
    for f in d.glob("draft_*.json"):
        text = f.read_text(encoding="utf-8")
        if real != str(root):
            text = text.replace(json.dumps(str(root))[1:-1], json.dumps(real)[1:-1])
            text = text.replace(json.dumps(str(root), ensure_ascii=False)[1:-1], real)
        data = json.loads(text)
        if f.name == "draft_meta_info.json":
            sep = "\\" if "\\" in real else "/"
            data.update(draft_name=name, draft_root_path=real, draft_fold_path=f"{real}{sep}{name}",
                        tm_duration=us(seconds), draft_id=str(uuid.uuid4()).upper())
        f.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return name


def make_draft(project, tl, log=print):
    jy, root, name, sc = _new_draft(project, f"{project.name}_{date.today():%m%d}")
    try:
        return _fill(project, tl, log, jy, root, name, sc)
    except BaseException:
        shutil.rmtree(root / name, ignore_errors=True)      # 只清理这次新建、还没完成的草稿
        raise


def _fill(project, tl, log, jy, root, name, sc):
    M = root / name / "素材"
    st = stills(project, tl, M)
    R, T = jy.trange, jy.TrackType
    for kind, n in ((T.video, "主画面"), (T.video, "标记"), (T.video, "叠层"), (T.text, "字幕"), (T.audio, "配音")):
        sc.add_track(kind, n)
    copied = {}

    def local(f, new=None):
        f = Path(f)
        if f not in copied:
            copied[f] = M / (new or f.name)
            shutil.copyfile(f, copied[f])
        return str(copied[f])

    def video(track, f, src, t, dur, speed=1.0, vol=1.0):
        a, d = span(t, dur)
        s = jy.VideoSegment(jy.VideoMaterial(str(f)), R(a, d), source_timerange=R(us(src), d if speed == 1 else int(d * speed) - 3),
                            speed=speed, volume=vol)
        sc.add_segment(s, track)

    for it in tl["画面"]:
        if it["类"] == "视频" and not it.get("整段"):
            f = M / f"{it['名称']}.mp4"
            a = ff.cut(it["文件"], it["源起点"], it["时长"], f)
            video("主画面", f, a, it["起点"], it["时长"], vol=it["音量"])
            log(f"  已截取 {it['名称']}")
        elif it["类"] == "视频":
            video("主画面", local(it["文件"]), 0, it["起点"], it["时长"], vol=it["音量"])
        else:
            video("主画面", st[it["名称"]], 0, it["起点"], it["时长"])
    for it in tl["标记"]:
        video("标记", it["文件"], 0, it["起点"], it["时长"])
    for it in tl["叠层"]:
        video("叠层", local(it["文件"]), it["源起点"], it["起点"], it["时长"], it["速度"], 0.0)
    for it in tl["配音"]:
        s = jy.AudioSegment(jy.AudioMaterial(local(it["文件"])), R(*span(it["起点"], it["时长"])),
                            source_timerange=R(us(it["源起点"]), us(it["源长"])), speed=it["速度"])
        sc.add_segment(s, "配音")
    for it in tl["字幕"]:
        sc.add_segment(jy.TextSegment(it["文字"], R(*span(it["起点"], it["时长"])),
                                      style=jy.TextStyle(size=project["剪映"]["字幕字号"], align=1),
                                      border=jy.TextBorder(color=(0, 0, 0), alpha=0.8, width=18.0),
                                      clip_settings=jy.ClipSettings(transform_y=-0.86)), "字幕")
    imwrite(root / name / "draft_cover.jpg", cv2.resize(imread(next(iter(st.values()))), (960, 540)) if st else
            np.zeros((540, 960, 3), np.uint8))
    return _finish(root, name, sc, tl["总长"])


def make_voice_draft(project):
    """只含旁白文字的草稿，用来在剪映里批量朗读。"""
    lines = [t for t in dict.fromkeys(project.lines())]
    if not lines:
        raise SystemExit("分镜.yaml 里还没有旁白")
    jy, root, name, sc = _new_draft(project, f"{project.name}_配音用")
    f = root / name / "素材"
    f.mkdir()
    bg = imwrite(f / "黑场.jpg", np.zeros((1080, 1920, 3), np.uint8))
    total = us(4 * len(lines))
    sc.add_track(jy.TrackType.video, "主画面").add_track(jy.TrackType.text, "旁白")
    sc.add_segment(jy.VideoSegment(jy.VideoMaterial(str(bg)), jy.trange(0, total)), "主画面")
    for i, t in enumerate(lines):
        sc.add_segment(jy.TextSegment(t, jy.trange(us(4 * i), us(3.8)), style=jy.TextStyle(size=8.0, align=1)), "旁白")
    return _finish(root, name, sc, 4 * len(lines))


def _srt(items):
    tm = lambda x: f"{int(x // 3600):02d}:{int(x % 3600 // 60):02d}:{int(x % 60):02d},{int(x % 1 * 1000):03d}"
    return "\n".join(f"{i}\n{tm(s['起点'])} --> {tm(s['起点'] + s['时长'])}\n{s['文字']}\n" for i, s in enumerate(items, 1))


def make_preview(project, tl, out, W=1280, H=720, log=print):
    """低清预览：检查节奏、字幕和画面顺序用，不是最终成品。"""
    tmp = Path(tempfile.mkdtemp(prefix="orbit_"))
    st = stills(project, tl, tmp)
    parts, fps = [], 30
    for i, it in enumerate(tl["画面"]):
        n = round((it["起点"] + it["时长"]) * fps) - round(it["起点"] * fps)
        if it["类"] == "视频":
            f = Path(it["文件"])
            for ext in (".LRF", ".lrf"):                    # 大疆自带的低清代理，解码快很多
                if f.with_suffix(ext).exists():
                    f = f.with_suffix(ext)
                    break
            src = ["-ss", it["源起点"], "-t", it["时长"] + 0.3, "-i", f]
            snd = ff.probe(f)["audio"] and it["音量"] > 0
        else:
            src, snd = ["-loop", 1, "-framerate", fps, "-t", it["时长"] + 0.3, "-i", st[it["名称"]]], False
        p = tmp / f"{i:03d}.mkv"
        fc = (f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase:out_color_matrix=bt709:out_range=tv,"
              f"crop={W}:{H},setsar=1,fps={fps},tpad=stop=-1:stop_mode=clone,format=yuv420p[v];"
              + (f"[0:a]volume={it['音量']},aresample=48000,aformat=channel_layouts=stereo,apad[a]" if snd else "[1:a]anull[a]"))
        ff.run([*src, "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-filter_complex", fc, "-map", "[v]", "-map", "[a]",
                "-frames:v", n, "-t", f"{n / fps:.5f}", "-c:v", "libx264", "-preset", "ultrafast", "-crf", 16,
                "-c:a", "pcm_s16le", p])
        parts.append(f"file '{p.name}'")
    (tmp / "列表.txt").write_text("\n".join(parts), encoding="utf-8")
    ff.run(["-f", "concat", "-safe", 0, "-i", tmp / "列表.txt", "-c", "copy", tmp / "底.mkv"])
    log("  主画面已拼好，正在加字幕和配音…")
    inp, fc, v, k, al = ["-i", "底.mkv"], [], "0:v", 1, ["[0:a]"]
    for it in tl["标记"] + tl["叠层"]:
        f = Path(it["文件"]).resolve()
        if "速度" in it:
            inp += ["-ss", it["源起点"], "-t", it["源长"], "-i", f]
            fit = f"setpts=(PTS-STARTPTS)/{it['速度']}+{it['起点']}/TB,scale=-2:{H}"
        else:
            inp += ["-loop", 1, "-framerate", fps, "-t", it["时长"], "-i", f]
            fit = f"setpts=PTS-STARTPTS+{it['起点']}/TB,scale={W}:{H}"
        fc += [f"[{k}:v]{fit},format=yuva420p[o{k}]",
               f"[{v}][o{k}]overlay=(W-w)/2:(H-h)/2:enable='between(t,{it['起点']:.3f},{it['起点'] + it['时长'] - 0.001:.3f})'[v{k}]"]
        v, k = f"v{k}", k + 1
    for it in tl["配音"]:
        inp += ["-ss", it["源起点"], "-t", it["源长"], "-i", Path(it["文件"]).resolve()]
        fc.append(f"[{k}:a]atempo={it['速度']},aresample=48000,aformat=channel_layouts=stereo,"
                  f"adelay={int(it['起点'] * 1000)}:all=1[a{k}]")
        al.append(f"[a{k}]")
        k += 1
    (tmp / "字幕.srt").write_text(_srt(tl["字幕"]), encoding="utf-8")
    style = "FontSize=13,Outline=0.6,Shadow=0,MarginV=14" + (",FontName=PingFang SC" if sys.platform == "darwin" else "")
    mix = "".join(al) + f"amix=inputs={len(al)}:normalize=0:duration=first,alimiter=limit=0.95[ao]"

    def final(sub):
        f = [*fc, f"[{v}]subtitles=字幕.srt:force_style='{style}'[vo]" if sub else f"[{v}]null[vo]", mix]
        ff.run([*inp, "-filter_complex", ";".join(f), "-map", "[vo]", "-map", "[ao]", "-c:v", "libx264", "-preset", "veryfast",
                "-crf", 22, "-pix_fmt", "yuv420p", *ff.BT709, "-c:a", "aac", "-b:a", "160k", "-t", tl["总长"],
                "-movflags", "+faststart", Path(out).resolve()], cwd=tmp)
    try:
        final(bool(tl["字幕"]))
    except RuntimeError as e:
        if "subtitles" not in str(e):
            raise
        log("  这份 ffmpeg 不支持烧字幕，预览里先不显示字幕（剪映草稿里有）")
        final(False)
    shutil.rmtree(tmp, ignore_errors=True)
