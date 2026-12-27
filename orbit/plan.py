"""把分镜、配音和素材排成一条时间线。剪映草稿和预览视频都从这条时间线生成。"""
from . import ff, voice

FPS = 30
LEAD, TAIL = 0.15, 0.2          # 每段旁白前后留的空


def fr(t):
    return round(t * FPS) / FPS


def build(project):
    vo, sp, gap = voice.table(project), project["配音"]["语速"], project["配音"]["停顿"]
    if project["配音"]["方式"] == "无":
        vo = {}
    tl = dict(画面=[], 叠层=[], 标记=[], 配音=[], 字幕=[], 总长=0.0, 段=[])
    orbit = project.read("延时时长.json")
    finals = project.read("片尾素材.json", [])
    missing, t, no = [], 0.0, 0

    def say(lines, t0):
        for s in lines:
            m = vo.get(s)
            if m:
                a = max(0.0, m["开始"] - 0.04)
                src = min(m["总长"], m["结束"] + 0.08) - a
                L = src / sp
                tl["配音"].append(dict(文件=project.voice_dir / m["文件"], 源起点=a, 源长=src, 起点=t0, 时长=L, 速度=sp))
            else:
                missing.append(s)
                L = voice.guess_seconds(s) / sp
            tl["字幕"].append(dict(文字=s, 起点=t0, 时长=L + gap - 0.02))
            t0 += L + gap
        return t0

    for i, s in enumerate(project.storyboard(), 1):
        kind, lines = s["类型"], s.get("旁白", [])
        end = say(lines, t + LEAD) + TAIL if lines else t
        low = {"延时": 5.0, "叠加": 5.0, "黑场": 2.1, "照片": 2.0, "视频": 1.5}.get(kind, 0)
        end = fr(max(end, t + float(s.get("最短秒", low))))
        L = end - t
        if kind == "视频":
            shots = s["镜头"]
            total, q = sum(c.get("占比", 1) for c in shots), t
            for j, c in enumerate(shots):
                no += 1
                src = project.path(c.get("文件") or project["视频"]["文件"])
                if not (c.get("文件") or project["视频"]["文件"]) or not src.is_file():
                    raise SystemExit(f"找不到视频：{src}\n请检查存储卡是否插好，以及 项目.yaml 里“视频”的“文件”路径")
                e = end if j == len(shots) - 1 else fr(q + L * c.get("占比", 1) / total)
                if c["开始"] + e - q > ff.probe(src)["dur"]:
                    raise SystemExit(f"第 {i} 段的镜头从 {c['开始']} 秒开始，超出了视频长度")
                tl["画面"].append(dict(类="视频", 文件=src, 名称=f"{no:02d}_{c.get('名称', '镜头')}", 源起点=float(c["开始"]),
                                     起点=q, 时长=e - q, 音量=c.get("音量", project["视频"]["原声音量"])))
                q = e
        elif kind == "照片":
            tl["画面"].append(dict(类="照片", 文件=s["照片"], 名称=f"照片_{s['照片']}", 起点=t, 时长=L))
            if s.get("圈出"):
                c = s["圈出"] if isinstance(s["圈出"], list) else [0.497, 0.421, 0.18, 0.357]
                tl["标记"].append(dict(圈=c, 起点=t + 0.35, 时长=min(2.0, L - 0.4)))
        elif kind in ("延时", "叠加"):
            if not orbit:
                raise SystemExit("还没有环绕延时，请先运行“延时”")
            a, n = (0.0, orbit["环绕"]) if kind == "延时" else (orbit["环绕"], orbit["叠加"] + 1.4)
            n = min(n, orbit["总长"] - a)
            tl["画面"].append(dict(类="模糊背景", 名称="模糊背景", 起点=t, 时长=L))
            tl["叠层"].append(dict(文件=project.out / "环绕延时_竖版.mp4", 源起点=a, 源长=n, 起点=t, 时长=L, 速度=n / L))
        elif kind == "黑场":
            tl["画面"].append(dict(类="黑场", 名称="黑场", 起点=t, 时长=L))
        elif kind == "片尾":
            f = project.out / "片尾.mp4"
            if not f.exists():
                raise SystemExit("还没有片尾，请先运行“片尾”")
            end = fr(t + max(ff.probe(f)["dur"] - 0.02, L))
            tl["画面"].append(dict(类="视频", 文件=f, 名称="片尾", 源起点=0.0, 起点=t, 时长=end - t, 音量=0.0, 整段=True))
        tl["段"].append((kind, round(t, 2), round(end - t, 2)))
        t = end
    if not tl["画面"]:
        raise SystemExit("分镜.yaml 还是空的，先按模板里的例子写几段")
    tl["总长"], tl["缺配音"], tl["成片"] = t, missing, finals
    return tl
