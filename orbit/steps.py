"""每一步做什么。已经做过、输入没变的步骤会自动跳过。"""
import csv
import hashlib
import json
from pathlib import Path

import cv2

from . import align, ending, fix, plan, render, stack, sync, voice
from .config import Project, create
from .photos import exposure_text, expand, imwrite, list_photos, read_exif, read_photo


def _sig(*parts):
    return hashlib.md5(json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()


def _stamp(files):
    return [(Path(f).name, Path(f).stat().st_size, int(Path(f).stat().st_mtime)) for f in files]


class Steps:
    def __init__(self, folder, force=False, only_fix=None):
        self.p, self.force, self.only_fix = Project(folder), force, only_fix or []
        all_ = list_photos(self.p.path(self.p["照片"]["文件夹"]))
        skip = set(expand(self.p["照片"]["不使用"], all_)) if all_ else set()
        self.photos = {n: f for n, f in all_.items() if n not in skip}
        self._small = None

    # ---------- 工具 ----------
    def _fresh(self, step, sig, outputs):
        st = self.p.read("状态.json", {})
        return not self.force and st.get(step) == sig and all((self.p.out / o).exists() for o in outputs)

    def _done(self, step, sig):
        st = self.p.read("状态.json", {})
        st[step] = sig
        self.p.write("状态.json", st)

    def _need_photos(self):
        if len(self.photos) < 8:
            raise SystemExit(f"{self.p.path(self.p['照片']['文件夹'])} 里只找到 {len(self.photos)} 张照片，至少需要 8 张。"
                             "\n照片放在别处的话，请改 项目.yaml 里“照片”的“文件夹”")

    def _params(self):
        data = self.p.read("对齐参数.json")
        if not data:
            raise SystemExit("还没有对齐参数，请先运行“对齐”")
        geo = align.Geometry(*data["尺寸"], data["等效焦距"])
        par = {n: v for n, v in data["照片"].items() if n in self.photos}
        if set(par) != set(self.photos):
            raise SystemExit("照片有增减，请重新运行“对齐”")
        align.apply_manual(geo, par, self._manual())
        return geo, par

    def _manual(self):
        f = self.p.dir / "手动修正.json"
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}

    def _groups(self, par):
        """正面照片、整圈照片分别用哪些。"""
        ok = [n for n in par if not par[n].get("待检查")] or list(par)
        full = ok[::max(1, int(self.p["叠加"]["每隔几张"]))]
        if self.p["叠加"]["正面照片"]:
            return expand(self.p["叠加"]["正面照片"], par), full
        k = max(4, round(len(ok) * 0.1))          # 默认：起点附近，加上绕回起点的几张
        ref = [par[n]["ratio"] for n in ok[:k] if par[n].get("ratio")]
        ref = sorted(ref)[len(ref) // 2] if ref else None
        tail = [n for n in ok[-(k // 2):] if ref and par[n].get("ratio") and abs(par[n]["ratio"] / ref - 1) < 0.08]
        return ok[:k] + [n for n in tail if n not in ok[:k]], full

    # ---------- 步骤 ----------
    def 对齐(self):
        self._need_photos()
        c, first = self.p["建筑"], next(iter(self.photos.values()))
        focal = float(self.p["照片"]["等效焦距"])
        if not focal:
            ex = read_exif(first)
            focal = ex["focal35"] or ex["focal"] or 0
            if not focal:
                raise SystemExit("照片里读不到焦距，请在 项目.yaml 里填写“照片”的“等效焦距”")
        sig = _sig(_stamp(self.photos.values()), focal, c)
        if self._fresh("对齐", sig, ["对齐参数.json", "对齐检查.jpg"]):
            return print("对齐：照片没有变化，跳过")
        print(f"对齐：共 {len(self.photos)} 张，等效焦距 {focal:g}mm")
        geo, par, small = align.detect(self.photos, focal, c["高度米"], c["相机离地米"])
        h, w = read_photo(first).shape[:2]
        self.p.write("对齐参数.json", {"尺寸": [w, h], "等效焦距": focal, "照片": par})
        self._small = small
        align.apply_manual(geo, par, self._manual())
        imwrite(self.p.out / "对齐检查.jpg", align.contact_sheet(geo, par, small), 88)
        self._done("对齐", sig)
        bad = [n for n, v in par.items() if v["待检查"]]
        print(f"  完成，请看一眼 输出/对齐检查.jpg。{'建议检查：' + '、'.join(bad) if bad else '没有发现可疑的照片。'}")

    def 修正(self):
        geo, par = self._params()
        for n in self.only_fix:
            if n not in par:
                raise SystemExit(f"没有这张照片：{n}")
        need = self.only_fix or [n for n in par if par[n].get("待检查")]
        small = self._small or {n: cv2.resize(read_photo(self.photos[n]), (geo.W, geo.H), interpolation=cv2.INTER_AREA) for n in need}
        got = fix.run(geo, par, small, need)
        if got:
            m = {**self._manual(), **got}
            (self.p.dir / "手动修正.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"  已保存 {len(got)} 张，重新运行“叠加”和“延时”就会生效")

    def 叠加(self):
        geo, par = self._params()
        c, (front, full) = self.p["叠加"], self._groups(par)
        names = ["1_正面清晰版", "2_整圈印象版", "3_整圈人影版"]
        sig = _sig(_stamp(self.photos.values()), par, c, front, full)
        if self._fresh("叠加", sig, [f"{n}.jpg" for n in names]):
            return print("叠加：没有变化，跳过")
        print(f"叠加：正面版 {len(front)} 张，整圈版 {len(full)} 张")
        jobs = {names[0]: (front, 1.0), names[1]: (full, 1.0), names[2]: (full, -0.6)}
        look = {names[0]: (c["饱和度"] * 0.886, c["纹理"] * 0.75), names[1]: (c["饱和度"], c["纹理"]),
                names[2]: (c["饱和度"], c["纹理"] * 0.8)}
        k = min(c["输出倍数"], max(self.p.read("对齐参数.json")["尺寸"]) / geo.W * 1.1)
        res = stack.stack_many(self.photos, par, geo, jobs, k)
        for n in names:
            stack.save(self.p.out / f"{n}.jpg", stack.grade(*res.pop(n), *look[n], glow=c["灯光"]))
        self._done("叠加", sig)
        print("  完成：输出/1_正面清晰版、2_整圈印象版、3_整圈人影版")

    def 延时(self):
        geo, par = self._params()
        c, (_, full) = self.p["叠加"], self._groups(par)
        use = {n: f for n, f in self.photos.items() if not par[n].get("待检查")}
        sig = _sig(_stamp(use.values()), par, c["饱和度"], c["纹理"], full)
        if self._fresh("延时", sig, ["环绕延时_竖版.mp4", "延时时长.json"]):
            return print("延时：没有变化，跳过")
        print("延时：绕一圈，再逐张叠加")
        t = stack.timelapse(use, par, geo, full, self.p.out / "环绕延时_竖版.mp4", look=dict(sat=c["饱和度"], local=c["纹理"]))
        self.p.write("延时时长.json", t)
        self._done("延时", sig)
        print(f"  完成：环绕 {t['环绕']:.1f} 秒，叠加从 {t['环绕']:.1f} 秒开始，共 {t['总长']:.1f} 秒")

    def _finals(self):
        d = self.p.path(self.p["片尾"]["成片文件夹"])
        ext = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
        got = sorted(f for f in d.iterdir() if f.suffix.lower() in ext and not f.name.startswith(".")) if d.is_dir() else []
        return (got, True) if got else (sorted(self.p.out.glob("[123]_*版.jpg")), False)

    def 片尾(self):
        imgs, mine = self._finals()
        if not imgs:
            raise SystemExit("没有成片，请先运行“叠加”，或把修好的图放进 修好的 文件夹")
        c, ex = self.p["片尾"], {}
        if self.photos and not (c["机型"] and c["参数"]):
            ex = read_exif(next(iter(self.photos.values())))
        l1, l2 = c["机型"] or ex.get("camera") or "", c["参数"] or exposure_text(ex)
        sig = _sig(_stamp(imgs), c, l1, l2)
        if self._fresh("片尾", sig, ["片尾.mp4"]):
            return print("片尾：没有变化，跳过")
        print(f"片尾：{len(imgs)} 张，{'使用你修好的图' if mine else '还没有修好的图，先用自动版本代替'}")
        w = int(c["宽"]) // 32 * 32
        s = ending.render(imgs, self.p.out / "片尾.mp4", l1, l2, c["每张秒数"], size=(w, w * 9 // 16))
        self.p.write("片尾素材.json", [f.name for f in imgs])
        self._done("片尾", sig)
        print(f"  完成：输出/片尾.mp4，{s:.1f} 秒")

    def 找镜头(self):
        self._need_photos()
        v = self.p.path(self.p["视频"]["文件"])
        if not self.p["视频"]["文件"] or not v.is_file():
            raise SystemExit("请先在 项目.yaml 里填写“视频”的“文件”，并确认存储卡已插好")
        ts = {n: read_exif(f)["time"] for n, f in self.photos.items()}
        ts = {n: t for n, t in ts.items() if t}
        if len(ts) < 5:
            raise SystemExit("照片里读不到拍摄时间")
        t0 = min(ts.values())
        print("找镜头：正在用快门声匹配照片和视频")
        at, z = sync.find_offset(v, [(t - t0).total_seconds() for t in ts.values()])
        with open(self.p.out / "镜头时间表.csv", "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["照片", "拍摄时间", "视频里的秒数", "视频里的位置"])
            for (n, t), s in zip(ts.items(), at):
                w.writerow([n, t.strftime("%H:%M:%S"), "" if s is None else s, "" if s is None else f"{int(s // 60)}:{s % 60:05.2f}"])
        print(f"  完成：输出/镜头时间表.csv（{'匹配可靠' if z > 5 else '匹配不太确定，请抽查两三个快门'}，可信度 {z:.1f}）")

    def 配音草稿(self):
        n = render.make_voice_draft(self.p)
        self.p.write("配音草稿.json", {"名称": n})
        print(f"配音草稿已建好：“{n}”。在剪映里：\n"
              "  1. 菜单 剪映专业版 → 返回首页，打开这个草稿\n"
              "  2. 点一段文字，按 Command+A 全选，右侧选 朗读 → 收藏 → 曼波讲故事 → 开始朗读\n"
              "  3. 全部生成后返回首页（这一步会保存），再运行“收配音”")

    def 收配音(self):
        d = self.p.read("配音草稿.json")
        if not d:
            raise SystemExit("还没有配音草稿，请先运行“配音草稿”")
        f = self.p.drafts_root() / d["名称"] / "textReading"
        if not f.is_dir():
            raise SystemExit("草稿里还没有朗读文件，请先在剪映里生成朗读，再返回首页保存")
        print(f"收配音：完成 {voice.collect(self.p, f)} 句")

    def _timeline(self):
        if self.p["配音"]["方式"] == "edge":
            voice.make_edge(self.p)
        tl = plan.build(self.p)
        print("时间线：" + "  ".join(f"{k} {a:.1f}s" for k, a, _ in tl["段"]) + f"  总长 {tl['总长']:.1f} 秒")
        if tl["缺配音"] and self.p["配音"]["方式"] != "无":
            print(f"  有 {len(tl['缺配音'])} 句还没有配音，先按字数估计时长")
        return tl

    def 预览(self):
        tl = self._timeline()
        render.make_preview(self.p, tl, self.p.out / "预览.mp4")
        print("  完成：输出/预览.mp4")

    def 草稿(self):
        tl = self._timeline()
        n = render.make_draft(self.p, tl)
        print(f"  完成：剪映草稿“{n}”。菜单 剪映专业版 → 返回首页，刷新后打开")

    def 自动(self):
        """能自动做的全部做完，停在需要你动手的地方。"""
        self.对齐()
        self.叠加()
        self.延时()
        self.片尾()
        _, mine = self._finals()
        todo = [] if mine else ["把修好的成片放进 修好的 文件夹（不修也可以，会用自动版本）"]
        if not self.p.storyboard():
            todo.append("填写 分镜.yaml（可以先运行“找镜头”拿到每个快门在视频里的时间）")
        else:
            if self.p["配音"]["方式"] == "剪映" and not voice.table(self.p):
                todo.append("运行“配音草稿”，在剪映里生成朗读，再运行“收配音”")
            self.预览()
            todo.append("看 输出/预览.mp4，节奏合适就运行“草稿”")
        print("\n接下来：" + "".join(f"\n  · {t}" for t in todo))


ALL = ["自动", "对齐", "修正", "叠加", "延时", "片尾", "找镜头", "配音草稿", "收配音", "预览", "草稿"]


def run(folder, step, force=False, only_fix=None):
    if step == "新建":
        made = create(folder)
        return print(f"已准备好：{Path(folder).expanduser()}\n" + (f"新建了 {'、'.join(made)}，照片放进这个文件夹后运行“自动”" if made else "配置文件已存在，没有改动"))
    if step not in ALL:
        raise SystemExit(f"没有“{step}”这一步，可以用：新建、{'、'.join(ALL)}")
    getattr(Steps(folder, force, only_fix), step)()
