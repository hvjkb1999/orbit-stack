"""读取 项目.yaml 和 分镜.yaml，补上默认值，并检查有没有写错的名字。"""
import json
import sys
from copy import deepcopy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
TEMPLATES = ROOT / "模板"

DEFAULT = {
    "名称": "",
    "照片": {"文件夹": ".", "等效焦距": 0, "不使用": []},
    "建筑": {"高度米": 25.0, "相机离地米": 1.6},
    "叠加": {"每隔几张": 3, "正面照片": [], "输出倍数": 3.5, "饱和度": 1.75, "纹理": 1.0, "灯光": 0.6},
    "片尾": {"成片文件夹": "修好的", "每张秒数": 4.3, "机型": "", "参数": "", "宽": 3840},
    "视频": {"文件": "", "原声音量": 0.4},
    "配音": {"方式": "剪映", "音色": "zh-CN-YunxiNeural", "语速": 1.12, "停顿": 0.28},
    "剪映": {"草稿目录": "", "字幕字号": 5.0},
}


def _merge(base, new, where):
    if not isinstance(new, dict):
        raise SystemExit(f"项目.yaml 里“{where}”下面的内容格式不对，请对照 模板/项目.yaml")
    for k, v in new.items():
        if v is None:                       # 冒号后面留空 = 用默认值
            continue
        if k not in base:
            raise SystemExit(f"项目.yaml 里的“{where}{k}”认不出来，可用的有：{'、'.join(base)}")
        if isinstance(base[k], dict):
            _merge(base[k], v, f"{k}.")
        else:
            if isinstance(base[k], (int, float)) != isinstance(v, (int, float)):
                raise SystemExit(f"项目.yaml 里的“{where}{k}”填错了类型：{v!r}")
            base[k] = v
    return base


def _load(path):
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}
    except yaml.YAMLError as e:
        raise SystemExit(f"{path.name} 格式有误，常见原因是冒号后面没有空格，或用了中文冒号：\n{e}")


class Project:
    def __init__(self, folder):
        self.dir = Path(folder).expanduser().resolve()
        cfg = self.dir / "项目.yaml"
        if not cfg.exists():
            raise SystemExit(f"{self.dir} 里没有 项目.yaml，请先运行“新建”")
        self.cfg = _merge(deepcopy(DEFAULT), _load(cfg), "")
        self.name = self.cfg["名称"] or self.dir.name
        self.out = self.dir / "输出"
        self.voice_dir = self.dir / "配音"
        self.out.mkdir(exist_ok=True)

    def __getitem__(self, k):
        return self.cfg[k]

    def path(self, p):
        p = Path(p).expanduser()
        return p if p.is_absolute() else self.dir / p

    def storyboard(self):
        f = self.dir / "分镜.yaml"
        segs = (_load(f) or []) if f.exists() else []
        if not isinstance(segs, list):
            raise SystemExit("分镜.yaml 应该是一段一段的列表，每段以“- 类型: ”开头")
        kinds = ("视频", "照片", "延时", "叠加", "黑场", "片尾")
        keys = {"类型", "旁白", "镜头", "照片", "圈出", "最短秒"}
        for i, s in enumerate(segs, 1):
            if not isinstance(s, dict) or s.get("类型") not in kinds:
                raise SystemExit(f"分镜.yaml 第 {i} 段的类型应该是：{'、'.join(kinds)}")
            if set(s) - keys:
                raise SystemExit(f"分镜.yaml 第 {i} 段里认不出：{'、'.join(set(s) - keys)}")
            s["旁白"] = [str(t) for t in s.get("旁白") or []]
            if s["类型"] == "视频" and not s.get("镜头"):
                raise SystemExit(f"分镜.yaml 第 {i} 段是视频，但没有写镜头")
        return segs

    def lines(self):
        return [t for s in self.storyboard() for t in s.get("旁白", [])]

    def read(self, name, default=None):
        f = self.out / name
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else default

    def write(self, name, data):
        (self.out / name).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    def drafts_root(self):
        if self["剪映"]["草稿目录"]:
            r = Path(self["剪映"]["草稿目录"]).expanduser()
        elif sys.platform == "win32":
            import os
            r = Path(os.environ["LOCALAPPDATA"]) / "JianyingPro/User Data/Projects/com.lveditor.draft"
        else:
            r = Path.home() / "Movies/JianyingPro/User Data/Projects/com.lveditor.draft"
        if not r.exists():
            raise SystemExit(f"找不到剪映草稿目录：{r}\n请在 项目.yaml 里填写“剪映”的“草稿目录”"
                             "（剪映：全局设置 → 草稿位置）")
        return r


def create(folder, name=""):
    folder = Path(folder).expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    made = []
    for f in ("项目.yaml", "分镜.yaml"):
        if not (folder / f).exists():
            text = (TEMPLATES / f).read_text(encoding="utf-8")
            (folder / f).write_text(text.replace("{名称}", name or folder.name), encoding="utf-8")
            made.append(f)
    return made
