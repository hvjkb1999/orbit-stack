"""读取照片：相机原片取内嵌的全尺寸 JPEG，不改动原文件。"""
import io
import re
import struct
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

RAW_EXT = {".arw", ".nef", ".cr2", ".dng", ".pef", ".srw", ".cr3", ".raf", ".rw2", ".orf"}
JPG_EXT = {".jpg", ".jpeg"}
LONG = 1752          # 对齐时统一使用的长边像素


def imread(path):
    """能读中文路径的 cv2.imread（BGR）。"""
    im = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError(f"读不了图片：{path}")
    return im


def imwrite(path, im, quality=95):
    path = Path(path)
    args = [cv2.IMWRITE_JPEG_QUALITY, quality] if path.suffix.lower() in JPG_EXT else []
    ok, buf = cv2.imencode(path.suffix, im, args)
    if not ok:
        raise ValueError(f"写不了图片：{path}")
    buf.tofile(str(path))
    return path


def list_photos(folder):
    """列出文件夹里的照片。同名的 RAW 和 JPG 只算一张，优先用 RAW。"""
    found = {}
    for f in sorted(Path(folder).iterdir()):
        ext = f.suffix.lower()
        if f.name.startswith(".") or ext not in RAW_EXT | JPG_EXT:
            continue
        if f.stem not in found or ext in RAW_EXT:
            found[f.stem] = f
    return dict(sorted(found.items()))


def _tiff_jpeg(path):
    """在 TIFF 结构的 RAW 里找最大的内嵌 JPEG；找不到返回 None。"""
    with open(path, "rb") as fh:
        d = fh.read(400_000)
        if d[:2] not in (b"II", b"MM"):
            return None
        e = "<" if d[:2] == b"II" else ">"
        off, best = struct.unpack_from(e + "I", d, 4)[0], (0, 0)
        while 0 < off < len(d) - 2:
            cnt = struct.unpack_from(e + "H", d, off)[0]
            if off + 6 + 12 * cnt > len(d):
                break
            tags = {}
            for i in range(cnt):
                t, _, _, v = struct.unpack_from(e + "HHII", d, off + 2 + 12 * i)
                tags[t] = v
            if tags.get(0x202, 0) > best[1]:
                best = (tags.get(0x201, 0), tags[0x202])
            off = struct.unpack_from(e + "I", d, off + 2 + 12 * cnt)[0]
        if best[1] < 300_000:
            return None
        fh.seek(best[0])
        return fh.read(best[1])


def read_photo(path):
    """返回 BGR 图片。RAW 优先用内嵌 JPEG（快，颜色就是机身直出），没有再用 rawpy 解。"""
    path = Path(path)
    if path.suffix.lower() in JPG_EXT:
        return imread(path)
    data = _tiff_jpeg(path)
    if data is None:
        try:
            import rawpy
        except ImportError:
            raise SystemExit(f"{path.name} 里没有可用的内嵌 JPEG，请先运行：pip install rawpy")
        with rawpy.imread(str(path)) as raw:
            try:
                th = raw.extract_thumb()
                if th.format == rawpy.ThumbFormat.JPEG and len(th.data) > 300_000:
                    data = th.data
            except rawpy.LibRawError:
                pass
            if data is None:
                return raw.postprocess(use_camera_wb=True)[..., ::-1].copy()
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def read_exif(path):
    """返回拍摄时间、快门、光圈、感光度、焦距、机型；读不到的项为 None。"""
    from PIL import Image
    path = Path(path)
    info = dict(time=None, shutter=None, fnumber=None, iso=None, focal=None, focal35=None, camera=None)
    try:
        with open(path, "rb") as fh:
            head = fh.read(400_000)
        if path.suffix.lower() in JPG_EXT:
            ex = Image.open(io.BytesIO(path.read_bytes())).getexif()
        else:
            ex = Image.Exif()
            ex.load(b"Exif\x00\x00" + head)
        sub = ex.get_ifd(0x8769)
    except Exception:
        return info
    num = lambda v: None if v is None else float(v)
    if sub.get(0x9003):
        try:
            info["time"] = datetime.strptime(str(sub[0x9003]).strip("\0 "), "%Y:%m:%d %H:%M:%S")
        except ValueError:
            pass
    iso = sub.get(0x8827)
    model = str(ex.get(0x0110) or "").strip("\0 ")
    info.update(shutter=num(sub.get(0x829A)), fnumber=num(sub.get(0x829D)), focal=num(sub.get(0x920A)),
                focal35=num(sub.get(0xA405)), iso=int(iso[0] if isinstance(iso, tuple) else iso) if iso else None,
                camera=CAMERA_NAMES.get(model, re.sub(r"^(NIKON CORPORATION|Canon|SONY)\s+", "", model)) or None)
    return info


CAMERA_NAMES = {"ILCE-7CM2": "SONY  A7C II", "ILCE-7CR": "SONY  A7CR", "ILCE-7M4": "SONY  A7 IV",
                "ILCE-7RM5": "SONY  A7R V", "ILCE-7C": "SONY  A7C"}


def exposure_text(info):
    """例如：20mm   f/2.8   1/160s   ISO 500"""
    out = []
    if info.get("focal"):
        out.append(f"{info['focal']:g}mm")
    if info.get("fnumber"):
        out.append(f"f/{info['fnumber']:g}")
    s = info.get("shutter")
    if s:
        out.append(f"1/{round(1 / s)}s" if s < 0.4 else f"{s:g}s")
    if info.get("iso"):
        out.append(f"ISO {info['iso']}")
    return "   ".join(out)


def expand(items, names):
    """把 ["DSC02839-DSC02847", "DSC02883"] 展开成照片名列表。"""
    names, out = list(names), []
    for it in items:
        a, _, b = str(it).partition("-") if str(it) not in names else (str(it), "", "")
        for x in (a, b or a):
            if x not in names:
                raise SystemExit(f"配置里写的照片 {x} 不存在，请检查 项目.yaml")
        out += names[names.index(a):names.index(b or a) + 1]
    return [n for n in names if n in set(out)]
