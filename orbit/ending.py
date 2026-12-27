"""片尾：成片悬浮在渐变背景上，缓慢放大上浮，张与张之间叠化。"""
import io
from pathlib import Path

import cv2
import numpy as np

from . import ff

FONTS = ["/System/Library/Fonts/HelveticaNeue.ttc", "/System/Library/Fonts/Helvetica.ttc",
         "/System/Library/Fonts/PingFang.ttc", "C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/msyh.ttc",
         "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
         "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]


def load_srgb(path):
    """读成片；带 Display P3、Adobe RGB 等色彩配置的会转成 sRGB，避免进视频后偏色。"""
    from PIL import Image, ImageCms, ImageOps
    Image.MAX_IMAGE_PIXELS = None
    im = ImageOps.exif_transpose(Image.open(path))
    icc = im.info.get("icc_profile")
    if im.mode not in ("RGB", "RGBA"):
        im = im.convert("RGB")
    if icc:
        try:
            im = ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(icc)),
                                           ImageCms.createProfile("sRGB"), outputMode="RGB")
        except ImageCms.PyCMSError:
            pass
    return cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2BGR)


def _font(size):
    from PIL import ImageFont
    for f in FONTS:
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default(size)


def _text(W, H, S, line1, line2):
    from PIL import Image, ImageDraw
    im = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(im)

    def put(s, size, y, gap):
        f, gap = _font(int(size * S)), gap * S
        x = (W - sum(d.textlength(c, font=f) + gap for c in s) + gap) / 2
        for c in s:
            d.text((x, y * S), c, font=f, fill=235)
            x += d.textlength(c, font=f) + gap
    if line1:
        put(line1, 27, 952, 2.2)
    if line2:
        put(line2, 18, 1000, 1.2)
    return cv2.merge([np.asarray(im)] * 3)


def _background(im, W, H, rng):
    """从照片自身取上、中、下几处颜色，做成柔和的竖向渐变。"""
    s = cv2.GaussianBlur(cv2.resize(im, (60, 40), interpolation=cv2.INTER_AREA).astype(np.float32), (0, 0), 5)
    col = np.stack([s[a:b].mean((0, 1)) for a, b in ((2, 8), (12, 20), (26, 31), (35, 39))])
    g = col.mean(1, keepdims=True)
    col = np.clip(g + (col - g) * 1.5, 0, 255) * np.array([0.80, 0.74, 0.62, 0.62])[:, None]
    y = np.linspace(0, 1, 54)
    sm = np.stack([np.interp(y, [0, 0.42, 0.78, 1], col[:, c]) for c in range(3)], 1)[:, None].repeat(96, 1)
    sm = cv2.GaussianBlur(sm.astype(np.float32), (0, 0), 5, borderType=cv2.BORDER_REPLICATE)
    xx, yy = np.linspace(-1, 1, 96)[None, :, None], np.linspace(-1, 1, 54)[:, None, None]
    sm = sm * (1 + 0.16 * np.exp(-((xx + 0.55) ** 2 + (yy + 0.6) ** 2) * 1.6)
               - 0.20 * np.clip(xx ** 2 + yy ** 2 - 0.5, 0, 1.5))
    bg = cv2.resize(sm.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    bg += rng.uniform(-0.9, 0.9, (H, W)).astype(np.float32)[..., None]   # 抖动，避免渐变出现条纹
    return np.clip(bg + 0.5, 0, 255).astype(np.uint8)


def render(images, out, line1="", line2="", seconds=4.3, cross=0.7, size=(3840, 2160), fps=30, still=None, log=print):
    """images: 成片路径列表。still 填秒数时只返回该时刻的画面，用来快速检查。"""
    W, H = size
    S, rng = W / 1920, np.random.default_rng(1)
    N, X = round(seconds * fps), round(cross * fps)
    text = _text(W, H, S, line1, line2)
    inv = cv2.bitwise_not(text)
    white = np.full_like(text, 255)
    text = cv2.multiply(white, text, scale=1 / 255)
    q = 8

    def prep(path):
        im = load_srgb(path)
        ih, iw = im.shape[:2]
        z = min(1230 / iw, 820 / ih) * S * 1.06          # 横片、竖片、方片都能放下
        cw, ch = round(iw * z), round(ih * z)
        card = cv2.resize(im, (cw, ch), interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_CUBIC)
        m, R = np.zeros((ch, cw), np.uint8), int(25 * S)
        cv2.rectangle(m, (R, 0), (cw - R, ch), 255, -1)
        cv2.rectangle(m, (0, R), (cw, ch - R), 255, -1)
        for a in (R, cw - R - 1):
            for b in (R, ch - R - 1):
                cv2.circle(m, (a, b), R, 255, -1, cv2.LINE_AA)
        bg = _background(im, W, H, rng)
        bg = cv2.add(cv2.multiply(bg, inv, scale=1 / 255), text)
        return card, m, bg

    P = [prep(p) for p in images]

    def frame(p, n):
        card, m, bg = p
        ch, cw = m.shape
        t, cy = n / (N - 1), 488 * S
        z, up = (0.985 + 0.045 * t) / 1.06, 7 * S * np.sin(t * np.pi * 0.9)
        M = np.float32([[z, 0, W / 2 - z * cw / 2], [0, z, cy - up - z * ch / 2]])
        a = cv2.warpAffine(card, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        al = cv2.warpAffine(m, M, (W, H))
        keep = np.ones((H // q, W // q), np.float32)
        for off, sg, k, gr in ((34, 30, 0.50, 0.985), (10, 9, 0.30, 1.0)):       # 一层远投影 + 一层近投影
            zz = z * gr
            Ms = np.float32([[zz / q, 0, (W / 2 - zz * cw / 2) / q],
                             [0, zz / q, (cy - up * 0.2 + off * S - zz * ch / 2) / q]])
            sh = cv2.GaussianBlur(cv2.warpAffine(m, Ms, (W // q, H // q)).astype(np.float32) / 255, (0, 0), sg * S / q)
            keep *= 1 - sh * k
        keep = cv2.resize((keep * 255).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        keep = cv2.merge([np.clip(keep + 0.5, 0, 255).astype(np.uint8)] * 3)
        b = cv2.multiply(bg, keep, scale=1 / 255)
        al3 = cv2.merge([al] * 3)
        return cv2.add(cv2.multiply(a, al3, scale=1 / 255), cv2.multiply(b, cv2.bitwise_not(al3), scale=1 / 255))

    st = N - X
    total = st * (len(P) - 1) + N
    ease = lambda e: e * e * (3 - 2 * e)

    def at(i):
        k = min(i // st, len(P) - 1)
        n = i - k * st
        f = frame(P[k], n)
        if k and n < X:
            e = ease((n + 1) / (X + 1))
            f = cv2.addWeighted(f, e, frame(P[k - 1], n + st), 1 - e, 0)
        if i < X:
            f = cv2.convertScaleAbs(f, alpha=ease((i + 1) / X))
        return f

    if still is not None:
        return at(min(total - 1, round(still * fps)))
    v = ff.Writer(out, W, H, fps, crf=15)
    for i in range(total):
        v.write(at(i))
        if (i + 1) % 60 == 0 or i + 1 == total:
            log(f"  片尾 {i + 1}/{total} 帧")
    v.close()
    return total / fps
