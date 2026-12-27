"""叠加、调色和环绕延时。"""
import cv2
import numpy as np

from . import ff
from .photos import imwrite, read_photo

EDGE = 0.045         # 四周裁掉的比例，边缘照片覆盖不均匀


def crop_box(geo):
    return round(geo.W * EDGE), round(geo.H * 0.039), round(geo.W * (1 - EDGE)), round(geo.H * 0.947)


def aligned(im, p, geo, k, box):
    """返回对齐后的照片和边缘羽化权重（0-1）。"""
    if im.shape[1] / geo.W > 2 * k:
        im = cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    x0, y0, x1, y1 = box
    size = (round((x1 - x0) * k), round((y1 - y0) * k))
    a = cv2.warpPerspective(im, geo.matrix(p, im.shape[1], k, x0, y0), size, flags=cv2.INTER_CUBIC)
    xs, ys = np.arange(geo.W, dtype=np.float32), np.arange(geo.H, dtype=np.float32)
    edge = np.minimum(np.minimum(xs, geo.W - 1 - xs)[None], np.minimum(ys, geo.H - 1 - ys)[:, None])
    w = cv2.warpPerspective(np.clip(edge / 90, 0.004, 1), geo.matrix(p, geo.W, k, x0, y0), size)
    return a, w


def lamps(a, w):
    """暖色灯光单独取出来，叠加时取最亮值，避免被平均掉。"""
    b, r = a[..., 0].astype(np.float32), a[..., 2].astype(np.float32)
    q = np.clip((r - 150) / 80, 0, 1) * np.clip((r - b - 45) / 50, 0, 1) * w
    return (a * q[..., None]).astype(np.uint8)


def stack_many(photos, params, geo, jobs, k, box=None, log=print):
    """一次读图，同时做多个版本。jobs = {版本名: (照片名列表, 幂次)}；返回 {版本名: (平均图, 灯光)}。"""
    box, acc, cov, lit = box or crop_box(geo), {}, {}, {}
    need = [n for n in photos if any(n in f for f, _ in jobs.values())]
    lut = {j: np.power(np.maximum(np.arange(256), 2) / 255, pw).astype(np.float32) for j, (_, pw) in jobs.items()}
    for i, n in enumerate(need):
        a, w = aligned(read_photo(photos[n]), params[n], geo, k, box)
        lamp, w3 = lamps(a, w), cv2.merge([w] * 3)
        for j, (frames, _) in jobs.items():
            if n not in frames:
                continue
            f = cv2.multiply(cv2.LUT(a, lut[j]), w3)
            if j not in acc:
                acc[j], cov[j], lit[j] = f, w.copy(), lamp.copy()
            else:
                cv2.add(acc[j], f, dst=acc[j])
                cv2.add(cov[j], w, dst=cov[j])
                cv2.max(lit[j], lamp, dst=lit[j])
        if (i + 1) % 5 == 0 or i + 1 == len(need):
            log(f"  已叠加 {i + 1}/{len(need)}")
    out = {}
    for j, (_, pw) in jobs.items():
        m = cv2.divide(acc.pop(j), cv2.merge([np.maximum(cov.pop(j), 1e-4)] * 3))
        out[j] = (m if pw == 1 else cv2.pow(m, 1 / pw), lit[j])
    return out


def grade(x, lamp, sat=1.75, local=1.0, black=0.10, white=0.955, gamma=1.06, glow=0.6):
    """调色：拉开对比、强化笔触纹理、天空偏蓝紫、石材偏暖。x 为 0-1 的 BGR float32。"""
    h, w = x.shape[:2]
    s = w / 1592
    lab = cv2.cvtColor((np.clip((x - black) / (white - black), 0, 1) ** gamma).astype(np.float32), cv2.COLOR_BGR2LAB)
    l = lab[..., 0].copy()
    for r, a in ((3, 0.6), (12, 0.4), (45, 0.12)):
        n = max(1, int(r * s / 6))
        sm = cv2.resize(l, (w // n, h // n), interpolation=cv2.INTER_AREA)
        d = l - cv2.resize(cv2.GaussianBlur(sm, (0, 0), r * s / n), (w, h), interpolation=cv2.INTER_LINEAR)
        lab[..., 0] += local * a * np.tanh(d / 16) * 16
    lab[..., 0] = np.clip(lab[..., 0], 0, 100)
    cool = np.clip((-lab[..., 2] - 1) / 6, 0, 1)
    dark = np.clip(1.3 - l / 85, 0, 1)
    a = lab[..., 1]
    a = np.where(a < 0, a * (0.62 + 0.38 * cool), a)          # 收掉石材里的绿色
    lab[..., 1] = (a * sat * (1 - 0.35 * cool) + 5.5 * cool * np.clip(l / 70, 0, 1) + 1.2
                   + 2.6 * (1 - cool) * np.clip(l / 45, 0, 1))
    lab[..., 2] = lab[..., 2] * sat + (1 - cool) * 6 * dark
    o = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), 0, 1)
    if lamp is not None:
        g = lamp.astype(np.float32) / 255
        q = cv2.resize(g, (w // 4 or 1, h // 4 or 1), interpolation=cv2.INTER_AREA)
        halo = 0.8 * cv2.GaussianBlur(q, (0, 0), 5 * s / 4) + 0.8 * cv2.GaussianBlur(q, (0, 0), 16 * s / 4)
        g = np.clip(glow * (g + cv2.resize(halo, (w, h))), 0, 1)
        o = 1 - (1 - o) * (1 - g)
    yy, xx = np.ogrid[-1:1:h * 1j, -1:1:w * 1j]
    o *= (1 - 0.10 * np.clip(xx ** 2 + yy ** 2 - 0.5, 0, 2)).astype(np.float32)[..., None]
    return np.clip(o, 0, 1)


def to8(x, noise=0.0):
    if noise:
        x = x * 255 + np.random.default_rng(0).normal(0, noise, x.shape[:2]).astype(np.float32)[..., None]
        return np.clip(x + 0.5, 0, 255).astype(np.uint8)
    return cv2.convertScaleAbs(x, alpha=255)


def save(path, x):
    imwrite(path, to8(x, 0.8), 95)          # 加极轻的颗粒，避免天空出现色阶


def timelapse(photos, params, geo, full, out, log=print, fps=25, look=None):
    """竖版 3:4：先绕建筑一圈，再一张张叠成最终画面。返回各段时长（秒）。"""
    look = look or {}
    Wd, Hd = 1080, 1440
    bh = geo.H * 0.822
    bw, y0 = bh * 0.75, geo.H * 0.12
    k = Hd / bh
    box = (geo.W / 2 - bw / 2, y0, geo.W / 2 - bw / 2 + Wd / k, y0 + Hd / k)
    names = list(photos)
    # 只读一遍原图：小尺寸对齐结果放内存，后面反复使用
    small, acc, cov, lit = {}, None, None, None
    for i, n in enumerate(names):
        a, w = aligned(read_photo(photos[n]), params[n], geo, k, box)
        small[n] = (a, (w * 255).astype(np.uint8))
        if n in full:
            f, lp = a.astype(np.float32) * w[..., None], lamps(a, w)
            acc, cov, lit = (f, w, lp) if acc is None else (acc + f, cov + w, np.maximum(lit, lp))
        if (i + 1) % 10 == 0 or i + 1 == len(names):
            log(f"  已对齐 {i + 1}/{len(names)}")
    mean = acc / np.maximum(cov, 1e-4)[..., None] / 255

    def fill(n):                              # 照片没盖到的角落用平均图补
        a, w = small[n]
        w = np.clip(w.astype(np.float32) / 255 * 1.3 - 0.05, 0, 1)[..., None]
        return a.astype(np.float32) / 255 * w + mean * (1 - w)

    sat, loc = look.get("sat", 1.75), look.get("local", 1.0)
    v = ff.Writer(out, Wd, Hd, fps, crf=17, preset="medium")
    for n in names:
        x = fill(n)
        v.write(to8(grade(x, None, 1.35, 0.3)), 2)
    orbit = v.n / fps
    tot, last = x.copy(), x
    for i, n in enumerate(full):
        tot += fill(n)
        t = (i + 1) / len(full)
        last = tot / (i + 2)
        v.write(to8(grade(last, (lit * t).astype(np.uint8), 1.35 + (sat - 1.35) * t, 0.3 + (loc - 0.3) * t)), 3)
    stacking = v.n / fps - orbit
    a, b = to8(grade(last, lit, sat, loc)), to8(grade(mean, lit, sat, loc))
    for i in range(10):
        v.write(cv2.addWeighted(a, 1 - (i + 1) / 10, b, (i + 1) / 10, 0))
    v.write(b, 55)
    v.close()
    return {"环绕": round(orbit, 3), "叠加": round(stacking, 3), "总长": round(v.n / fps, 3)}
