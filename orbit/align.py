"""自动对齐：把每张照片里的建筑摆正，并统一到同样的中心、大小和底边。

做法
1. 用建筑上的竖线算出相机仰角和倾斜，把照片校正成“相机水平”的样子。
2. 找出天空，得到建筑顶部的高度和左右边缘。
3. 相机离地高度不变，所以“地平线以下的部分”和“建筑总高”的比例固定，
   由此推出建筑底边，不需要识别地面。
4. 相邻照片的距离是慢慢变化的，用前后照片做平滑，去掉个别认错的。
"""
import cv2
import numpy as np

from .photos import LONG, read_photo

PAD = 760            # 校正后画面上方多留的空间
ARCH_H = 600         # 对齐后建筑高度（坐标长边 1752）
BASE_FRAC = 0.775    # 对齐后建筑底边在画面高度的位置


class Geometry:
    """对齐坐标系：长边固定为 1752，与原图像素数无关。"""

    def __init__(self, w, h, focal35):
        s = LONG / max(w, h)
        self.W, self.H = round(w * s), round(h * s)
        self.F = focal35 / 36 * LONG if w >= h else focal35 / 24 * self.W
        self.K = np.array([[self.F, 0, self.W / 2], [0, self.F, self.H / 2], [0, 0, 1.0]])
        self.Ki = np.linalg.inv(self.K)
        self.base_y = self.H * BASE_FRAC

    def rotation(self, v):
        """把竖直方向 v 转到图像的正下方。"""
        v = np.asarray(v, float) / np.linalg.norm(v)
        a, c = np.cross(v, [0, 1.0, 0]), v[1]
        A = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        return np.eye(3) + A + A @ A / (1 + c)

    def level(self, v, pad=0):
        return np.array([[1, 0, 0], [0, 1, pad], [0, 0, 1.0]]) @ self.K @ self.rotation(v) @ self.Ki

    def matrix(self, p, src_w, k=1.0, x0=0, y0=0):
        """原图像素 → 对齐后画面（放大 k 倍，左上角为 x0,y0）。"""
        s, q = ARCH_H / p["hs"], src_w / self.W
        T = np.array([[s, 0, self.W / 2 - s * p["cx"]],
                      [0, s, self.base_y - s * (self.H / 2 + p["base"])], [0, 0, 1.0]])
        out = np.array([[k, 0, -k * x0], [0, k, -k * y0], [0, 0, 1.0]])
        return out @ T @ self.level(p["v"]) @ np.diag([1 / q, 1 / q, 1.0])


def sky_mask(im):
    """天空 = 从画面顶端连下来的、平滑且颜色接近的大片区域。阴天、晴天、蓝调时刻都适用。"""
    H, W = im.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(im, (0, 0), 1.5), cv2.COLOR_BGR2LAB).astype(np.float32)
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    flat = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)) < 45
    top = np.zeros((H, W), bool)
    top[:int(H * 0.12)] = True
    ref = lab[top & flat]
    if len(ref) < 500:
        return np.zeros((H, W), np.uint8)
    # 顶端可能有一部分被建筑挡住，取较亮的一半当天空
    ref = np.median(ref[ref[:, 0] >= np.median(ref[:, 0])], axis=0)
    y = np.linspace(0, 1, H)[:, None]
    dl = lab[..., 0] - ref[0]
    near = (dl > -38) & (dl < 60 + 60 * y) & (np.hypot(lab[..., 1] - ref[1], lab[..., 2] - ref[2]) < 20)
    m = cv2.morphologyEx((flat & near).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lb, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
    keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_TOP] < H * 0.05 and st[i, cv2.CC_STAT_AREA] > H * W * 0.004]
    return np.isin(lb, keep).astype(np.uint8)


def vertical_direction(im, geo, lsd):
    """RANSAC 找竖线的共同方向，返回（方向, 支持的线段数）。"""
    W, H = geo.W, geo.H
    L = lsd.detect(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))[0]
    if L is None:
        return None, 0
    L = L.reshape(-1, 4).astype(float)
    ln = np.hypot(L[:, 2] - L[:, 0], L[:, 3] - L[:, 1])
    an = np.degrees(np.arctan2(abs(L[:, 2] - L[:, 0]), abs(L[:, 3] - L[:, 1])))
    mx, my = (L[:, 0] + L[:, 2]) / 2, (L[:, 1] + L[:, 3]) / 2
    ok = (ln > LONG * 0.02) & (an < 16) & (mx > W * 0.28) & (mx < W * 0.74) & (my < H * 0.75)
    L, ln = L[ok], ln[ok]
    if len(L) < 4:
        return None, len(L)
    one = np.ones(len(L))
    N = np.cross((geo.Ki @ np.c_[L[:, :2], one].T).T, (geo.Ki @ np.c_[L[:, 2:], one].T).T)
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    rng = np.random.default_rng(0)
    ij = rng.integers(0, len(N), (3000, 2))
    V = np.cross(N[ij[:, 0]], N[ij[:, 1]])
    q = np.linalg.norm(V, axis=1)
    V = V[q > 0.02] / q[q > 0.02, None]
    V = V[abs(V[:, 1]) > 0.8]
    if not len(V):
        return None, 0
    v = V[((abs(V @ N.T) < 0.006) * ln).sum(1).argmax()]
    for _ in range(4):
        k = abs(N @ v) < 0.006
        if k.sum() < 2:
            break
        v = np.linalg.eigh((N[k] * ln[k, None]).T @ N[k])[1][:, 0]
    return (v if v[1] > 0 else -v), int(k.sum())


def smooth(x, w=7):
    """沿拍摄顺序做稳健平滑，个别离谱的值不影响结果。"""
    x = np.asarray(x, float)
    y = x.copy()
    good = np.where(~np.isnan(x))[0]
    if len(good) < 4:
        return np.full(len(x), np.nanmedian(x))
    for i in range(len(x)):
        g = good[abs(good - i) <= w]
        if len(g) < 4:
            g = good[np.argsort(abs(good - i))[:5]]
        t = g - i
        ww = np.exp(-(t / 3.0) ** 2) + 1e-6
        for _ in range(8):
            c = np.polyfit(t, x[g], min(2, len(g) - 2), w=ww)
            r = abs(x[g] - np.polyval(c, t))
            ww = (np.exp(-(t / 3.0) ** 2) + 1e-6) / (1 + (r / (2.5 * max(np.median(r), 2))) ** 2)
        y[i] = np.polyval(c, 0)
    return y


def _run(mask, center):
    """选最长、又靠近画面中心的一段，返回左右边界。"""
    c, lb = cv2.connectedComponents(mask.astype(np.uint8)[None])
    if c < 2:
        return None
    lb = lb[0]
    best = max(range(1, c), key=lambda i: (lb == i).sum() - 1.2 * abs(np.where(lb == i)[0].mean() - center))
    xs = np.where(lb == best)[0]
    return int(xs[0]), int(xs[-1])


def detect(photos, focal35, building_m, camera_m=1.6, manual=None, log=print):
    """返回（几何, {照片名: 对齐参数}, {照片名: 小图}）。"""
    names, manual = list(photos), manual or {}
    small, V, lines, sky = {}, [], [], {}
    lsd, geo = cv2.createLineSegmentDetector(), None
    for i, n in enumerate(names):
        im = read_photo(photos[n])
        if geo is None:
            geo = Geometry(im.shape[1], im.shape[0], focal35)
        im = cv2.resize(im, (geo.W, geo.H), interpolation=cv2.INTER_AREA)
        small[n] = im
        v, k = vertical_direction(im, geo, lsd)
        V.append(v if v is not None else [np.nan] * 3)
        lines.append(k)
        if (i + 1) % 10 == 0 or i + 1 == len(names):
            log(f"  已分析 {i + 1}/{len(names)}")
    V = np.array(V, float)
    # 竖线太少的照片，借用前后照片的仰角
    for i in np.where(np.isnan(V[:, 0]))[0]:
        near = np.argsort(abs(np.arange(len(V)) - i))
        near = [j for j in near if not np.isnan(V[j, 0])][:3]
        if not near:
            raise SystemExit("所有照片里都找不到竖线，请确认画面中间是建筑。")
        V[i] = V[near].mean(0)

    HH, hz = geo.H + PAD + 100, geo.H / 2 + PAD
    above = []
    for i, n in enumerate(names):
        M = geo.level(V[i], PAD)
        sk = cv2.warpPerspective(sky_mask(small[n]), M, (geo.W, HH), flags=cv2.INTER_NEAREST)
        val = cv2.warpPerspective(np.ones((geo.H, geo.W), np.uint8), M, (geo.W, HH), flags=cv2.INTER_NEAREST)
        ob = cv2.morphologyEx(((sk == 0) & (val > 0)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        above.append(hz - np.where(ob.any(0), ob.argmax(0), HH))   # 每一列物体顶端比地平线高多少
    c0, dc = geo.W // 2, int(geo.W * 0.06)
    hs = smooth([np.median(a[c0 - dc:c0 + dc]) for a in above])
    X0, X1, Ht = (np.zeros(len(names)) for _ in range(3))
    for _ in range(3):
        for i, a in enumerate(above):
            m = cv2.morphologyEx((a > 0.64 * hs[i]).astype(np.uint8)[None], cv2.MORPH_CLOSE, np.ones((1, 41), np.uint8))[0]
            r = _run(m, geo.W / 2)
            X0[i], X1[i] = r if r else (np.nan, np.nan)
            Ht[i] = np.percentile(a[r[0]:r[1] + 1], 55) if r else np.nan
        hs = smooth(Ht)
    ratio = camera_m / max(building_m - camera_m, 0.1)
    total, wr = hs * (1 + ratio), (X1 - X0) / hs
    ws = smooth(wr * 100) / 100
    out = {}
    for i, n in enumerate(names):
        why = []
        if lines[i] < 6:
            why.append("竖线太少")
        if np.isnan(Ht[i]):
            why.append("没找到建筑")
        elif abs(Ht[i] / hs[i] - 1) > 0.09:
            why.append("高度和前后照片对不上")
        if abs(wr[i] - ws[i]) > 0.12:
            why.append("宽度和前后照片对不上")
        h = Ht[i] if not np.isnan(Ht[i]) else hs[i]
        cx = (X0[i] + X1[i]) / 2 if not np.isnan(X0[i]) else geo.W / 2
        out[n] = dict(v=[round(float(x), 6) for x in V[i]], cx=round(float(cx), 1),
                      base=round(float(total[i] - h), 1), hs=round(float(total[i]), 1),
                      ratio=round(float(wr[i]), 3) if wr[i] == wr[i] else None, 待检查="、".join(why))
    apply_manual(geo, out, manual)
    return geo, out, small


def apply_manual(geo, params, manual):
    """手动点过的照片优先；hs/base/cx 直接由点击的位置算出。"""
    for n, m in manual.items():
        if n not in params:
            continue
        hz = geo.H / 2
        params[n].update(cx=round((m["左"] + m["右"]) / 2, 1), base=round(m["底"] - hz, 1),
                         hs=round(m["底"] - m["顶"], 1), 待检查="", 手动=True)


def contact_sheet(geo, params, small, cols=10, tw=300):
    """对齐检查图：黄线是建筑应该对上的顶、底和中心；红框是建议检查的照片。"""
    th, tiles = round(tw * geo.H / geo.W), []
    z = tw / geo.W
    for n, p in params.items():
        t = cv2.warpPerspective(small[n], geo.matrix(p, geo.W, z), (tw, th), flags=cv2.INTER_AREA)
        for a, b in (((tw // 2, 0), (tw // 2, th)), ((0, round(geo.base_y * z)), (tw, round(geo.base_y * z))),
                     ((0, round((geo.base_y - ARCH_H) * z)), (tw, round((geo.base_y - ARCH_H) * z)))):
            cv2.line(t, a, b, (0, 255, 255), 1)
        cv2.putText(t, n[-8:], (6, 20), 0, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(t, n[-8:], (6, 20), 0, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(t, (0, 0), (tw - 1, th - 1), (0, 0, 255) if p.get("待检查") else (40, 40, 40), 5 if p.get("待检查") else 1)
        tiles.append(t)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
