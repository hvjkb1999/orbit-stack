"""手动修正：自动对齐认错的照片，用鼠标点四下就行。"""
import json

import cv2
import numpy as np

STEPS = [("LEFT edge", "左"), ("RIGHT edge", "右"), ("TOP", "顶"), ("BASE", "底")]


class Clicker:
    """界面和计算分开写，方便测试。坐标是“摆正后”的画面。"""

    def __init__(self, geo, view, pad):
        self.geo, self.view, self.pad, self.pts = geo, view, pad, []

    def click(self, x, y):
        if len(self.pts) < 4:
            self.pts.append((x / self.view, y / self.view - self.pad))

    def result(self):
        if len(self.pts) < 4:
            return None
        l, r, t, b = self.pts[0][0], self.pts[1][0], self.pts[2][1], self.pts[3][1]
        if b - t < 50 or abs(r - l) < 20:
            return None
        return {"左": round(min(l, r), 1), "右": round(max(l, r), 1), "顶": round(t, 1), "底": round(b, 1)}


def run(geo, params, small, only=None, view=0.7, log=print):
    """逐张显示需要检查的照片，返回 {照片名: 点击结果}。"""
    todo = only or [n for n, p in params.items() if p.get("待检查")]
    done, pad = {}, 260
    if not todo:
        log("没有需要修正的照片。想修指定的几张，把照片名写进 运行.py 的 只修这几张")
        return done
    log(f"共 {len(todo)} 张。每张依次点：建筑左边缘、右边缘、顶部、底边。")
    log("回车=确认并看下一张  退格=重点  空格=跳过  Esc=结束（请先把输入法切到英文）")
    win = "orbit-fix"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    for i, n in enumerate(todo, 1):
        size = (round(geo.W * view), round((geo.H + pad) * view))
        im = cv2.warpPerspective(small[n], np.diag([view, view, 1.0]) @ geo.level(params[n]["v"], pad), size, flags=cv2.INTER_AREA)
        c = Clicker(geo, view, pad)
        cv2.setMouseCallback(win, lambda e, x, y, *_: c.click(x, y) if e == cv2.EVENT_LBUTTONDOWN else None)
        log(f"  {i}/{len(todo)} {n}  原因：{params[n].get('待检查') or '手动指定'}")
        while True:
            show, k = im.copy(), len(c.pts)
            for j, (x, y) in enumerate(c.pts):
                x, y = int(x * view), int((y + pad) * view)
                a, b = ((x, 0), (x, size[1])) if j < 2 else ((0, y), (size[0], y))
                cv2.line(show, a, b, (0, 255, 255), 1)
            tip = f"{n}  [{i}/{len(todo)}]  " + (f"click {k + 1}: {STEPS[k][0]}" if k < 4 else "ENTER = OK, BACKSPACE = redo")
            cv2.putText(show, tip, (16, 32), 0, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(show, tip, (16, 32), 0, 0.8, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(win, show)
            key = cv2.waitKey(30) & 0xFF
            if key in (8, 127):
                c.pts.clear()
            elif key in (10, 13) and k == 4:
                if c.result():
                    done[n] = c.result()
                    break
                log("  这四下的位置不合理，请重点")
                c.pts.clear()
            elif key == 32:
                break
            elif key == 27:
                cv2.destroyAllWindows()
                return done
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    return done
