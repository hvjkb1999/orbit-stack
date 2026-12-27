"""绕圈多重曝光：从一组照片到剪映草稿。

在 PyCharm 里用法：改下面两行，点运行。
第一次使用先装依赖：在 PyCharm 终端运行 pip install -r requirements.txt

步骤可以填：
  新建      在项目文件夹里放好 项目.yaml 和 分镜.yaml
  自动      对齐 → 叠加 → 延时 → 片尾 → 预览，做到需要你动手的地方为止
  对齐 / 修正 / 叠加 / 延时 / 片尾 / 找镜头 / 配音草稿 / 收配音 / 预览 / 草稿
"""
import sys

项目文件夹 = "/Users/你的用户名/照片/某某建筑"
步骤 = "自动"
只修这几张 = []          # 配合“修正”使用，例如 ["DSC02901"]；留空 = 只修自动标出的
强制重做 = False         # True = 即使没有变化也重做

if __name__ == "__main__":
    if len(sys.argv) >= 3:                  # 也可以：python 运行.py 项目文件夹 步骤
        项目文件夹, 步骤 = sys.argv[1], sys.argv[2]
        只修这几张 = [a for a in sys.argv[3:] if not a.startswith("--")] or 只修这几张
        强制重做 = "--重做" in sys.argv or 强制重做
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    from orbit.steps import run
    run(项目文件夹, 步骤, 强制重做, 只修这几张)
