"""核对：网格视频第 j 帧 与 decord 读原视频第 j*step 帧（同样缩到高 448）是否一致；并核对帧数 = ceil(原帧数/step)。用 rekv 环境（有 decord）跑。"""
import sys, numpy as np
from decord import VideoReader, cpu
from PIL import Image
src, grid = sys.argv[1], sys.argv[2]
vr = VideoReader(src, ctx=cpu(0)); step = int(round(vr.get_avg_fps()) / 0.5)
gv = VideoReader(grid, ctx=cpu(0)); G = [gv[i].asnumpy() for i in range(len(gv))]
exp = len(range(0, len(vr), step)); print(f'网格帧数 {len(G)}，decord 期望 {exp}', 'OK' if len(G) == exp else 'MISMATCH')
H, W = G[0].shape[:2]
for j in [0, len(G) // 3, len(G) - 1]:
    d = {}
    for off in (-1, 0, 1):
        i = min(max(0, j * step + off), len(vr) - 1)
        x = np.asarray(Image.fromarray(vr[i].asnumpy()).resize((W, H), Image.BICUBIC)).astype(float)
        d[off] = np.abs(x - G[j].astype(float)).mean()
    print(f'  j={j}: 与原帧 j*step-1/+0/+1 的平均差 {d[-1]:.2f}/{d[0]:.2f}/{d[1]:.2f}', 'OK' if d[0] <= min(d.values()) + 1e-6 else '偏移?')
