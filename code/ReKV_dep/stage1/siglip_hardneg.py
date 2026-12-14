"""
第 1 阶段：为训练题挑「同视频难负例」。
每个视频按 ReKV 的 0.5fps 网格取帧（step = int(round(fps)/0.5)），用 SigLIP-so400m 算归一化图像特征（存 npz，fp16）。
每道题：证据网格帧 = 线索区间对应的网格下标；候选 = 距证据 ±GUARD 个网格以外的帧；
难度 = 与任一证据帧的最大余弦相似度；按难度降序取前 64 个写入 hard_idx（训练时取前 n 个）。
输出：<in>_hard.json（在原标注每题上加 hard_idx、hard_sim、ev_idx）。
"""
import os, sys, json, math, argparse
import numpy as np
import torch
from decord import VideoReader, cpu
from transformers import AutoProcessor, SiglipModel

SIGLIP = '/projects/_hdd/haiqian001/hf_cache/hub/models--google--siglip-so400m-patch14-384'


def grid_of(vr, sample_fps=0.5):
    step = int(round(vr.get_avg_fps()) / sample_fps)
    return list(range(0, len(vr), step))


def ev_grid(windows, n_grid, sample_fps=0.5):
    idx = set()
    for s, e in windows:
        for j in range(int(math.floor(s * sample_fps)), int(math.ceil(e * sample_fps)) + 1):
            if 0 <= j < n_grid:
                idx.add(j)
    return sorted(idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--anno', nargs='+', required=True)
    ap.add_argument('--feat_dir', required=True)
    ap.add_argument('--guard', type=int, default=2, help='证据前后各排除几个网格（0.5fps 下 1 个网格 = 2 秒）')
    ap.add_argument('--batch', type=int, default=64)
    a = ap.parse_args()
    os.makedirs(a.feat_dir, exist_ok=True)
    snap = sorted(os.listdir(f'{SIGLIP}/snapshots'))[0]
    path = f'{SIGLIP}/snapshots/{snap}'
    proc = AutoProcessor.from_pretrained(path)
    model = SiglipModel.from_pretrained(path, torch_dtype=torch.float16).cuda().eval()

    for anno_path in a.anno:
        anno = json.load(open(anno_path))
        stats = []
        for vi, v in enumerate(anno):
            fp = os.path.join(a.feat_dir, v['video_id'] + '.npy')
            vr = VideoReader(v['video_path'], ctx=cpu(0), num_threads=2)
            grid = grid_of(vr)
            if os.path.exists(fp):
                F = np.load(fp).astype(np.float32)
            else:
                feats = []
                with torch.inference_mode():
                    for b in range(0, len(grid), a.batch):
                        fr = vr.get_batch(grid[b:b + a.batch]).asnumpy()
                        x = proc(images=list(fr), return_tensors='pt')['pixel_values'].cuda().half()
                        f = model.get_image_features(pixel_values=x)
                        feats.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy())
                F = np.concatenate(feats).astype(np.float32)
                np.save(fp, F.astype(np.float16))
            for c in v['conversations']:
                ev = ev_grid(c['temporal_windows'], len(grid))
                c['ev_idx'] = ev
                if not ev:
                    c['hard_idx'], c['hard_sim'] = [], []
                    continue
                lo, hi = max(0, ev[0] - a.guard), min(len(grid) - 1, ev[-1] + a.guard)
                cand = np.array([j for j in range(len(grid)) if j < lo or j > hi])
                if len(cand) == 0:
                    c['hard_idx'], c['hard_sim'] = [], []
                    continue
                sim = (F[cand] @ F[ev].T).max(1)
                order = np.argsort(-sim)[:64]
                c['hard_idx'] = [int(cand[i]) for i in order]
                c['hard_sim'] = [round(float(sim[i]), 4) for i in order]
                rnd = (F[cand] @ F[ev].T).max(1).mean()
                stats.append((float(sim[order[:8]].mean()), float(rnd)))
            del vr
            if vi % 20 == 0:
                print(f'[{os.path.basename(anno_path)}] {vi + 1}/{len(anno)} videos', flush=True)
        out = anno_path.replace('.json', '_hard.json')
        json.dump(anno, open(out, 'w'), ensure_ascii=False)
        s = np.array(stats)
        print(f'写出 {out}：前 8 个难负例与证据的平均相似度 {s[:, 0].mean():.3f}，所有候选平均 {s[:, 1].mean():.3f}', flush=True)


if __name__ == '__main__':
    main()
