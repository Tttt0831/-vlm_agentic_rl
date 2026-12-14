"""
线A：Qwen3-VL-8B 帧级小闸门（2026-12-01）。只推理，原生 HF（cc_train 环境，transformers 4.57.6）。

问题：换成更强的基座后，(1) 给证据是否明显更强；(2) 混入同视频干扰是否仍掉分；(3) 难负例是否仍常含答案。
帧与 LLaVA-OV 的第 0 阶段/筛选作业逐题完全相同（取帧函数原样搬来，crc32 种子），可配对比较：
  测试集（benchmark v1.1 子集）：novideo / fev_only / fpad_s0 / random_s0
      = LLaVA 的 novideo、frame_ctrl 的 fev_only/fpad_s0、uniform 模式的 random_s0
  训练集抽样（cg_train v1 子集，--train_sample 题）：null / only / pos / same / hard8
      = LLaVA 筛选作业（stage1/filter_b0.py，采样 epoch 0）的同名条件
帧处理：每帧按原宽高比缩放到面积≈448²、边长为 32 的倍数（约 192–209 token/帧，与 LLaVA 每帧 196 相当）；
每帧重复一次，使 Qwen3-VL 的「两帧合一」时间块只含这一帧，时间戳 = 网格下标 × 2 秒（真实时间）。
提示：chat 模板（无 system）+ 与 LLaVA 相同的题面「Question…Options…Only give the best option.」，助手前缀「Best option: (」，
读最后位置 A–H 字母的 log 概率（argmax 计准确率）。
"""
import os
import sys
import json
import math
import glob
import zlib
import random
import argparse
from collections import defaultdict

import numpy as np
import torch
import av
from PIL import Image

LETTERS = 'ABCDEFGH'
MODEL = glob.glob('/projects/_hdd/haiqian001/hf_cache/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/*')[0]
QA_GRID_DIR = '/projects/haiqian001/vlm_agentic_rl/cache/qaego4d_grid448'
REKV_DIR = '/projects/haiqian001/vlm_agentic_rl/code/ReKV'
SAMPLE_FPS = 0.5
K = 64
TARGET_AREA = 448 * 448


# ---------- 取帧函数：原样来自 ReKV_dep/video_qa/dep_diag_vqa.py 与 stage1/train_dep.py ----------
def stable_seed(*parts):
    return zlib.crc32('|'.join(str(p) for p in parts).encode()) & 0xffffffff


def even_pick(seq, k):
    seq = list(seq)
    n = len(seq)
    if n <= k:
        return seq
    return [seq[int((i + 0.5) * n / k)] for i in range(k)]


def grid_for_windows(tw, n_grid):
    idxs = set()
    for (s, e) in tw:
        for j in range(int(math.floor(s * SAMPLE_FPS)), int(math.ceil(e * SAMPLE_FPS)) + 1):
            if 0 <= j < n_grid:
                idxs.add(j)
    return sorted(idxs)


def rand_idx(video_id, seed, n, k):
    if n <= k:
        return list(range(n))
    rng = random.Random(stable_seed(video_id, 'rand', seed))
    return sorted(rng.sample(range(n), k))


def pad_oracle(oracle_idx, ridx, k, video_id, seed):
    oi = even_pick(oracle_idx, k)
    oset = set(oi)
    rest = [x for x in ridx if x not in oset]
    need = max(0, min(k, len(ridx)) - len(oi))
    rng = random.Random(stable_seed(video_id, 'pad', seed))
    keep = sorted(rng.sample(rest, min(need, len(rest))))
    return sorted(oi + keep)


def sampler_build(it, n_grid, epoch, conds, k=64, guard=2, n_hard=8, hard_max_sim=0.97):
    """train_dep.Sampler.build 的原样拷贝（只保留 pos/only/same/hard 的随机数调用顺序）。"""
    rng = random.Random(stable_seed(it['video_id'], it['question'], epoch))
    ev = [j for j in it['ev'] if j < n_grid]
    if len(ev) > k:
        ev = [ev[int((i + 0.5) * len(ev) / k)] for i in range(k)]
    evs = set(ev)
    lo, hi = max(0, min(ev) - guard), min(n_grid - 1, max(ev) + guard)
    non_ev = [j for j in range(n_grid) if j not in evs]
    far = [j for j in range(n_grid) if j < lo or j > hi]
    out = {'pos': sorted(ev + rng.sample(non_ev, min(len(non_ev), k - len(ev)))), 'only': ev}
    if 'same' in conds:
        out['same'] = sorted(rng.sample(far, min(len(far), k))) if far else None
    if 'hard' in conds:
        sims = it.get('hard_sim') or [0.0] * len(it['hard'])
        hd = [j for j, sv in zip(it['hard'], sims) if j < n_grid and sv <= hard_max_sim][:n_hard]
        rest = [j for j in far if j not in set(hd)]
        out['hard'] = sorted(hd + rng.sample(rest, min(len(rest), k - len(hd)))) if (hd and far) else None
        out['hard8'] = sorted(hd) if hd else None
    return out


# ---------- 读帧 ----------
def read_grid(dataset, video_id, video_path):
    """返回 0.5fps 网格帧（list of HxWx3 uint8）。
    QAEgo4D：读预抽的网格视频（第 j 帧 = 原视频第 j*step 帧，见 extract_qaego4d_grid.sh）；
    CG-Bench：读 1fps/448 转码缓存，step = int(round(fps)/0.5)，与 decord 版 ReKV 一致。"""
    path = f'{QA_GRID_DIR}/{video_id}.mp4' if dataset == 'qaego4d' else video_path
    with av.open(path) as c:
        s = c.streams.video[0]
        fps = float(s.average_rate) if s.average_rate else 1.0
        frames = [f.to_ndarray(format='rgb24') for f in c.decode(video=0)]
    step = 1 if dataset == 'qaego4d' else int(round(fps) / SAMPLE_FPS)
    return frames[::step]


def target_hw(h, w):
    a = w / h
    H = max(32, int(round(math.sqrt(TARGET_AREA / a) / 32)) * 32)
    W = max(32, int(round(math.sqrt(TARGET_AREA * a) / 32)) * 32)
    return H, W


class Scorer:
    def __init__(self, device='cuda'):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.proc = AutoProcessor.from_pretrained(MODEL)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL, dtype=torch.bfloat16, attn_implementation='sdpa', device_map=device).eval()
        self.device = device
        self._conv3d_to_linear()
        self.letter_ids = [self.proc.tokenizer.encode(L, add_special_tokens=False)[0] for L in LETTERS]
        for L in LETTERS:
            assert len(self.proc.tokenizer.encode(L, add_special_tokens=False)) == 1

    def _conv3d_to_linear(self):
        """视觉 patch_embed 的 Conv3d（stride=kernel）换成等价 Linear。torch 2.9.1+cuDNN 9.10 下 bf16 Conv3d 单次 64 帧要 ~171 秒，
        Linear ≈0 秒，输出差异在 bf16 舍入量级（最大 0.03，均值幅度 0.23）。见 profile_vision.py。"""
        pe = self.model.model.visual.patch_embed
        conv = pe.proj
        lin = torch.nn.Linear(conv.weight[0].numel(), conv.out_channels, bias=conv.bias is not None,
                              device=conv.weight.device, dtype=conv.weight.dtype)
        with torch.no_grad():
            lin.weight.copy_(conv.weight.reshape(conv.out_channels, -1))
            if conv.bias is not None:
                lin.bias.copy_(conv.bias)

        class LinearPatchEmbed(torch.nn.Module):
            def __init__(s):
                super().__init__()
                s.lin, s.embed_dim = lin, conv.out_channels

            def forward(s, x):
                return s.lin(x.view(-1, s.lin.in_features).to(s.lin.weight.dtype)).view(-1, s.embed_dim)

        self.model.model.visual.patch_embed = LinearPatchEmbed()

    @staticmethod
    def question_text(q, choices):
        opts = '\n'.join(f'({LETTERS[i]}) {c}' for i, c in enumerate(choices))
        return f'Question: {q}\nOptions:\n{opts}\nOnly give the best option.'

    @torch.inference_mode()
    def score(self, grid_frames, idx, q, choices):
        """idx=None 表示不给视频。返回各选项字母 log 概率列表与视觉 token 数。"""
        content = ([{'type': 'video'}] if idx is not None else []) + [{'type': 'text', 'text': self.question_text(q, choices)}]
        text = self.proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False,
                                            add_generation_prompt=True) + 'Best option: ('
        kw = {}
        if idx is not None:
            h, w = grid_frames[0].shape[:2]
            H, W = target_hw(h, w)
            fr = np.stack([np.asarray(Image.fromarray(grid_frames[j]).resize((W, H), Image.BICUBIC)) for j in idx for _ in range(2)])
            kw = dict(videos=[fr], video_metadata=[{'fps': SAMPLE_FPS, 'frames_indices': [j for j in idx for _ in range(2)],
                                                    'total_num_frames': len(grid_frames)}],
                      do_sample_frames=False, do_resize=False)
        inp = self.proc(text=[text], return_tensors='pt', **kw).to(self.device)
        out = self.model(**inp, logits_to_keep=1)
        lp = torch.log_softmax(out.logits[0, -1].float(), -1)
        nv = int((inp['input_ids'][0] == self.proc.tokenizer.convert_tokens_to_ids('<|video_pad|>')).sum())
        return [float(lp[self.letter_ids[i]]) for i in range(len(choices))], nv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=['qaego4d', 'cgbench_lr', 'cg_train'])
    ap.add_argument('--anno', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--num_chunks', type=int, default=1)
    ap.add_argument('--chunk_idx', type=int, default=0)
    ap.add_argument('--limit_videos', type=int, default=0)
    ap.add_argument('--train_sample', type=int, default=500)
    a = ap.parse_args()

    anno = json.load(open(a.anno))
    items = []  # (video, conv, occ)
    for v in anno:
        occ = defaultdict(int)
        for c in v['conversations']:
            occ[c['question']] += 1
            if 'choices' in c:
                items.append((v, c, occ[c['question']]))
    if a.dataset == 'cg_train':
        rng = random.Random(0)
        items = [x for x in items if x[1].get('ev_idx')]
        items = sorted(rng.sample(items, min(a.train_sample, len(items))), key=lambda x: (x[0]['video_id'], x[2]))
    vids = sorted({v['video_id'] for v, _, _ in items})
    mine = set(vids[a.chunk_idx::a.num_chunks])
    if a.limit_videos:
        mine = set(sorted(mine)[:a.limit_videos])
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)['video_id'] for l in open(a.out)}
    by_vid = defaultdict(list)
    for v, c, o in items:
        if v['video_id'] in mine and v['video_id'] not in done:
            by_vid[v['video_id']].append((v, c, o))
    print(f'{a.dataset} chunk {a.chunk_idx}/{a.num_chunks}: {sum(map(len, by_vid.values()))} 题 / {len(by_vid)} 视频（已完成视频 {len(done)}）', flush=True)

    S = Scorer()
    f = open(a.out, 'a')
    for n, (vid, qs) in enumerate(sorted(by_vid.items())):
        v0 = qs[0][0]
        vpath = v0['video_path'] if os.path.isabs(v0['video_path']) else os.path.join(REKV_DIR, v0['video_path'])
        grid = read_grid('qaego4d' if a.dataset == 'qaego4d' else 'cg', vid, vpath)
        n_grid = len(grid)
        k = min(K, n_grid)
        rows = []
        for v, c, occ in qs:
            choices = c['choices']
            correct = LETTERS[choices.index(c['answer'])]
            base = {'video_id': vid, 'question': c['question'], 'occ': occ, 'correct': correct, 'n_choices': len(choices),
                    'n_grid': n_grid, 'sub_category': c.get('sub_category')}
            if a.dataset == 'cg_train':
                it = {'video_id': vid, 'question': c['question'], 'ev': c['ev_idx'], 'hard': c.get('hard_idx', []),
                      'hard_sim': c.get('hard_sim', [])}
                sp = sampler_build(it, n_grid, 0, ['pos', 'same', 'hard'])
                conds = {'null': None, 'only': sp['only'], 'pos': sp['pos'], 'same': sp['same'], 'hard8': sp.get('hard8')}
            else:
                oi = grid_for_windows(c.get('temporal_windows') or [], n_grid)
                conds = {'novideo': None}
                if oi:
                    conds.update({'fev_only': even_pick(oi, k), 'fpad_s0': pad_oracle(oi, rand_idx(vid, 0, n_grid, k), k, vid, 0)})
                conds['random_s0'] = rand_idx(vid, 0, n_grid, k)
            for cond, idx in conds.items():
                if cond not in ('null', 'novideo') and not idx:
                    continue
                lp, nv = S.score(grid, idx, c['question'], choices)
                rows.append({**base, 'condition': cond, 'letter_logp': dict(zip(LETTERS, lp)),
                             'logp_correct': lp[LETTERS.index(correct)],
                             'acc_argmax': float(int(np.argmax(lp)) == LETTERS.index(correct)),
                             'n_frames': (len(idx) if idx else 0), 'n_vis_tokens': nv})
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
        f.flush()
        print(f'[{n + 1}/{len(by_vid)}] {vid} n_grid={n_grid} 题 {len(qs)}', flush=True)
        del grid
    print('done', flush=True)


if __name__ == '__main__':
    main()
