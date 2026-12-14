"""
线A 第 1 阶段：用 B0（不训练的 LLaVA-OV-7B）给训练题打分，筛「负例不含答案」「证据真有用」的题。
起因见 ~/vlm_agentic_rl/dependence/stage1/AUDIT_hardneg_2026-12-01.md（难负例约一半含答案）。

复用 train_dep.py 的 Model / Sampler / Frames / assemble / mc_prompt，输入与训练完全一致（采样用 epoch=0，即 dep_e1 实际见到的那一份）。
LoRA 的 B 初始化为 0，故 Model 的输出就是 B0。每题记录各条件下所有选项的 log p：
  null   不给视频
  only   只有证据帧
  pos    证据 + 同视频非证据帧（64 帧）
  same   同视频远处随机帧（64 帧）
  hard   8 个难负例 + 同视频远处随机帧（64 帧，训练所用）
  hard8  只有那 8 个难负例（与 only 帧数相近，最直接地检验「难负例本身含不含答案」）
输出 jsonl，一题一行；按视频分块（--num_chunks/--chunk_idx），支持断点续跑。
"""
import os
import sys
import json
import argparse

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_dep import Model, Sampler, Frames, assemble, mc_prompt, load_items, LETTERS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--anno', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--num_chunks', type=int, default=1)
    ap.add_argument('--chunk_idx', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--n_hard', type=int, default=8)
    ap.add_argument('--guard', type=int, default=2)
    ap.add_argument('--hard_max_sim', type=float, default=0.97)
    a = ap.parse_args()

    items = load_items(a.anno, '')
    for k, it in enumerate(items):
        it['k'] = k  # 在标注中的序号，作唯一键
    vids = sorted({it['video_id'] for it in items})
    mine_v = set(vids[a.chunk_idx::a.num_chunks])
    items = [it for it in items if it['video_id'] in mine_v]
    items.sort(key=lambda it: (it['video_id'], it['k']))
    if a.limit:
        items = items[:a.limit]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)['k'] for l in open(a.out)}
    print(f'chunk {a.chunk_idx}/{a.num_chunks}: {len(items)} 题，已完成 {len(done)}', flush=True)

    dev = 'cuda'
    M = Model(16, 32, dev, grad_ckpt=False)
    M.lm.eval()
    smp = Sampler(64, a.guard, a.n_hard, a.hard_max_sim)
    fr = Frames()
    f = open(a.out, 'a')
    for n, it in enumerate(items):
        if it['k'] in done:
            continue
        _, g = fr.grid(it['path'])
        spec = smp.build(it, len(g), 0, ['pos', 'same', 'hard'])
        sims = it.get('hard_sim') or [0.0] * len(it['hard'])
        hd = sorted([j for j, sv in zip(it['hard'], sims) if j < len(g) and sv <= a.hard_max_sim][:a.n_hard])
        spec['hard8'] = [('v', j) for j in hd] if hd else None
        prompt = mc_prompt(it['question'], it['choices'])
        rec = {'k': it['k'], 'video_id': it['video_id'], 'question': it['question'], 'correct': it['correct'],
               'sub_category': it['sub_category'], 'n_ev': len(spec['only']), 'n_choices': len(it['choices'])}
        with torch.inference_mode():
            rec['null'] = M.score(None, prompt, it['choices'], grad=False).tolist()
            for c in ('only', 'pos', 'same', 'hard', 'hard8'):
                if spec.get(c):
                    rec[c] = M.score(M.video_feats(assemble(fr, it, spec[c], None)), prompt, it['choices'], grad=False).tolist()
        f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        f.flush()
        if n % 50 == 0:
            print(f'{n + 1}/{len(items)}', flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    main()
