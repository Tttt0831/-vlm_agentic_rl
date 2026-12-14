"""
M0 基线（设计见 ../MEMORY_DESIGN_v0.md §5）：免训练检索基线，Qwen3-VL-8B 帧级打分（复用 qwen/qwen_gate.py 的 Scorer、取帧、网格）。
每题条件（帧下标都是 0.5fps 网格下标，按时间排序、带真实时间戳）：
  uniform64            均匀 64 帧
  sigq_k{8,16,32,64}   SigLIP「问题文本 ↔ 帧」相似度最高的 k 帧
  sigqo_k16            同上，文本 = 问题 + 选项
  segsig4              固定切段（每段 4 个网格帧 = 8 秒），段分 = 段内最大相似度，取前 4 段（≤16 帧）
  gate4                SigLIP 前 16 段为候选 → 证据门逐段打分（Yes−No 对数概率差）→ 取前 4 段
  gatepos              候选中证据门 Yes>No 的段（上限 16 段；一段都没有则取证据门最高的 1 段）
另记录：每个条件的帧下标、对标注证据的召回/精度、候选 16 段是否覆盖证据、每次证据门的耗时。
随机 64 帧 / 证据+补齐 / 只给证据 / 不给视频 沿用闸门结果（同帧同打分），分析时配对。
"""
import os, sys, json, time, glob, argparse
from collections import defaultdict
import numpy as np
import torch

sys.path.insert(0, '/home/haiqian001/vlm_agentic_rl/dependence/qwen')
import qwen_gate as G  # noqa: E402

SEG = 4
N_CAND = 16


class GateScorer(G.Scorer):
    def __init__(self):
        super().__init__()
        tok = self.proc.tokenizer
        self.yes, self.no = tok.encode('Yes', add_special_tokens=False), tok.encode('No', add_special_tokens=False)
        assert len(self.yes) == 1 and len(self.no) == 1, (self.yes, self.no)
        self.yes, self.no = self.yes[0], self.no[0]

    @torch.inference_mode()
    def gate(self, grid_frames, idx, q, choices):
        """这几帧能否帮助回答：返回 log p(Yes) − log p(No)。"""
        opts = '\n'.join(f'({G.LETTERS[i]}) {c}' for i, c in enumerate(choices))
        prompt = (f'Question: {q}\nOptions:\n{opts}\n'
                  'Do these video frames contain visual information that helps answer the question? Answer Yes or No.')
        text = self.proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'video'}, {'type': 'text', 'text': prompt}]}],
                                            tokenize=False, add_generation_prompt=True)
        h, w = grid_frames[0].shape[:2]
        H, W = G.target_hw(h, w)
        from PIL import Image
        fr = np.stack([np.asarray(Image.fromarray(grid_frames[j]).resize((W, H), Image.BICUBIC)) for j in idx for _ in range(2)])
        inp = self.proc(text=[text], return_tensors='pt', videos=[fr],
                        video_metadata=[{'fps': G.SAMPLE_FPS, 'frames_indices': [j for j in idx for _ in range(2)], 'total_num_frames': len(grid_frames)}],
                        do_sample_frames=False, do_resize=False).to(self.device)
        lp = torch.log_softmax(self.model(**inp, logits_to_keep=1).logits[0, -1].float(), -1)
        return float(lp[self.yes] - lp[self.no])


def topk_frames(sim, k):
    return sorted(np.argsort(-sim)[:k].tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=['qaego4d', 'cgbench_lr'])
    ap.add_argument('--anno', required=True)
    ap.add_argument('--feat', required=True, help='siglip_feats.py 的输出根目录')
    ap.add_argument('--out', required=True)
    ap.add_argument('--num_chunks', type=int, default=1)
    ap.add_argument('--chunk_idx', type=int, default=0)
    ap.add_argument('--limit_videos', type=int, default=0)
    a = ap.parse_args()

    txt = {}
    for l in open(f'{a.feat}/{a.dataset}/text.jsonl'):
        r = json.loads(l)
        txt[(r['video_id'], r['question'], r['occ'])] = (np.array(r['t_q'], dtype=np.float32), np.array(r['t_qo'], dtype=np.float32))
    anno = json.load(open(a.anno))
    vids = sorted({v['video_id'] for v in anno})
    by_vid = {v['video_id']: v for v in anno}
    out_dir = os.path.dirname(os.path.abspath(a.out))
    claim_dir = f'{out_dir}/claims/{a.dataset}'

    def all_done():
        # 所有作业写到 <dataset>_2_*.jsonl，已完成视频以其中任一文件为准（冒烟输出不计）
        d = set()
        for fp in glob.glob(f'{out_dir}/{a.dataset}_2_*.jsonl'):
            d |= {json.loads(l)['video_id'] for l in open(fp)}
        return d

    if a.limit_videos:  # 冒烟：只跑指定数量，不领任务
        order, use_claims = vids[:a.limit_videos], False
    else:
        # 领任务：先跑自己分块，再顺带跑其他分块中没人领的视频（另一作业排不上时由本作业补完）
        mine = vids[a.chunk_idx::a.num_chunks]
        order, use_claims = mine + [v for v in vids if v not in set(mine)], True
        os.makedirs(claim_dir, exist_ok=True)

    def claim(vid):
        if not use_claims:
            return True
        p = f'{claim_dir}/{vid}'
        try:
            os.mkdir(p)
            return True
        except FileExistsError:
            # 领了但超过 2 小时仍没写出结果（作业被杀等）→ 收回重领
            if time.time() - os.path.getmtime(p) > 7200 and vid not in all_done():
                os.utime(p)
                return True
            return False

    done = all_done() if use_claims else set()
    todo = [v for v in order if v not in done]
    print(f'{a.dataset} chunk {a.chunk_idx}/{a.num_chunks}: 待做 {len(todo)} 视频（全局已完成 {len(done)}）', flush=True)

    S = GateScorer()
    f = open(a.out, 'a')
    for n, vid in enumerate(todo):
        if not claim(vid):
            continue
        v = by_vid[vid]
        vpath = v['video_path'] if os.path.isabs(v['video_path']) else os.path.join(G.REKV_DIR, v['video_path'])
        grid = G.read_grid('qaego4d' if a.dataset == 'qaego4d' else 'cg', vid, vpath)
        F = np.load(f'{a.feat}/{a.dataset}/frames/{vid}.npy').astype(np.float32)
        n_grid = len(grid)
        assert F.shape[0] == n_grid, (vid, F.shape, n_grid)
        segs = [list(range(s, min(s + SEG, n_grid))) for s in range(0, n_grid, SEG)]
        rows, occ = [], defaultdict(int)
        for c in v['conversations']:
            occ[c['question']] += 1
            key = (vid, c['question'], occ[c['question']])
            tq, tqo = txt[key]
            sim_q, sim_qo = F @ tq, F @ tqo
            choices = c['choices']
            correct = G.LETTERS[choices.index(c['answer'])]
            oi = set(G.grid_for_windows(c.get('temporal_windows') or [], n_grid))
            seg_score = np.array([sim_q[s].max() for s in segs])
            cand = np.argsort(-seg_score)[:N_CAND].tolist()
            gate_scores, gate_time = [], 0.0
            for si in cand:
                t0 = time.time()
                gate_scores.append(S.gate(grid, segs[si], c['question'], choices))
                gate_time += time.time() - t0
            order = [cand[i] for i in np.argsort(-np.array(gate_scores))]
            pos = [cand[i] for i, g in enumerate(gate_scores) if g > 0] or order[:1]
            conds = {'uniform64': G.even_pick(range(n_grid), min(64, n_grid))}
            for k in (8, 16, 32, 64):
                conds[f'sigq_k{k}'] = topk_frames(sim_q, min(k, n_grid))
            conds['sigqo_k16'] = topk_frames(sim_qo, min(16, n_grid))
            conds['segsig4'] = sorted(j for si in np.argsort(-seg_score)[:4] for j in segs[si])
            conds['gate4'] = sorted(j for si in order[:4] for j in segs[si])
            conds['gatepos'] = sorted(j for si in pos for j in segs[si])
            base = {'video_id': vid, 'question': c['question'], 'occ': occ[c['question']], 'correct': correct, 'n_grid': n_grid,
                    'n_ev': len(oi), 'sub_category': c.get('sub_category')}
            cand_frames = {j for si in cand for j in segs[si]}
            meta = {'cand_segs': cand, 'gate_scores': [round(g, 4) for g in gate_scores], 'gate_time': round(gate_time, 2),
                    'cand_recall': (len(cand_frames & oi) / len(oi)) if oi else None}
            for cond, idx in conds.items():
                lp, nv = S.score(grid, idx, c['question'], choices)
                hit = len(set(idx) & oi)
                rows.append({**base, 'condition': cond, 'idx': idx, 'letter_logp': dict(zip(G.LETTERS, lp)),
                             'logp_correct': lp[G.LETTERS.index(correct)], 'acc_argmax': float(int(np.argmax(lp)) == G.LETTERS.index(correct)),
                             'n_frames': len(idx), 'n_vis_tokens': nv,
                             'recall': (hit / len(oi)) if oi else None, 'precision': hit / len(idx) if idx else None,
                             **(meta if cond in ('gate4', 'gatepos') else {})})
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
        f.flush()
        print(f'[{n + 1}/{len(todo)}] {vid} n_grid={n_grid} 题 {len(v["conversations"])}', flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    main()
