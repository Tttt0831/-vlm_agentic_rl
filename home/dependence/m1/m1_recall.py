"""
M1：离线比较粗筛方案的「候选召回」（只用 SigLIP 向量与证据标注，不需要 Qwen；登录节点 CPU 秒级）。
设计见 ../MEMORY_DESIGN_v0.md §7。调参只在开发集（CG 6 领域 v1 训练+验证）上做；测试集只用于核对与 M0 一致。

候选单元 = 段（连续网格帧）。变体：
  切段  fixed{2,4,8}：固定长度；change：在相邻帧相似度最低处切（目标平均长度 4，最短 2、最长 8）
  段分  max / mean：段内帧与查询相似度的最大值 / 均值
  查询  q：问题；qo：问题+全部选项；optmax：逐选项（问题+该选项）取最大；q+qo：两者相似度平均
  选段  top：按段分取前 N；mmr{λ}：段分 − λ·与已选段（段均值向量）的最大余弦，抑制重复的持续状态
指标：anyhit = 候选至少含 1 个证据帧的题占比（M0 中证据门只能在这种题上起作用）；recall = 证据帧被候选覆盖的平均比例；
      帧数 = 候选总帧数（决定证据门成本）。
用法：python3 m1_recall.py check | dev [数据集名…，默认 cg_train cg_val]
"""
import sys, json, math, itertools
import numpy as np

D = '/projects/haiqian001/vlm_agentic_rl/dependence'
SETS = {
    'cgbench_lr': dict(anno=f'{D}/data/cgbench_liferecord_mc_v1.json', frames=f'{D}/results/m0/siglip/cgbench_lr/frames', text=f'{D}/results/m0/siglip/cgbench_lr/text.jsonl'),
    'qaego4d': dict(anno=f'{D}/data/qaego4d_test_mc_v1.json', frames=f'{D}/results/m0/siglip/qaego4d/frames', text=f'{D}/results/m0/siglip/qaego4d/text.jsonl'),
    'cg_train': dict(anno=f'{D}/data/stage1_train_mc_hard_v1.json', frames=f'{D}/stage1_siglip', text=f'{D}/results/m1/siglip/cg_train/text.jsonl'),
    'cg_val': dict(anno=f'{D}/data/stage1_val_mc_hard_v1.json', frames=f'{D}/stage1_siglip', text=f'{D}/results/m1/siglip/cg_val/text.jsonl'),
}


def grid_for_windows(tw, n):
    s = set()
    for a, b in tw:
        for j in range(int(math.floor(a * 0.5)), int(math.ceil(b * 0.5)) + 1):
            if 0 <= j < n:
                s.add(j)
    return s


def load(name):
    cfg = SETS[name]
    txt = {}
    for l in open(cfg['text']):
        r = json.loads(l)
        txt[(r['video_id'], r['question'], r['occ'])] = r
    items, feats = [], {}
    for v in json.load(open(cfg['anno'])):
        F = np.load(f"{cfg['frames']}/{v['video_id']}.npy").astype(np.float32)
        feats[v['video_id']] = F
        occ = {}
        for c in v['conversations']:
            occ[c['question']] = occ.get(c['question'], 0) + 1
            oi = grid_for_windows(c.get('temporal_windows') or [], len(F))
            if not oi:
                continue
            t = txt[(v['video_id'], c['question'], occ[c['question']])]
            items.append({'vid': v['video_id'], 'oi': oi, 'q': np.array(t['t_q'], np.float32), 'qo': np.array(t['t_qo'], np.float32),
                          'opts': np.array(t['t_opts'], np.float32) if 't_opts' in t else None, 'sub': c.get('sub_category')})
    return items, feats


def segments(F, mode):
    n = len(F)
    if mode.startswith('fixed'):
        L = int(mode[5:])
        return [list(range(s, min(s + L, n))) for s in range(0, n, L)]
    # change：在相邻相似度最低处切，平均长度约 4，最短 2、最长 8
    sim = (F[1:] * F[:-1]).sum(1)
    k = max(1, n // 4)
    cuts = set((np.argsort(sim)[:k] + 1).tolist())
    segs, cur = [], [0]
    for j in range(1, n):
        if (j in cuts and len(cur) >= 2) or len(cur) >= 8:
            segs.append(cur); cur = []
        cur.append(j)
    segs.append(cur)
    return segs


def frame_sim(it, F, query):
    if query == 'q':
        return F @ it['q']
    if query == 'qo':
        return F @ it['qo']
    if query == 'q+qo':
        return (F @ it['q'] + F @ it['qo']) / 2
    if query == 'optmax':
        return (F @ it['opts'].T).max(1) if it['opts'] is not None else None
    raise ValueError(query)


def select(segs, seg_score, seg_mean, N, sel):
    if sel == 'top':
        return np.argsort(-seg_score)[:N].tolist()
    lam = float(sel[3:])
    chosen, maxsim = [], np.full(len(segs), -1.0)
    for _ in range(min(N, len(segs))):
        val = seg_score - lam * np.maximum(maxsim, 0)
        val[chosen] = -1e9
        i = int(np.argmax(val)); chosen.append(i)
        maxsim = np.maximum(maxsim, seg_mean @ seg_mean[i])
    return chosen


def evaluate(items, feats, seg_mode, agg, query, sel, N):
    hits, recs, nfr = [], [], []
    cache = {}
    for it in items:
        F = feats[it['vid']]
        if it['vid'] not in cache:
            segs = segments(F, seg_mode)
            mean = np.stack([F[s].mean(0) for s in segs]); mean /= np.linalg.norm(mean, axis=1, keepdims=True)
            cache[it['vid']] = (segs, mean)
        segs, mean = cache[it['vid']]
        fs = frame_sim(it, F, query)
        if fs is None:
            return None
        score = np.array([fs[s].max() if agg == 'max' else fs[s].mean() for s in segs])
        ch = select(segs, score, mean, N, sel)
        frames = {j for i in ch for j in segs[i]}
        cov = len(frames & it['oi']) / len(it['oi'])
        hits.append(cov > 0); recs.append(cov); nfr.append(len(frames))
    return 100 * np.mean(hits), 100 * np.mean(recs), np.mean(nfr)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'dev'
    if mode == 'check':
        for name in ('cgbench_lr', 'qaego4d'):
            items, feats = load(name)
            h, r, nf = evaluate(items, feats, 'fixed4', 'max', 'q', 'top', 16)
            print(f'{name}: M0 配置（固定 4 帧段、段内最大、只用问题、前 16 段）anyhit {h:.1f}%  recall {r:.1f}%  帧数 {nf:.1f}  n={len(items)}')
        return
    items, feats = [], {}
    names = sys.argv[2:] or ['cg_train', 'cg_val']
    for name in names:
        it, fe = load(name); items += it; feats.update(fe)
    print(f'开发集：{len(items)} 题 / {len(feats)} 视频')
    rows = []
    for seg_mode, agg, query, sel, N in itertools.product(['fixed4', 'fixed2', 'fixed8', 'change'], ['max', 'mean'],
                                                         ['q', 'qo', 'q+qo', 'optmax'], ['top', 'mmr0.3', 'mmr0.6'], [16, 32, 48]):
        res = evaluate(items, feats, seg_mode, agg, query, sel, N)
        if res is None:
            continue
        rows.append((seg_mode, agg, query, sel, N) + res)
        print(f'{seg_mode:7s} {agg:4s} {query:6s} {sel:6s} N={N:2d}  anyhit {res[0]:5.1f}%  recall {res[1]:5.1f}%  帧数 {res[2]:5.1f}', flush=True)
    json.dump(rows, open(f"{D}/results/m1/recall_{'_'.join(names)}.json", 'w'))


if __name__ == '__main__':
    main()
