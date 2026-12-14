"""Qwen3-VL-8B 闸门分析：与 LLaVA-OV-7B 同题同帧配对。按 README 登记的 G1/G2/G3 报告。
LLaVA 用 acc_argmax（与 Qwen 同口径：A–H 字母 log 概率取最大）。用法：python3 analyze_gate.py"""
import json, glob, sys, collections, re
sys.path.insert(0, '/home/haiqian001/vlm_agentic_rl/dependence')
import analyze as A
D = '/projects/haiqian001/vlm_agentic_rl/dependence'
Q = f'{D}/results/qwen8b_gate'
L = 'ABCDEFGH'


def qwen_rows(ds):
    d = collections.defaultdict(dict)
    for f in sorted(glob.glob(f'{Q}/{ds}_2_*.jsonl')):
        for l in open(f):
            r = json.loads(l)
            d[(r['video_id'], r['question'], r['occ'])][r['condition']] = r
    return d


def llava_rows(root):
    d = collections.defaultdict(dict)
    for mode in ('novideo', 'frame_ctrl', 'uniform'):
        for k, r in A.keyed(A.load_mode(root, mode)):
            if r.get('logp_correct') is not None:
                d[k][r['condition']] = r
    return d


def qtype(ds, k, r):
    if ds == 'qaego4d':
        return A.qtype_qaego4d(k[1])
    t = r.get('sub_category') or '?'
    return t + ('·计数' if re.search(r'\bhow many\b', k[1], re.I) else '')


def report(ds, root):
    qw, lv = qwen_rows(ds), llava_rows(root)
    keys = [k for k in qw if k in lv]
    print(f'\n===== {ds}：Qwen 已打分 {len(qw)} 题，与 LLaVA 配对 {len(keys)} 题 =====')
    if not keys:
        return
    conds = [('novideo', '不给视频'), ('fev_only', '只给证据'), ('fpad_s0', '证据+随机补齐'), ('random_s0', '随机 64 帧')]
    print(f"{'条件':14s} {'n':>4s} {'LLaVA':>6s} {'Qwen':>6s} {'差':>6s}  只Qwen对/只LLaVA对  p")
    for c, name in conds:
        ks = [k for k in keys if c in qw[k] and c in lv[k]]
        a = [qw[k][c]['acc_argmax'] for k in ks]; b = [lv[k][c]['acc_argmax'] for k in ks]
        m = A.mcnemar_exact(a, b)
        print(f'{name:12s} {len(ks):4d} {100*sum(b)/len(ks):6.1f} {100*sum(a)/len(ks):6.1f} {100*(sum(a)-sum(b))/len(ks):+6.1f}  {m[0]:4d}/{m[1]:<4d}  {m[2]:.3g}')
    for who, d in (('LLaVA', lv), ('Qwen', qw)):
        ks = [k for k in keys if 'fev_only' in d[k] and 'fpad_s0' in d[k]]
        a = [d[k]['fev_only']['acc_argmax'] for k in ks]; b = [d[k]['fpad_s0']['acc_argmax'] for k in ks]
        m = A.mcnemar_exact(a, b)
        ks2 = [k for k in ks if 'random_s0' in d[k]]
        du = [d[k]['fpad_s0']['logp_correct'] - d[k]['random_s0']['logp_correct'] for k in ks2]
        print(f'G2 {who}: 只给证据 − 证据+干扰 = {100*(sum(a)-sum(b))/len(ks):+.1f}（{m[0]}/{m[1]}，p={m[2]:.3g}）；'
              f'用上 s(证据+补齐)−s(随机) = {sum(du)/len(du):+.3f} nats（n={len(ks2)}）')
    # 按题型
    print('按题型（Qwen / LLaVA；不给视频 → 只给证据 → 证据+干扰）：')
    g = collections.defaultdict(list)
    for k in keys:
        g[qtype(ds, k, qw[k].get('novideo', {}))].append(k)
    for t, ks in sorted(g.items(), key=lambda x: -len(x[1])):
        def acc(d, c):
            v = [d[k][c]['acc_argmax'] for k in ks if c in d[k]]
            return 100 * sum(v) / len(v) if v else float('nan')
        flag = '' if len(ks) >= 100 else ' *'
        print(f'  {t:28s} n={len(ks):4d}  Qwen {acc(qw,"novideo"):5.1f}→{acc(qw,"fev_only"):5.1f}→{acc(qw,"fpad_s0"):5.1f}   '
              f'LLaVA {acc(lv,"novideo"):5.1f}→{acc(lv,"fev_only"):5.1f}→{acc(lv,"fpad_s0"):5.1f}{flag}')
    print('  * n<100，不下结论')


def report_train():
    qw = qwen_rows('cg_train')
    if not qw:
        return
    lv = {}
    for f in glob.glob(f'{D}/results/stage1_filter/train_2_*.jsonl'):
        for l in open(f):
            r = json.loads(l); lv[(r['video_id'], r['question'])] = r
    ok = lambda r, c: c in r and max(range(len(r[c])), key=lambda i: r[c][i]) == L.index(r['correct'])
    keys = [k for k in qw if (k[0], k[1]) in lv]
    print(f'\n===== CG 训练抽样：Qwen {len(qw)} 题，与 LLaVA 筛选结果配对 {len(keys)} 题 =====')
    if not keys:
        return
    for c in ('null', 'only', 'pos', 'same', 'hard8'):
        ks = [k for k in keys if c in qw[k] and c in lv[(k[0], k[1])]]
        a = [qw[k][c]['acc_argmax'] for k in ks]; b = [float(ok(lv[(k[0], k[1])], c)) for k in ks]
        print(f'  {c:6s} n={len(ks):4d}  LLaVA {100*sum(b)/len(ks):5.1f}  Qwen {100*sum(a)/len(ks):5.1f}')
    for who, get in (('Qwen', lambda k, c: qw[k][c]['acc_argmax'] if c in qw[k] else None),
                     ('LLaVA', lambda k, c: float(ok(lv[(k[0], k[1])], c)) if c in lv[(k[0], k[1])] else None)):
        ks = [k for k in keys if get(k, 'only') is not None and get(k, 'hard8') is not None]
        clean = sum(1 for k in ks if get(k, 'only') == 1 and get(k, 'hard8') == 0)
        print(f'  G3 {who}: 只给证据对且只给 8 个难负例错 {clean}/{len(ks)} = {100*clean/len(ks):.1f}%；'
              f'难负例下答对 {100*sum(get(k,"hard8") for k in ks)/len(ks):.1f}%')


if __name__ == '__main__':
    report('qaego4d', f'{D}/results/qaego4d')
    report('cgbench_lr', f'{D}/results/cgbench')
    report_train()
