"""
线A 第 0 阶段分析：需要 / 用上 / 无害 / oracle 差距 + 四格分类 + 配对检验。
只依赖 numpy（登录节点可跑）。

用法：python3 analyze.py <results_root> --dataset qaego4d [--out summary.json]
  results_root 下有 rekv/ uniform/ novideo/ 子目录，各含若干 *.partial.jsonl（多 chunk 自动合并）。

定义（每题，s = 正确字母 log 概率）：
  需要  Δn = s(E) − s(∅)
  用上  Δu = s(E) − mean_k s(E'_k)       E' = 同视频随机块/帧，K 个种子
  无害  h  = mean_k s(E'_k) − s(∅)       应 ≈ 0，显著 < 0 表示给错证据会崩
  oracle 差距 g = mean s(O) − s(E)
死区 τ：随机 vs 随机零分布 d = s(E'_i) − mean_{j≠i} s(E'_j)，取 |d| 的 95 分位（按方法、数据集汇总）。
四格（Δn>τ 记「需要」，Δu>τ 记「用上」）：
  真依赖(需要∧用上) / 看什么都行(需要∧¬用上) / 有用但多余(¬需要∧用上) / 摆设(¬需要∧¬用上)
统计：Δ 的均值用配对 bootstrap 95% CI + 符号翻转置换 p；准确率差用精确 McNemar；比例用 Wilson CI。
每组 n < 100 标「不下结论」。
"""
import os
import re
import sys
import glob
import json
import math
import argparse
from collections import defaultdict

import numpy as np

MIN_N = 100
ER_KEY = "E'(3种子均值)"
METHODS = {
    'rekv': {'E': 'internal', 'R': 'random_s', 'O': 'oracle_pad_s', 'extra': ['uniform_blocks', 'oracle_only']},
    'uniform': {'E': 'uniform', 'R': 'random_s', 'O': 'oracle_window', 'extra': ['othervid']},
}


def qtype_qaego4d(q):
    s = q.strip().lower()
    if s.startswith(('how many', 'how much')):
        return '计数'
    if s.startswith(('what color', 'what colour')):
        return '颜色'
    if s.startswith(('where', 'in what', 'in which')):
        return '位置'
    if s.startswith('who'):
        return '人物'
    if s.startswith(('did i', 'do i', 'is ', 'was ', 'were ', 'are ', 'does ', 'have i', 'has ')):
        return '是否'
    return '物体/动作'


def qtype(row, dataset):
    if dataset == 'qaego4d':
        return qtype_qaego4d(row['question'])
    if dataset == 'cgbench':
        return row.get('sub_category', '未知')
    if dataset == 'mlvu':
        return row.get('task', '未知')
    return '全部'


def load_mode(root, mode):
    rows = []
    for f in sorted(glob.glob(os.path.join(root, mode, '*.partial.jsonl'))):
        with open(f) as fh:
            rows += [json.loads(l) for l in fh if l.strip()]
    return rows


def wilson(k, n, z=1.96):
    if n == 0:
        return (float('nan'),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def mcnemar_exact(a, b):
    """a, b: 0/1 数组（同一批题）。返回 (只a对, 只b对, 双侧精确 p)。"""
    a = np.asarray(a, int)
    b = np.asarray(b, int)
    n10 = int(((a == 1) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum())
    n = n10 + n01
    if n == 0:
        return n10, n01, 1.0
    k = min(n10, n01)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n * 2
    return n10, n01, min(1.0, p)


def boot_ci(x, rng, B=10000):
    x = np.asarray(x, float)
    if len(x) == 0:
        return float('nan'), float('nan'), float('nan')
    idx = rng.integers(0, len(x), size=(B, len(x)))
    m = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def signflip_p(x, rng, B=10000):
    x = np.asarray(x, float)
    if len(x) == 0:
        return float('nan')
    obs = abs(x.mean())
    signs = rng.choice([-1.0, 1.0], size=(B, len(x)))
    null = np.abs((signs * x).mean(1))
    return float((1 + (null >= obs - 1e-12).sum()) / (B + 1))


def keyed(rows):
    """(video_id, question, occurrence) 作键：同一视频里重复出现的同一问题按出现次序区分（各模式写入顺序一致）。"""
    occ = defaultdict(int)
    out = []
    for r in rows:
        base = (r['video_id'], r['question'])
        occ[(base, r['condition'])] += 1
        out.append((base + (occ[(base, r['condition'])],), r))
    return out


def build(root, dataset):
    nov = {k: r for k, r in keyed(load_mode(root, 'novideo')) if r.get('logp_correct') is not None}
    out = {}
    for method, spec in METHODS.items():
        rows = load_mode(root, method)
        if not rows:
            continue
        per_q = defaultdict(dict)
        for k, r in keyed(rows):
            per_q[k][r['condition']] = r
        recs = []
        for key, conds in per_q.items():
            if key not in nov or spec['E'] not in conds:
                continue
            rs = sorted(c for c in conds if c.startswith(spec['R']) and conds[c].get('logp_correct') is not None)
            if len(rs) < 2:
                continue
            os_ = [c for c in conds if c.startswith(spec['O']) and conds[c].get('logp_correct') is not None]
            E = conds[spec['E']]
            rec = {
                'key': key, 'type': qtype(E, dataset),
                'sE': E['logp_correct'], 'aE': E['acc_free'],
                's0': nov[key]['logp_correct'], 'a0': nov[key]['acc_free'],
                'sR': [conds[c]['logp_correct'] for c in rs], 'aR': [conds[c]['acc_free'] for c in rs],
                'sO': [conds[c]['logp_correct'] for c in os_], 'aO': [conds[c]['acc_free'] for c in os_],
                'recallE': E.get('recall_vs_oracle'),
            }
            for x in spec['extra']:
                if x in conds and conds[x].get('logp_correct') is not None:
                    rec['s_' + x] = conds[x]['logp_correct']
                    rec['a_' + x] = conds[x]['acc_free']
            recs.append(rec)
        out[method] = recs
    return out


def tau_from(recs):
    d = []
    for r in recs:
        s = np.asarray(r['sR'])
        for i in range(len(s)):
            d.append(s[i] - np.delete(s, i).mean())
    return float(np.percentile(np.abs(d), 95)) if d else float('nan')


def summarize(recs, tau, rng):
    n = len(recs)
    sE = np.array([r['sE'] for r in recs])
    s0 = np.array([r['s0'] for r in recs])
    sR = np.array([np.mean(r['sR']) for r in recs])
    dn, du, h = sE - s0, sE - sR, sR - s0
    res = {'n': n, 'tau': tau}
    res['acc'] = {
        'E': wilson(int(sum(r['aE'] for r in recs)), n),
        '∅': wilson(int(sum(r['a0'] for r in recs)), n),
        ER_KEY: (float(np.mean([np.mean(r['aR']) for r in recs])),),
    }
    withO = [r for r in recs if r['sO']]
    if withO:
        res['acc']['oracle(种子均值)'] = (float(np.mean([np.mean(r['aO']) for r in withO])),)
    for x in ('uniform_blocks', 'oracle_only', 'othervid'):
        xs = [r for r in recs if 'a_' + x in r]
        if xs:
            res['acc'][x] = wilson(int(sum(r['a_' + x] for r in xs)), len(xs))
    res['delta'] = {}
    for name, x in (('需要 Δn', dn), ('用上 Δu', du), ('无害 h', h)):
        m, lo, hi = boot_ci(x, rng)
        res['delta'][name] = (m, lo, hi, signflip_p(x, rng))
    if withO:
        g = np.array([np.mean(r['sO']) - r['sE'] for r in withO])
        m, lo, hi = boot_ci(g, rng)
        res['delta']['oracle 差距 g'] = (m, lo, hi, signflip_p(g, rng), len(withO))
    aE = [r['aE'] for r in recs]
    res['mcnemar'] = {
        'E vs ∅': mcnemar_exact(aE, [r['a0'] for r in recs]),
        "E vs E'(种子0)": mcnemar_exact(aE, [r['aR'][0] for r in recs]),
    }
    if withO:
        res['mcnemar']['oracle(种子0) vs E'] = mcnemar_exact([r['aO'][0] for r in withO], [r['aE'] for r in withO])
    need, use = dn > tau, du > tau
    cells = {'真依赖': need & use, '看什么都行': need & ~use, '有用但多余': ~need & use, '摆设': ~need & ~use}
    res['cells'] = {k: wilson(int(v.sum()), n) + (int(v.sum()),) for k, v in cells.items()}
    # 镜像对照：Δu>τ 与 Δu<−τ 的比例差 = 超出噪声的「用上」比例（零假设下两侧对称）
    res['use_mirror'] = (float((du > tau).mean()), float((du < -tau).mean()))
    rec = [r['recallE'] for r in recs if r.get('recallE') is not None]
    if rec:
        res['recallE_mean'] = float(np.mean(rec))
    return res


def fmt_ci(t, pct=True):
    if t is None or (isinstance(t, float) and math.isnan(t)):
        return '—'
    if len(t) == 1:
        return f'{t[0]*100:.1f}' if pct else f'{t[0]:.3f}'
    m, lo, hi = t[:3]
    return f'{m*100:.1f} [{lo*100:.1f}, {hi*100:.1f}]' if pct else f'{m:+.3f} [{lo:+.3f}, {hi:+.3f}]'


def report(all_res, dataset):
    lines = []
    for method, groups in all_res.items():
        tau = groups['全部']['tau']
        lines.append(f'\n### {dataset} · {method}（死区 τ = {tau:.3f} nats）\n')
        lines.append('| 题类 | n | E 准确率 | ∅ | E′ | oracle | 需要 Δn | 用上 Δu | 无害 h | oracle 差距 g |')
        lines.append('|---|---|---|---|---|---|---|---|---|---|')
        for gname, r in groups.items():
            flag = '' if r['n'] >= MIN_N else ' ⚠️<100'
            d = r['delta']
            def dd(k):
                if k not in d:
                    return '—'
                v = d[k]
                return f"{v[0]:+.2f} [{v[1]:+.2f},{v[2]:+.2f}] p={v[3]:.3g}"
            lines.append(f"| {gname}{flag} | {r['n']} | {fmt_ci(r['acc']['E'])} | {fmt_ci(r['acc']['∅'])} | "
                         f"{fmt_ci(r['acc'][ER_KEY])} | "
                         f"{fmt_ci(r['acc'].get('oracle(种子均值)'))} | {dd('需要 Δn')} | {dd('用上 Δu')} | {dd('无害 h')} | {dd('oracle 差距 g')} |")
        lines.append('\n四格（比例 [Wilson 95% CI]，n<100 的组不下结论）：\n')
        lines.append('| 题类 | n | 真依赖 | 看什么都行 | 有用但多余 | 摆设 |')
        lines.append('|---|---|---|---|---|---|')
        for gname, r in groups.items():
            flag = '' if r['n'] >= MIN_N else ' ⚠️<100'
            c = r['cells']
            lines.append(f"| {gname}{flag} | {r['n']} | " + ' | '.join(fmt_ci(c[k][:3]) for k in ('真依赖', '看什么都行', '有用但多余', '摆设')) + ' |')
        lines.append('\n「用上」镜像对照（Δu>τ / Δu<−τ / 差 = 超出噪声的部分）：' + '；'.join(
            f"{gn} {100*r['use_mirror'][0]:.1f}/{100*r['use_mirror'][1]:.1f}/{100*(r['use_mirror'][0]-r['use_mirror'][1]):+.1f}" for gn, r in groups.items()))
        g = groups['全部']
        lines.append('\n全部题 McNemar（只A对 / 只B对 / 精确 p）：' + '；'.join(f"{k}: {v[0]}/{v[1]} p={v[2]:.3g}" for k, v in g['mcnemar'].items()))
        extra = {k: v for k, v in g['acc'].items() if k in ('uniform_blocks', 'oracle_only', 'othervid')}
        if extra:
            lines.append('其他条件准确率：' + '；'.join(f'{k} {fmt_ci(v)}' for k, v in extra.items()))
        if 'recallE_mean' in g:
            lines.append(f"内部检索（中间层）块召回 vs 标注窗口：{g['recallE_mean']*100:.1f}%")
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root')
    ap.add_argument('--dataset', default='qaego4d', choices=['qaego4d', 'cgbench', 'mlvu'])
    ap.add_argument('--out', default=None)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    data = build(a.root, a.dataset)
    all_res = {}
    for method, recs in data.items():
        if not recs:
            continue
        tau = tau_from(recs)
        groups = {'全部': summarize(recs, tau, rng)}
        types = defaultdict(list)
        for r in recs:
            types[r['type']].append(r)
        for t in sorted(types, key=lambda t: -len(types[t])):
            groups[t] = summarize(types[t], tau, rng)
        all_res[method] = groups
    print(report(all_res, a.dataset))
    if a.out:
        with open(a.out, 'w') as f:
            json.dump(all_res, f, ensure_ascii=False, indent=1, default=float)


if __name__ == '__main__':
    main()
