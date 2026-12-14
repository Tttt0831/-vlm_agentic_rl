"""
线A 补充对照分析（模式 rekv_ctrl，QAEgo4D）。只依赖 numpy。
用法：python3 analyze_ctrl.py <results_root>   （root 下有 rekv_ctrl/、novideo/、rekv/）

1. 逐题置换检验 + Storey：每题 E 的分数在 K=20 组同视频随机块里的排名 → p=(1+#{s_R>=s_E})/(K+1)；
   用 Storey (λ=0.5) 估计非零比例 π1 = 1 − π0，按题 bootstrap 95% CI。分数两种：
   logp（正确字母 log 概率）、margin（正确字母 − 最强干扰字母的 log 概率）。
   阴性对照：把 random_s0 当 E，与其余 19 组比，π1 应 ≈ 0。
2. 对照条件准确率 + 精确 McNemar。
3. 复现核对：与 rekv 模式同名条件逐题比较 log 概率。
"""
import os
import sys
import glob
import json
import math
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import load_mode, keyed, mcnemar_exact, wilson, qtype_qaego4d, MIN_N  # noqa: E402

K = 20


def score(row, kind):
    if kind == 'logp':
        return row['logp_correct']
    ll = row['letter_logp']
    c = row['correct_choice']
    return ll[c] - max(v for L, v in ll.items() if L != c)


def storey_pi1(p, lam=0.5):
    p = np.asarray(p)
    pi0 = min(1.0, (p > lam).mean() / (1 - lam))
    return 1 - pi0


def boot(fn, items, rng, B=2000):
    items = list(items)
    n = len(items)
    vals = [fn([items[i] for i in rng.integers(0, n, n)]) for _ in range(B)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def perm_p(sE, sR):
    sR = np.asarray(sR)
    return (1 + (sR >= sE - 1e-9).sum()) / (len(sR) + 1)


def main():
    root = sys.argv[1]
    rng = np.random.default_rng(0)
    C = defaultdict(dict)
    for k, r in keyed(load_mode(root, 'rekv_ctrl')):
        C[k][r['condition']] = r
    N = {k: r for k, r in keyed(load_mode(root, 'novideo'))}
    OLD = defaultdict(dict)
    for k, r in keyed(load_mode(root, 'rekv')):
        OLD[k][r['condition']] = r
    keys = [k for k in C if k in N and 'internal' in C[k]]
    print(f'题数 {len(keys)}')
    types = defaultdict(list)
    for k in keys:
        types['全部'].append(k)
        types[qtype_qaego4d(C[k]['internal']['question'])].append(k)

    # ---------- 1. 逐题置换检验 + Storey ----------
    print('\n## 1. 逐题置换检验 + Storey（π1 = 真正依赖「这几块」具体内容的题占比，95% bootstrap CI）\n')
    print('| 题类 | n | E | 分数 | π1 | 95% CI | p≤0.05 的题占比 |')
    print('|---|---|---|---|---|---|---|')
    for g in ['全部'] + [t for t in sorted(types, key=lambda t: -len(types[t])) if t != '全部']:
        ks = types[g]
        flag = '' if len(ks) >= MIN_N else ' ⚠️'
        for E in ('internal', 'internal_shared_mid', 'internal_shared_vote', 'random_s0(阴性对照)'):
            if g != '全部' and E != 'internal':
                continue
            for kind in ('logp', 'margin'):
                ps = []
                for k in ks:
                    if E.startswith('random_s0'):
                        sE = score(C[k]['random_s0'], kind)
                        sR = [score(C[k][f'random_s{s}'], kind) for s in range(1, K)]
                    else:
                        sE = score(C[k][E], kind)
                        sR = [score(C[k][f'random_s{s}'], kind) for s in range(K)]
                    ps.append(perm_p(sE, sR))
                pi1 = storey_pi1(ps)
                lo, hi = boot(storey_pi1, ps, rng)
                print(f'| {g}{flag} | {len(ks)} | {E} | {kind} | {100*pi1:.1f}% | [{100*lo:.1f}, {100*hi:.1f}] | {100*np.mean(np.asarray(ps) <= 0.05):.1f}% |')

    # ---------- 2. 对照条件 ----------
    def acc(ks, c):
        xs = [C[k][c]['acc_free'] for k in ks if C[k].get(c, {}).get('logp_correct') is not None]
        return 100 * np.mean(xs) if xs else float('nan')

    def acc3(ks, p):
        return 100 * np.mean([np.mean([C[k][f'{p}_s{s}']['acc_free'] for s in range(3)]) for k in ks
                              if all(C[k].get(f'{p}_s{s}', {}).get('logp_correct') is not None for s in range(3))])

    def lp3(ks, p):
        return np.array([np.mean([C[k][f'{p}_s{s}']['logp_correct'] for s in range(3)]) for k in ks])

    print('\n## 2. 对照条件准确率（%，3 种子条件取平均；随机块取 20 种子平均）\n')
    print('| 题类 | n | 不给视频 | 只给黑帧块 | 只给其他视频块 | 随机块(20) | ReKV 检索 | 共用中间层 | 共用投票 | 证据+随机块 | 证据+黑帧块 | 证据+其他视频块 | 只给证据块 |')
    print('|' + '---|' * 13)
    for g in ['全部'] + [t for t in sorted(types, key=lambda t: -len(types[t])) if t != '全部']:
        ks = [k for k in types[g] if C[k].get('oracle_pad_s0', {}).get('logp_correct') is not None]
        r20 = 100 * np.mean([np.mean([C[k][f'random_s{s}']['acc_free'] for s in range(K)]) for k in ks])
        nv = 100 * np.mean([N[k]['acc_free'] for k in ks])
        print(f"| {g}{'' if len(ks) >= MIN_N else ' ⚠️'} | {len(ks)} | {nv:.1f} | {acc(ks,'black_only'):.1f} | {acc(ks,'other_only'):.1f} | {r20:.1f} | "
              f"{acc(ks,'internal'):.1f} | {acc(ks,'internal_shared_mid'):.1f} | {acc(ks,'internal_shared_vote'):.1f} | "
              f"{acc3(ks,'oracle_pad'):.1f} | {acc3(ks,'ev_black'):.1f} | {acc3(ks,'ev_other'):.1f} | {acc(ks,'oracle_only'):.1f} |")

    print('\n配对比较（精确 McNemar 用种子 0：只 A 对 / 只 B 对 / p；log 概率差为 3 种子均值，bootstrap 95% CI）：')
    for g in ['全部', '位置', '物体/动作']:
        ks = [k for k in types[g] if C[k].get('oracle_pad_s0', {}).get('logp_correct') is not None]
        print(f'\n[{g} n={len(ks)}]')
        pairs = [('ev_black_s0', 'oracle_pad_s0', 'ev_black', 'oracle_pad'),
                 ('ev_other_s0', 'oracle_pad_s0', 'ev_other', 'oracle_pad'),
                 ('oracle_only', 'ev_black_s0', None, 'ev_black'),
                 ('ev_other_s0', 'ev_black_s0', 'ev_other', 'ev_black'),
                 ('internal_shared_mid', 'internal', None, None),
                 ('internal_shared_vote', 'internal', None, None),
                 ('black_only', None, None, None),
                 ('other_only', None, None, None)]
        for a, b, la, lb in pairs:
            if b is None:  # vs 不给视频
                n10, n01, p = mcnemar_exact([C[k][a]['acc_free'] for k in ks], [N[k]['acc_free'] for k in ks])
                d = np.array([C[k][a]['logp_correct'] - N[k]['logp_correct'] for k in ks])
                bname = 'novideo'
            else:
                n10, n01, p = mcnemar_exact([C[k][a]['acc_free'] for k in ks], [C[k][b]['acc_free'] for k in ks])
                xa = lp3(ks, la) if la else np.array([C[k][a]['logp_correct'] for k in ks])
                xb = lp3(ks, lb) if lb else np.array([C[k][b]['logp_correct'] for k in ks])
                d = xa - xb
                bname = b
            idx = rng.integers(0, len(d), (5000, len(d)))
            m = d[idx].mean(1)
            print(f'  {a} vs {bname}: {n10}/{n01} p={p:.2g}；Δlogp {d.mean():+.3f} [{np.percentile(m,2.5):+.3f}, {np.percentile(m,97.5):+.3f}]')

    ov = [C[k]['internal'].get('layer_overlap_mid') for k in keys if C[k]['internal'].get('layer_overlap_mid') is not None]
    if ov:
        print(f'\n各层与中间层所选块的平均重合率：{100*np.mean(ov):.1f}%（中位 {100*np.median(ov):.1f}%）')

    # ---------- 3. 复现核对 ----------
    print('\n## 3. 与 rekv 模式逐题复现核对（log 概率）')
    for c in ['internal', 'random_s0', 'random_s1', 'random_s2', 'oracle_pad_s0', 'oracle_only']:
        d = [abs(C[k][c]['logp_correct'] - OLD[k][c]['logp_correct']) for k in keys
             if c in OLD.get(k, {}) and C[k].get(c, {}).get('logp_correct') is not None and OLD[k][c].get('logp_correct') is not None]
        a = [C[k][c]['acc_free'] == OLD[k][c]['acc_free'] for k in keys
             if c in OLD.get(k, {}) and C[k].get(c, {}).get('logp_correct') is not None and OLD[k][c].get('logp_correct') is not None]
        if d:
            print(f'  {c}: n={len(d)} 最大|Δ|={max(d):.2e} 平均|Δ|={np.mean(d):.2e} 对错一致 {100*np.mean(a):.1f}%')


if __name__ == '__main__':
    main()
