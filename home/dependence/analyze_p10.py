"""
第 1 阶段闸门 P1.0 分析：LLaVA-OV-7B 帧级「证据混在干扰里」对照。只依赖 numpy。
用法：python3 analyze_p10.py   （读 results/{qaego4d,cgbench}/{frame_ctrl,uniform,novideo}）
通过标准（PLAN_stage1.md §2）：fev_only 比 fpad（证据 + 同视频随机帧）高 ≥4 分，且精确 McNemar p<0.05（至少一个数据集）。
"""
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import load_mode, keyed, mcnemar_exact, boot_ci, qtype_qaego4d  # noqa: E402

R = '/projects/haiqian001/vlm_agentic_rl/dependence/results'


def run(ds):
    root = os.path.join(R, ds)
    D = defaultdict(dict)
    for m in ('frame_ctrl', 'uniform', 'novideo'):
        for k, r in keyed(load_mode(root, m)):
            D[k][(m, r['condition'])] = r
    ks = [k for k, v in D.items() if ('frame_ctrl', 'fpad_s0') in v and v[('frame_ctrl', 'fpad_s0')].get('logp_correct') is not None
          and all((('frame_ctrl', c) in v) for c in ['fpad_s1', 'fpad_s2', 'fev_only', 'fev_black_s0'])]
    if not ks:
        print(f'\n## {ds}: 还没有结果')
        return
    def g(k, c):
        return D[k][c] if isinstance(c, tuple) else D[k][('frame_ctrl', c)]
    acc = lambda c, kk: 100 * np.mean([g(k, c)['acc_free'] for k in kk])
    pad3 = lambda kk: 100 * np.mean([np.mean([g(k, f'fpad_s{s}')['acc_free'] for s in range(3)]) for k in kk])
    has_other = [k for k in ks if ('frame_ctrl', 'fev_other_s0') in D[k] and D[k][('frame_ctrl', 'fev_other_s0')].get('logp_correct') is not None]
    has_uni = [k for k in ks if ('uniform', 'uniform') in D[k] and ('novideo', 'novideo') in D[k]]
    print(f'\n## {ds}（{len(ks)} 题）\n')
    print('| 条件 | 准确率 % |')
    print('|---|---|')
    if has_uni:
        print(f"| 不给视频 | {acc(('novideo', 'novideo'), has_uni):.1f} |")
        print(f"| 均匀 64 帧 | {acc(('uniform', 'uniform'), has_uni):.1f} |")
        print(f"| 标注窗口内稠密 64 帧（uniform 模式 oracle_window） | {acc(('uniform', 'oracle_window'), [k for k in has_uni if ('uniform', 'oracle_window') in D[k] and D[k][('uniform', 'oracle_window')].get('logp_correct') is not None]):.1f} |")
    print(f"| 证据 + 同视频随机帧（3 种子均值） | {pad3(ks):.1f} |")
    print(f"| 证据 + 黑帧 | {acc('fev_black_s0', ks):.1f} |")
    if has_other:
        print(f"| 证据 + 其他视频帧 | {acc('fev_other_s0', has_other):.1f}（n={len(has_other)}） |")
    print(f"| 只给证据帧 | {acc('fev_only', ks):.1f} |")
    rng = np.random.default_rng(0)
    print('\n配对比较（精确 McNemar 用种子 0；log 概率差 = 3 种子均值时用 fpad 均值，bootstrap 95% CI）：')
    lpad = lambda k: np.mean([g(k, f'fpad_s{s}')['logp_correct'] for s in range(3)])
    rows = [('fev_only', 'fpad_s0', ks, lambda k: g(k, 'fev_only')['logp_correct'] - lpad(k)),
            ('fev_black_s0', 'fpad_s0', ks, lambda k: g(k, 'fev_black_s0')['logp_correct'] - lpad(k)),
            ('fev_only', 'fev_black_s0', ks, lambda k: g(k, 'fev_only')['logp_correct'] - g(k, 'fev_black_s0')['logp_correct'])]
    if has_other:
        rows.append(('fev_other_s0', 'fpad_s0', has_other, lambda k: g(k, 'fev_other_s0')['logp_correct'] - lpad(k)))
    verdict = None
    for a, b, kk, f in rows:
        n10, n01, p = mcnemar_exact([g(k, a)['acc_free'] for k in kk], [g(k, b)['acc_free'] for k in kk])
        d = np.array([f(k) for k in kk])
        m, lo, hi = boot_ci(d, rng)
        da = acc(a, kk) - (pad3(kk) if b == 'fpad_s0' else acc(b, kk))
        print(f'  {a} vs {b}: 准确率差 {da:+.1f} 分（相对 3 种子均值）；McNemar {n10}/{n01} p={p:.3g}；Δlogp {m:+.3f} [{lo:+.3f}, {hi:+.3f}]')
        if a == 'fev_only' and b == 'fpad_s0':
            verdict = (da >= 4 and p < 0.05, da, p)
    print('\n按题类（只给证据 − 证据+同视频随机，准确率差）：')
    T = defaultdict(list)
    for k in ks:
        r = g(k, 'fev_only')
        T[qtype_qaego4d(r['question']) if ds == 'qaego4d' else r.get('sub_category', '?')].append(k)
    for t, kk in sorted(T.items(), key=lambda x: -len(x[1])):
        print(f"  {t}{'' if len(kk) >= 100 else ' ⚠️<100'} n={len(kk)}：{acc('fev_only', kk) - pad3(kk):+.1f} 分；黑帧 − 随机 {acc('fev_black_s0', kk) - pad3(kk):+.1f} 分")
    print(f"\n**闸门判定（{ds}）**：只给证据 − 证据+干扰 = {verdict[1]:+.1f} 分，p={verdict[2]:.3g} → {'通过' if verdict[0] else '未通过'}")


if __name__ == '__main__':
    for ds in ('qaego4d', 'cgbench'):
        run(ds)
