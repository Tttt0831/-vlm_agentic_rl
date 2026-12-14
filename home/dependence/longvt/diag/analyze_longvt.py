"""
LongVT 依赖诊断分析（QAEgo4D）。只依赖 numpy；复用 dependence/analyze.py 的统计函数。
用法：python3 analyze_longvt.py <tag> [<tag2> ...]   （结果在 results/longvt_qaego4d/<tag>/*.jsonl）

指标（同一模型内部、同一批题配对）：
  回看行为：调用率、回看成功率、首次窗口长度、窗口从 0 秒起的比例、与标注窗口 IoU、是否覆盖标注窗口
  需要（回看画面）  real − empty          调用了但不返回画面 vs 返回真实画面
  用上            real − mean(rand)     模型选的窗口 vs 同视频同长度随机窗口
  无害            mean(rand) − empty
  oracle 差距      oracle_len − real / oracle_tight − real
  回看总效果       real − pre_tool       （pre_tool = 调用工具前就强制作答，只看 64 帧全局视图）
  全局视图需要     pre_tool − novideo
分数 s = 正确字母在 '<answer' 处的 log 概率（强制作答）；另报强制 argmax 准确率和自然续写准确率。
"""
import os
import sys
import glob
import json
from collections import defaultdict

import numpy as np

sys.path.insert(0, '/home/haiqian001/vlm_agentic_rl/dependence')
from analyze import mcnemar_exact, boot_ci, signflip_p, wilson, qtype_qaego4d  # noqa: E402

ROOT = '/projects/haiqian001/vlm_agentic_rl/dependence/results/longvt_qaego4d'
CONDS = ['real', 'empty', 'rand_s0', 'rand_s1', 'rand_s2', 'oracle_len', 'oracle_tight']


def load(tag):
    rows = {}
    for f in sorted(glob.glob(os.path.join(ROOT, tag, '*.jsonl'))):
        for l in open(f):
            r = json.loads(l)
            rows[r['qid']] = r
    return rows


def argmax_acc(c, correct):
    lp = c['letter_logp']
    return float(max(lp, key=lp.get) == correct)


def fmt(m, lo, hi, p=None):
    return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]" + (f" p={p:.3g}" if p is not None else '')


def report(tag, rows, rng):
    R = list(rows.values())
    n = len(R)
    print(f'\n## {tag}（{n} 题）\n')
    called = [r for r in R if r['calls']]
    ok = [r for r in called if not r['calls'][0]['error'] and r['calls'][0]['n_frames'] > 0]
    w = [(float(r['calls'][0].get('start_real', r['calls'][0]['start'])), float(r['calls'][0].get('end_real', r['calls'][0]['end']))) for r in ok]  # tmap 版用实际截取窗口
    ious = [r['iou_first'] for r in ok if r['iou_first'] is not None]
    cover = [float(r['gt_window'] and s <= r['gt_window'][0] and e >= r['gt_window'][1]) for r, (s, e) in zip(ok, w)]
    print(f"- 自由运行准确率 {100*np.mean([r['acc_free'] for r in R]):.1f}%（{sum(r['acc_free'] for r in R):.0f}/{n}）；截断 {sum(bool(r.get('truncated')) for r in R)} 题")
    print(f"- 调用回看 {100*len(called)/n:.1f}%；首次回看成功 {100*len(ok)/n:.1f}%；调用 ≥2 次 {100*sum(len(r['calls'])>=2 for r in R)/n:.1f}%")
    if w:
        L = [e - s for s, e in w]
        print(f"- 首次窗口：长度中位 {np.median(L):.0f}s（视频中位 {np.median([r['dur'] for r in ok]):.0f}s，窗口/视频 中位 {100*np.median([l/r['dur'] for l, r in zip(L, ok)]):.0f}%）；从 0 秒起 {100*np.mean([s == 0 for s, _ in w]):.0f}%")
        print(f"- 定位：与标注窗口 IoU 中位 {np.median(ious):.3f}，IoU>0 {100*np.mean([i > 0 for i in ious]):.0f}%，完整覆盖标注窗口 {100*np.mean(cover):.0f}%")
    print(f"- 全局视图（调用工具前强制作答）argmax 准确率 {100*np.mean([argmax_acc(r['pre_tool'], r['correct']) for r in R]):.1f}%；不给视频 {100*np.mean([argmax_acc(r['novideo'], r['correct']) for r in R]):.1f}%")

    S = [r for r in ok if all(c in r['conds'] for c in ['real', 'empty', 'rand_s0', 'rand_s1', 'rand_s2'])]
    print(f"\n替换回看返回（首次回看成功、条件齐全的 {len(S)} 题）：\n")
    print('| 条件 | n | 强制作答 argmax 准确率 | 自然续写准确率 | 续写里又要调用工具 | 平均 log p(正确) |')
    print('|---|---|---|---|---|---|')
    for c in ['pre_tool'] + CONDS:
        xs = [r for r in S if (c == 'pre_tool' or c in r['conds'])]
        if not xs:
            continue
        g = (lambda r: r['pre_tool']) if c == 'pre_tool' else (lambda r: r['conds'][c])
        a1 = np.mean([argmax_acc(g(r), r['correct']) for r in xs])
        a2 = '—' if c == 'pre_tool' else f"{100*np.mean([g(r)['acc'] for r in xs]):.1f}"
        mt = '—' if c == 'pre_tool' else f"{100*np.mean([g(r)['wants_more_tool'] for r in xs]):.0f}%"
        print(f"| {c} | {len(xs)} | {100*a1:.1f} | {a2} | {mt} | {np.mean([g(r)['logp_correct'] for r in xs]):+.3f} |")

    def s_(r, c):
        return r['pre_tool']['logp_correct'] if c == 'pre_tool' else r['conds'][c]['logp_correct']

    def rand_mean(r):
        return np.mean([s_(r, f'rand_s{k}') for k in range(3)])

    print('\n依赖四个量（nats，配对 bootstrap 95% CI，符号翻转 p）：\n')
    defs = [('需要（回看画面）real−empty', lambda r: s_(r, 'real') - s_(r, 'empty'), S),
            ('用上 real−mean(rand)', lambda r: s_(r, 'real') - rand_mean(r), S),
            ('无害 mean(rand)−empty', lambda r: rand_mean(r) - s_(r, 'empty'), S),
            ('oracle 差距（等长）', lambda r: s_(r, 'oracle_len') - s_(r, 'real'), [r for r in S if 'oracle_len' in r['conds']]),
            ('oracle 差距（紧）', lambda r: s_(r, 'oracle_tight') - s_(r, 'real'), [r for r in S if 'oracle_tight' in r['conds']]),
            ('回看总效果 real−pre_tool', lambda r: s_(r, 'real') - s_(r, 'pre_tool'), S),
            ('全局视图需要 pre_tool−novideo', lambda r: r['pre_tool']['logp_correct'] - r['novideo']['logp_correct'], R)]
    out = {}
    for name, f, xs in defs:
        d = np.array([f(r) for r in xs])
        m, lo, hi = boot_ci(d, rng)
        out[name] = (m, lo, hi, len(d))
        print(f'- {name}：{fmt(m, lo, hi, signflip_p(d, rng))}（n={len(d)}）')
    print('\nMcNemar（强制作答 argmax，只 A 对 / 只 B 对 / p）：')
    for a_, b_ in [('real', 'empty'), ('real', 'rand_s0'), ('oracle_len', 'real'), ('oracle_tight', 'real'), ('real', 'pre_tool')]:
        xs = [r for r in S if a_ in r['conds'] or a_ == 'pre_tool']
        xs = [r for r in xs if b_ == 'pre_tool' or b_ in r['conds']]
        A = [argmax_acc(r['pre_tool'] if a_ == 'pre_tool' else r['conds'][a_], r['correct']) for r in xs]
        Bv = [argmax_acc(r['pre_tool'] if b_ == 'pre_tool' else r['conds'][b_], r['correct']) for r in xs]
        n10, n01, p = mcnemar_exact(A, Bv)
        print(f'  {a_} vs {b_}: {n10}/{n01} p={p:.3g}')
    print('\n按题类（「用上」与 oracle 差距（等长））：')
    T = defaultdict(list)
    for r in S:
        T[qtype_qaego4d(r['question'])].append(r)
    for t, xs in sorted(T.items(), key=lambda x: -len(x[1])):
        d = np.array([s_(r, 'real') - rand_mean(r) for r in xs])
        o = np.array([s_(r, 'oracle_len') - s_(r, 'real') for r in xs if 'oracle_len' in r['conds']])
        print(f"  {t}{'' if len(xs) >= 100 else ' ⚠️<100'} n={len(xs)}：用上 {d.mean():+.3f}；oracle 差距 {o.mean() if len(o) else float('nan'):+.3f}")
    return out


def main():
    rng = np.random.default_rng(0)
    tags = sys.argv[1:]
    allrows = {t: load(t) for t in tags}
    for t in tags:
        report(t, allrows[t], rng)
    if len(tags) >= 2:
        a, b = tags[0], tags[1]
        common = [q for q in allrows[a] if q in allrows[b]]
        print(f'\n## {a} vs {b}（共同题 {len(common)}）')
        A = [allrows[a][q]['acc_free'] for q in common]
        B = [allrows[b][q]['acc_free'] for q in common]
        n10, n01, p = mcnemar_exact(A, B)
        print(f'- 自由运行准确率：{100*np.mean(A):.1f} vs {100*np.mean(B):.1f}（只 {a} 对 {n10} / 只 {b} 对 {n01}，p={p:.3g}）')


if __name__ == '__main__':
    main()
