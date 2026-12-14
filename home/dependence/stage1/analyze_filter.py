"""筛选结果分析：按 AUDIT_hardneg_2026-12-01.md 登记的口径统计（主集合与宽松变体），并用人工标注的 24 题校验方向。"""
import json, glob, sys, collections
R = '/projects/haiqian001/vlm_agentic_rl/dependence/results/stage1_filter'
rows = [json.loads(l) for f in sorted(glob.glob(f'{R}/train_2_*.jsonl')) for l in open(f)]
L = 'ABCDEFGH'
def ok(r, c): return c in r and max(range(len(r[c])), key=lambda i: r[c][i]) == L.index(r['correct'])
def s(r, c): return r[c][L.index(r['correct'])] if c in r else None
n = len(rows); print(f'已打分 {n} 题')
for c in ('null', 'only', 'pos', 'same', 'hard', 'hard8'):
    v = [ok(r, c) for r in rows if c in r]; print(f'  B0 准确率 {c:6s} {100*sum(v)/len(v):5.1f}  (n={len(v)})')
has = [r for r in rows if 'hard8' in r and 'same' in r]
f0 = [r for r in has if not ok(r, 'null')]
f1 = [r for r in has if not ok(r, 'hard8') and not ok(r, 'same')]
f2 = [r for r in has if ok(r, 'only') and s(r, 'only') > s(r, 'null')]
main = [r for r in f0 if r in f1 and r in f2]
loose = [r for r in f0 if s(r, 'only') - max(s(r, 'hard8'), s(r, 'same')) > 0.5 and s(r, 'only') > s(r, 'null')]
pct = lambda a: f'{len(a)} ({100*len(a)/len(has):.1f}%)'
print(f'有 hard8 与 same 的题 {len(has)}')
print(f'  不给视频答错（现 w=1）     {pct(f0)}')
print(f'  筛1 负例都答错            {pct(f1)}')
print(f'  筛2 证据有用              {pct(f2)}')
print(f'  主集合 w∧筛1∧筛2          {pct(main)}')
print(f'  宽松变体                  {pct(loose)}')
# w=1 题里被剔除的原因
print('w=1 题中：hard8 答对 {:.1f}%，same 答对 {:.1f}%，only 答错 {:.1f}%'.format(
    100*sum(ok(r,'hard8') for r in f0)/len(f0), 100*sum(ok(r,'same') for r in f0)/len(f0), 100*sum(not ok(r,'only') for r in f0)/len(f0)))
# 按题型
print('按题型：n / w=1 / 主集合')
cnt = collections.defaultdict(lambda: [0, 0, 0])
for r in has:
    c = cnt[r['sub_category']]; c[0] += 1; c[1] += r in f0; c[2] += r in main
for k, (a, b, m) in sorted(cnt.items(), key=lambda x: -x[1][0]): print(f'  {k:24s} {a:4d} {b:4d} {m:4d} ({100*m/a:.0f}%)')
# 人工 24 题校验
meta = json.load(open('/projects/haiqian001/vlm_agentic_rl/dependence/audit_hardneg_1201/meta.json'))
lab = {**{q: 'A' for q in [5,6,7,8,9,11,15,17,18,20,22,23]}, **{q: 'B' for q in [1,12,13,14,19]}, **{q: 'C' for q in [0,4,10,16,21]}, 2: 'D', 3: 'D'}
by = {(r['video_id'], r['question']): r for r in rows}
print('人工 24 题校验（已打分的）：题号 类别 | 筛1 通过 | 筛2 通过 | w=1')
for m in meta:
    r = by.get((m['video_id'], m['question']))
    if r and 'hard8' in r:
        print(f"  Q{m['q']:02d} {lab[m['q']]} | {int(not ok(r,'hard8') and not ok(r,'same'))} | {int(ok(r,'only') and s(r,'only')>s(r,'null'))} | {int(not ok(r,'null'))}")
