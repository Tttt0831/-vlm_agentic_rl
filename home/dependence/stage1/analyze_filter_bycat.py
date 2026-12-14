"""按题型统计 B0 在难负例下的掉分：准确率 only→hard8 / pos→hard，log p 差值，及负例收回的提升比例。配对自助法 95% CI。"""
import json, glob, random, collections
R = '/projects/haiqian001/vlm_agentic_rl/dependence/results/stage1_filter'
rows = [json.loads(l) for f in sorted(glob.glob(f'{R}/train_2_*.jsonl')) for l in open(f)]
rows = [r for r in rows if 'hard8' in r and 'same' in r and 'hard' in r]
L = 'ABCDEFGH'
ok = lambda r, c: float(max(range(len(r[c])), key=lambda i: r[c][i]) == L.index(r['correct']))
s = lambda r, c: r[c][L.index(r['correct'])]
def ci(d, B=2000):
    rng = random.Random(0); n = len(d); m = []
    for _ in range(B):
        m.append(sum(d[rng.randrange(n)] for _ in range(n)) / n)
    m.sort(); return sum(d) / n, m[int(.025 * B)], m[int(.975 * B)]
by = collections.defaultdict(list)
for r in rows: by[r['sub_category']].append(r)
by['== 全部'] = rows
print(f'n={len(rows)}（有 hard8/same/hard 的题）')
print(f"{'题型':24s} {'n':>4s} | {'null':>5s} {'only':>5s} {'hard8':>5s} {'same':>5s} | {'only−hard8 准确率 [CI]':>24s} | {'pos−hard':>8s} | {'Δlogp only−hard8 [CI]':>24s} | 收回比例")
out = []
for k, rs in by.items():
    a = {c: 100 * sum(ok(r, c) for r in rs) / len(rs) for c in ('null', 'only', 'hard8', 'same', 'pos', 'hard')}
    da = ci([100 * (ok(r, 'only') - ok(r, 'hard8')) for r in rs])
    dl = ci([s(r, 'only') - s(r, 'hard8') for r in rs])
    rec = (a['hard8'] - a['null']) / (a['only'] - a['null']) if a['only'] - a['null'] > 3 else float('nan')
    out.append((k, len(rs), a, da, dl, rec))
for k, n, a, da, dl, rec in sorted(out, key=lambda x: (x[0] != '== 全部', -x[4][0])):
    flag = '' if n >= 100 else ' *'
    print(f"{k:24s} {n:4d} | {a['null']:5.1f} {a['only']:5.1f} {a['hard8']:5.1f} {a['same']:5.1f} | {da[0]:+6.1f} [{da[1]:+5.1f},{da[2]:+5.1f}] | {a['pos']-a['hard']:+8.1f} | {dl[0]:+6.2f} [{dl[1]:+5.2f},{dl[2]:+5.2f}] | {rec:5.0%}{flag}")
print('* n<100，不下结论')
