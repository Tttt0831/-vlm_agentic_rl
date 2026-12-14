"""CG-Bench：按「三类感知（Entity/Text/Event Perception）」与「其余」分组重算第 0 阶段依赖指标。
复用 analyze.py（τ 用全体题，口径不变）；额外报「证据价值」= s(oracle, 证据+随机补齐) − s(随机), 两者块/帧数相同。"""
import sys, numpy as np
sys.path.insert(0, '/home/haiqian001/vlm_agentic_rl/dependence')
import analyze as A
P3 = {'Entity Perception', 'Text Perception', 'Event Perception'}
root = '/projects/haiqian001/vlm_agentic_rl/dependence/results/cgbench'
data = A.build(root, 'cgbench')
rng = np.random.default_rng(0)
all_res = {}
for method, recs in data.items():
    tau = A.tau_from(recs)
    groups = {'全部': recs, '三类感知': [r for r in recs if r['type'] in P3], '其余': [r for r in recs if r['type'] not in P3]}
    for t in sorted(P3): groups[t] = [r for r in recs if r['type'] == t]
    all_res[method] = {g: A.summarize(rs, tau, rng) for g, rs in groups.items()}
    print(f'\n[{method}] 证据价值 s(O)−s(R)（配对 bootstrap 95% CI）与准确率 O / R：')
    for g, rs in groups.items():
        w = [r for r in rs if r['sO']]
        d = np.array([np.mean(r['sO']) - np.mean(r['sR']) for r in w])
        m, lo, hi = A.boot_ci(d, rng)
        aO = 100 * np.mean([np.mean(r['aO']) for r in w]); aR = 100 * np.mean([np.mean(r['aR']) for r in w])
        print(f'  {g:18s} n={len(w):4d}  {m:+.3f} [{lo:+.3f},{hi:+.3f}]   O {aO:.1f} / R {aR:.1f}  (差 {aO-aR:+.1f})')
print(A.report(all_res, 'cgbench'))
