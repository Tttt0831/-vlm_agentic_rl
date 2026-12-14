"""M0 分析：检索基线 vs 闸门的随机 64 / 证据+补齐 / 只给证据 / 不给视频（同帧同打分，按 (video_id, question, occ) 配对）。
报告：准确率（argmax）、对随机 64 帧的精确 McNemar、证据召回、平均帧数、「缺口收回比例」=(acc−随机64)/(证据+补齐−随机64)；
证据门：候选 16 段覆盖证据的比例、每题证据门耗时。用法：python3 analyze_m0.py [qaego4d|cgbench_lr ...]"""
import sys, json, glob, collections, statistics as st
sys.path.insert(0, '/home/haiqian001/vlm_agentic_rl/dependence')
import analyze as A
R = '/projects/haiqian001/vlm_agentic_rl/dependence/results'
ORDER = ['novideo', 'random_s0', 'uniform64', 'sigq_k8', 'sigq_k16', 'sigq_k32', 'sigq_k64', 'sigqo_k16', 'segsig4', 'gate4', 'gatepos',
         'fpad_s0', 'fev_only']
NAME = {'novideo': '不给视频', 'random_s0': '随机 64 帧', 'uniform64': '均匀 64 帧', 'sigq_k8': 'SigLIP 问题 top-8', 'sigq_k16': 'SigLIP 问题 top-16',
        'sigq_k32': 'SigLIP 问题 top-32', 'sigq_k64': 'SigLIP 问题 top-64', 'sigqo_k16': 'SigLIP 问题+选项 top-16', 'segsig4': '8 秒段 top-4',
        'gate4': '证据门取 4 段', 'gatepos': '证据门判是的段', 'fpad_s0': '证据+随机补齐（天花板）', 'fev_only': '只给证据'}


def load(ds):
    d = collections.defaultdict(dict)
    for pat in (f'{R}/m0/{ds}_2_*.jsonl', f'{R}/qwen8b_gate/{ds}_2_*.jsonl'):
        for f in glob.glob(pat):
            for l in open(f):
                r = json.loads(l)
                d[(r['video_id'], r['question'], r['occ'])][r['condition']] = r
    return {k: v for k, v in d.items() if 'uniform64' in v}   # 只保留 M0 已完成的题


def report(ds):
    d = load(ds)
    if not d:
        print(f'{ds}: 暂无 M0 结果'); return
    ks = list(d)
    acc = lambda c: [d[k][c]['acc_argmax'] for k in ks if c in d[k]]
    base = sum(acc('random_s0')) / len(acc('random_s0')); ceil = sum(acc('fpad_s0')) / max(1, len(acc('fpad_s0')))
    print(f'\n===== {ds}：M0 已完成 {len(ks)} 题 =====')
    print(f"{'条件':24s} {'n':>4s} {'准确率':>6s} {'vs随机64 只此对/只随机对 p':>26s} {'证据召回':>7s} {'帧数':>5s} {'缺口收回':>7s}")
    for c in ORDER:
        kk = [k for k in ks if c in d[k] and 'random_s0' in d[k]]
        if not kk:
            continue
        a = [d[k][c]['acc_argmax'] for k in kk]; b = [d[k]['random_s0']['acc_argmax'] for k in kk]
        m = A.mcnemar_exact(a, b) if c != 'random_s0' else ('', '', float('nan'))
        rec = [d[k][c]['recall'] for k in kk if d[k][c].get('recall') is not None]
        nf = [d[k][c].get('n_frames', 0) for k in kk]
        p = 100 * sum(a) / len(a)
        close = (p / 100 - base) / (ceil - base) if ceil > base else float('nan')
        print(f"{NAME[c]:22s} {len(kk):4d} {p:6.1f}   {str(m[0]):>5s}/{str(m[1]):<5s} p={m[2]:<8.3g} "
              f"{(100*st.mean(rec)) if rec else float('nan'):6.1f}% {st.mean(nf):5.1f} {100*close:6.0f}%")
    g = [d[k]['gate4'] for k in ks if 'gate4' in d[k]]
    cr = [x['cand_recall'] for x in g if x.get('cand_recall') is not None]
    print(f"证据门：候选 16 段平均覆盖证据 {100*st.mean(cr):.1f}%（完全没覆盖 {100*sum(c == 0 for c in cr)/len(cr):.1f}% 的题）；"
          f"每题证据门耗时 中位 {st.median(x['gate_time'] for x in g):.1f}s；判「是」的段数 中位 {st.median(sum(s > 0 for s in x['gate_scores']) for x in g)}")


if __name__ == '__main__':
    for ds in (sys.argv[1:] or ['qaego4d', 'cgbench_lr']):
        report(ds)
