"""LiveVLM MLVU 打分：复用官方 benchmarks/mlvu/eval.py 的 check_ans（只读加载，不改 LiveVLM 目录）。
两种口径：全集（dev_debug_mc.json 全部 1242 个视频）与前 500 个视频（json_files[:500]，即官方脚本 test_size=500）。
用法：python3 score_livevlm_mlvu.py <merge.jsonl>
"""
import sys
import json
import math
import importlib.util
from collections import defaultdict

LV = '/projects/haiqian001/vlm_agentic_rl/code/LiveVLM/benchmarks/mlvu'
spec = importlib.util.spec_from_file_location('lv_eval', f'{LV}/eval.py')
lv_eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lv_eval)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * p, 100 * (c - h), 100 * (c + h)


def score(rows, label):
    import contextlib, io
    by = defaultdict(lambda: [0, 0])
    bad = 0
    for r in rows:
        bad += lv_eval.map_prediction_to_option(r['pred']) not in 'abcd'
        with contextlib.redirect_stdout(io.StringIO()):
            ok = lv_eval.check_ans(pred=r['pred'], gt=r['answer'].lower())
        by[r['task_type']][0] += int(ok)
        by[r['task_type']][1] += 1
    k = sum(v[0] for v in by.values())
    n = sum(v[1] for v in by.values())
    p, lo, hi = wilson(k, n)
    task_avg = sum(100 * v[0] / v[1] for v in by.values()) / len(by)
    print(f'\n== {label}: {k}/{n} = {p:.2f} (95% CI {lo:.1f}–{hi:.1f})；任务平均 {task_avg:.2f}；未按格式作答 {bad}')
    print('   ' + ' / '.join(f'{t} {100*v[0]/v[1]:.1f} (n={v[1]})' for t, v in sorted(by.items())))


def main():
    rows = []
    with open(sys.argv[1]) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(eval(line))  # 与官方 eval.py 相同的读法
    gt = json.load(open(f'{LV}/dev_debug_mc.json'))
    first500 = {v['video_id'] for v in gt[:500]}
    allv = {v['video_id'] for v in gt}
    print(f'行数 {len(rows)}；涉及视频 {len({r["video_id"] for r in rows})} / {len(allv)}')
    score(rows, '全集')
    score([r for r in rows if r['video_id'] in first500], '前 500 个视频')


if __name__ == '__main__':
    main()
