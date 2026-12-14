"""Does "something changed here" predict "this will be asked about"?

Reads the per-second signals written by extract_signals.py and the question
evidence windows, and reports:

  A. video-level AUROC: per video, signal score vs. "second lies in any evidence window"
  B. question-level AUROC: each question's window vs. seconds outside every window
     of that video, broken down by question type
  C. peak hit rate: share of evidence windows containing a top-10% second

Nulls: circular shifts of the signal within each video (keeps autocorrelation).
Baselines: relative position, leave-one-video-out position prior, random.
"""
import argparse
import glob
import json
import os
import re

import numpy as np

SIGNALS = ["diff", "pred", "mc", "cam"]
NAMES = {
    "diff": "帧差（与上一秒）",
    "pred": "与前 5 秒平均的差",
    "mc": "扣除镜头平移后的残差",
    "cam": "镜头平移幅度",
    "pos_rel": "相对位置（越靠后越高）",
    "pos_prior": "位置先验（留一法）",
    "random": "随机打分",
}


def rankdata(a):
    sorter = np.argsort(a, kind="mergesort")
    inv = np.empty_like(sorter)
    inv[sorter] = np.arange(len(a))
    a_s = a[sorter]
    obs = np.r_[True, a_s[1:] != a_s[:-1]]
    dense = obs.cumsum()[inv]
    count = np.r_[np.nonzero(obs)[0], len(obs)]
    return 0.5 * (count[dense] + count[dense - 1] + 1)


def auc_from_ranks(r, pos_mask):
    P = int(pos_mask.sum())
    N = len(r) - P
    if P == 0 or N == 0:
        return np.nan
    return (r[pos_mask].sum() - P * (P + 1) / 2) / (P * N)


def qa_category(q):
    s = q.lower().strip()
    if s.startswith("how many"):
        return "计数"
    if s.startswith("what color") or "what colour" in s[:12]:
        return "颜色"
    if s.startswith("where") or s.startswith("in what"):
        return "位置"
    if s.startswith("who"):
        return "人物"
    if re.match(r"^(did|do|does|is|was|were|are|have|has)\b", s):
        return "是否"
    if s.startswith("what") or s.startswith("which"):
        return "物体/动作"
    return "其他"


def load(ann_path, sig_dir, dataset):
    data = json.load(open(ann_path))
    videos = []
    for e in data:
        f = os.path.join(sig_dir, str(e["video_id"]) + ".npz")
        if not os.path.exists(f):
            continue
        d = np.load(f)
        n = int(d["n"])
        sig = {k: d[k].astype(np.float64)[:n] for k in SIGNALS}
        qs = []
        for c in e["conversations"]:
            cat = c.get("sub_category") if dataset == "cg" else qa_category(c["question"])
            idx = set()
            for s, t in c["temporal_windows"]:
                lo = max(0, int(np.floor(s)))
                hi = min(n - 1, int(np.ceil(t)))
                idx.update(range(lo, hi + 1))
            if idx:
                qs.append({"cat": cat or "其他", "idx": np.array(sorted(idx))})
        if not qs:
            continue
        y = np.zeros(n, bool)
        for q in qs:
            y[q["idx"]] = True
        videos.append({"vid": str(e["video_id"]), "n": n, "sig": sig, "qs": qs, "y": y})
    return videos


def add_baselines(videos, rng, bins=20):
    occ = []
    for v in videos:
        rel = (np.arange(v["n"]) + 0.5) / v["n"]
        b = np.minimum((rel * bins).astype(int), bins - 1)
        o = np.full(bins, np.nan)
        for k in range(bins):
            m = b == k
            if m.any():
                o[k] = v["y"][m].mean()
        occ.append(o)
        v["_bin"] = b
        v["sig"]["pos_rel"] = rel
        v["sig"]["random"] = rng.random(v["n"])
    occ = np.array(occ)
    tot = np.nansum(occ, axis=0)
    cnt = np.sum(~np.isnan(occ), axis=0)
    for i, v in enumerate(videos):
        own = np.nan_to_num(occ[i])
        own_c = (~np.isnan(occ[i])).astype(int)
        prior = (tot - own) / np.maximum(cnt - own_c, 1)
        v["sig"]["pos_prior"] = prior[v["_bin"]]
    return occ


def boot_ci(x, rng, B=2000):
    x = np.asarray([a for a in x if not np.isnan(a)])
    if len(x) == 0:
        return (np.nan, np.nan, np.nan, 0)
    bs = rng.choice(x, size=(B, len(x)), replace=True).mean(axis=1)
    return (float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(x))


def analyze_signal(videos, key, rng, n_perm):
    ranks, ys, vid_auc = [], [], []
    for v in videos:
        s = v["sig"][key]
        r = rankdata(s)
        ranks.append(r)
        ys.append(v["y"])
        vid_auc.append(auc_from_ranks(r, v["y"]))
    obs = np.nanmean(vid_auc)

    # circular-shift null for the mean video-level AUROC
    null = np.empty(n_perm)
    for p in range(n_perm):
        vals = []
        for r, y in zip(ranks, ys):
            n = len(r)
            k = rng.integers(int(0.1 * n), max(int(0.9 * n), int(0.1 * n) + 1))
            vals.append(auc_from_ranks(np.roll(r, k), y))
        null[p] = np.nanmean(vals)
    p_two = (1 + np.sum(np.abs(null - 0.5) >= abs(obs - 0.5))) / (1 + n_perm)

    # question-level AUROC (window vs. seconds outside all windows)
    q_auc = {}
    for v, r in zip(videos, ranks):
        outside = ~v["y"]
        for q in v["qs"]:
            m = np.zeros(v["n"], bool)
            m[q["idx"]] = True
            sel = m | outside
            a = auc_from_ranks(rankdata(v["sig"][key][sel]), m[sel])
            q_auc.setdefault(q["cat"], []).append(a)
            q_auc.setdefault("全部", []).append(a)

    # peak hit rate: window contains a top-10% second of the video
    hits, null_hits = [], []
    for v in videos:
        s = v["sig"][key]
        thr = np.quantile(s, 0.9)
        peak = s >= thr
        for q in v["qs"]:
            hits.append(bool(peak[q["idx"]].any()))
            sh = []
            for _ in range(50):
                k = rng.integers(int(0.1 * v["n"]), max(int(0.9 * v["n"]), int(0.1 * v["n"]) + 1))
                sh.append(bool(np.roll(peak, k)[q["idx"]].any()))
            null_hits.append(np.mean(sh))

    return {
        "video_auc": boot_ci(vid_auc, rng),
        "null_mean": float(null.mean()),
        "null_95": [float(np.percentile(null, 2.5)), float(np.percentile(null, 97.5))],
        "p_two_sided": float(p_two),
        "question_auc": {c: boot_ci(a, rng) for c, a in q_auc.items()},
        "peak_hit": float(np.mean(hits)),
        "peak_hit_null": float(np.mean(null_hits)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    ap.add_argument("--sig", required=True)
    ap.add_argument("--dataset", choices=["qa", "cg"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--perm", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    videos = load(a.ann, a.sig, a.dataset)
    occ = add_baselines(videos, rng)
    nq = sum(len(v["qs"]) for v in videos)
    cover = float(np.mean([v["y"].mean() for v in videos]))
    wlen = [len(q["idx"]) for v in videos for q in v["qs"]]
    summary = {
        "dataset": a.dataset, "videos": len(videos), "questions": nq,
        "evidence_coverage_mean": cover,
        "window_len_sec_median": float(np.median(wlen)),
        "window_len_sec_p90": float(np.percentile(wlen, 90)),
        "position_occupancy_by_bin": [float(x) for x in np.nanmean(occ, axis=0)],
        "signals": {},
    }
    for key in SIGNALS + ["pos_rel", "pos_prior", "random"]:
        summary["signals"][key] = analyze_signal(videos, key, rng, a.perm)
        r = summary["signals"][key]
        print(f"{key:10s} videoAUC {r['video_auc'][0]:.3f} [{r['video_auc'][1]:.3f},{r['video_auc'][2]:.3f}] "
              f"null {r['null_mean']:.3f} p={r['p_two_sided']:.3f}  peak {r['peak_hit']:.2f} vs {r['peak_hit_null']:.2f}", flush=True)

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"summary_{a.dataset}.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)

    lines = [f"# {a.dataset}: {len(videos)} 个视频 / {nq} 道题",
             f"证据秒占比均值 {cover:.3f}；单题证据长度中位 {summary['window_len_sec_median']:.0f} 秒（90 分位 {summary['window_len_sec_p90']:.0f} 秒）", "",
             "| 信号 | 视频级 AUROC [95% CI] | 循环平移零分布均值 | p（双侧） | 峰值命中 | 机会水平 |", "|---|---|---|---|---|---|"]
    for key, r in summary["signals"].items():
        va = r["video_auc"]
        lines.append(f"| {NAMES[key]} | {va[0]:.3f} [{va[1]:.3f}, {va[2]:.3f}] | {r['null_mean']:.3f} | {r['p_two_sided']:.3f} | {r['peak_hit']:.2f} | {r['peak_hit_null']:.2f} |")
    lines += ["", "## 题目级 AUROC（按题型）", ""]
    cats = sorted(summary["signals"]["diff"]["question_auc"].keys(), key=lambda c: -summary["signals"]["diff"]["question_auc"][c][3])
    lines.append("| 题型 | n | " + " | ".join(NAMES[k] for k in ["diff", "mc", "cam", "pos_prior"]) + " |")
    lines.append("|---|---|" + "---|" * 4)
    for c in cats:
        row = [c, str(summary["signals"]["diff"]["question_auc"][c][3])]
        for k in ["diff", "mc", "cam", "pos_prior"]:
            m, lo, hi, _ = summary["signals"][k]["question_auc"][c]
            row.append(f"{m:.3f} [{lo:.2f}, {hi:.2f}]")
        lines.append("| " + " | ".join(row) + " |")
    with open(os.path.join(a.out, f"report_{a.dataset}.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
