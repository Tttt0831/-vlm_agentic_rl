"""Per-second change signals for each video (CPU only).

For every video in an annotation file (ReKV-style list: video_id, video_path,
duration, conversations[].temporal_windows), decode grayscale frames at 1 fps,
downscaled, and compute per-second signals:

  diff : mean |f_t - f_{t-1}|                       (plain frame difference)
  pred : mean |f_t - mean(f_{t-5..t-1})|            (deviation from recent average)
  mc   : mean |f_t - shift(f_{t-1})| on the overlap  (after removing global translation)
  cam  : magnitude of the estimated global translation (camera / head motion proxy)

Outputs one .npz per video into --out.  Already-finished videos are skipped,
so the script can be re-run after an interruption.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from multiprocessing import Pool

import numpy as np

W, H = 96, 72


def decode_gray(path, ffmpeg, threads, fps):
    cmd = [ffmpeg, "-nostdin", "-v", "error", "-threads", str(threads), "-i", path,
           "-vf", f"fps={fps},scale={W}:{H},format=gray", "-f", "rawvideo", "-"]
    out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.decode(errors="replace")[-500:])
    buf = np.frombuffer(out.stdout, dtype=np.uint8)
    n = buf.size // (W * H)
    return buf[: n * W * H].reshape(n, H, W).astype(np.float32) / 255.0


def phase_shift(prev, cur, max_shift):
    a = cur - cur.mean()
    b = prev - prev.mean()
    R = np.fft.fft2(a) * np.conj(np.fft.fft2(b))
    R /= np.abs(R) + 1e-8
    r = np.real(np.fft.ifft2(R))
    dy, dx = np.unravel_index(np.argmax(r), r.shape)
    if dy > H // 2:
        dy -= H
    if dx > W // 2:
        dx -= W
    dy = int(np.clip(dy, -max_shift[0], max_shift[0]))
    dx = int(np.clip(dx, -max_shift[1], max_shift[1]))
    return dy, dx


def mc_diff(prev, cur, dy, dx):
    shifted = np.roll(prev, (dy, dx), axis=(0, 1))
    y0, y1 = max(dy, 0), H + min(dy, 0)
    x0, x1 = max(dx, 0), W + min(dx, 0)
    if y1 - y0 < H // 3 or x1 - x0 < W // 3:
        return float(np.mean(np.abs(cur - prev)))
    return float(np.mean(np.abs(cur[y0:y1, x0:x1] - shifted[y0:y1, x0:x1])))


def signals(frames):
    n = len(frames)
    diff = np.zeros(n, np.float32)
    pred = np.zeros(n, np.float32)
    mc = np.zeros(n, np.float32)
    cam = np.zeros(n, np.float32)
    max_shift = (H // 3, W // 3)
    for t in range(1, n):
        cur, prev = frames[t], frames[t - 1]
        diff[t] = np.mean(np.abs(cur - prev))
        lo = max(0, t - 5)
        pred[t] = np.mean(np.abs(cur - frames[lo:t].mean(axis=0)))
        dy, dx = phase_shift(prev, cur, max_shift)
        mc[t] = mc_diff(prev, cur, dy, dx)
        cam[t] = float(np.hypot(dy, dx))
    if n > 1:
        for arr in (diff, pred, mc, cam):
            arr[0] = arr[1]
    return diff, pred, mc, cam


def work(args):
    vid, path, out_dir, ffmpeg, threads, fps = args
    dst = os.path.join(out_dir, vid + ".npz")
    if os.path.exists(dst):
        return vid, "skip", 0.0
    t0 = time.time()
    try:
        frames = decode_gray(path, ffmpeg, threads, fps)
        if len(frames) < 3:
            return vid, "too_short", time.time() - t0
        diff, pred, mc, cam = signals(frames)
        tmp = dst + ".tmp.npz"
        np.savez_compressed(tmp, diff=diff, pred=pred, mc=mc, cam=cam, n=len(frames), fps=fps)
        os.replace(tmp, dst)
        return vid, "ok", time.time() - t0
    except Exception as e:  # keep going on bad files
        return vid, "error: " + str(e)[:200], time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", default="", help="prefix for relative video_path")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    data = json.load(open(a.ann))
    jobs = []
    for e in data:
        p = e["video_path"]
        if not os.path.isabs(p):
            p = os.path.join(a.root, p)
        jobs.append((str(e["video_id"]), p, a.out, a.ffmpeg, a.threads, a.fps))
    if a.limit:
        jobs = jobs[: a.limit]

    t0 = time.time()
    done = 0
    with Pool(a.workers) as pool:
        for vid, status, dt in pool.imap_unordered(work, jobs):
            done += 1
            print(f"[{done}/{len(jobs)}] {vid} {status} {dt:.1f}s (elapsed {time.time() - t0:.0f}s)", flush=True)
    print("finished", flush=True)


if __name__ == "__main__":
    sys.exit(main())
