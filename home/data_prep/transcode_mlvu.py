"""Build a low-res cache of the MLVU dev multiple-choice videos (the 7 tasks used by ReKV/LiveVLM).

Each video is a separate mp4 in the gated HF repo MLVU/MVLU (MLVU/video/<task>/<name>.mp4).
For each one: download to tmp -> ffprobe -> transcode to `--fps` / short side 448 / H.264,
no audio -> delete the original. Output keeps the layout <out_dir>/<task>/<name>.mp4 so that
ReKV (data/mlvu/videos/<task>/<name>.mp4) and LiveVLM (--video_path + last two path parts)
read it unchanged. Resumable: existing outputs are skipped.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO = "https://huggingface.co/datasets/MLVU/MVLU/resolve/main/MLVU/video"


def token():
    return open(os.path.join(os.environ["HF_HOME"], "token")).read().strip()


def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,avg_frame_rate:format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    j = json.loads(out)
    s = j["streams"][0]
    num, den = s["avg_frame_rate"].split("/")
    return {"width": s["width"], "height": s["height"],
            "fps": float(num) / float(den) if float(den) else None,
            "duration": float(j["format"]["duration"])}


def transcode(rel, tmp_dir, out_dir, fps, crf):
    out = out_dir / rel
    if out.exists() and out.stat().st_size > 0:
        return {"video": rel, "status": "skip"}
    out.parent.mkdir(parents=True, exist_ok=True)
    stem = rel.replace("/", "__")
    tmp_in, tmp_out = tmp_dir / f"{stem}.src", tmp_dir / f"{stem}.out.mp4"
    vf = f"fps={fps},scale='if(gt(iw,ih),-2,448)':'if(gt(iw,ih),448,-2)'"
    try:
        subprocess.run(["curl", "-sSL", "--fail", "--retry", "8", "--retry-delay", "10",
                        "-H", f"Authorization: Bearer {token()}", "-o", str(tmp_in),
                        f"{REPO}/{rel}"], check=True)
        meta = probe(tmp_in)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "4", "-i", str(tmp_in), "-an",
                        "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
                        "-pix_fmt", "yuv420p", str(tmp_out)], check=True)
        cache_meta = probe(tmp_out)
        os.replace(tmp_out, out)
        return {"video": rel, "status": "ok", "orig": meta, "cache": cache_meta,
                "orig_bytes": tmp_in.stat().st_size, "cache_bytes": out.stat().st_size}
    except Exception as e:  # logged; rerun retries
        return {"video": rel, "status": "error", "error": repr(e)[:500]}
    finally:
        for p in (tmp_in, tmp_out):
            if p.exists():
                p.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anno", required=True, help="ReKV/LiveVLM dev_debug_mc.json")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tmp_dir", required=True)
    ap.add_argument("--fps", type=int, default=1)
    ap.add_argument("--crf", type=int, default=23)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    out_dir, tmp_dir = Path(args.out_dir), Path(args.tmp_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    anno = json.load(open(args.anno))
    # longest first so the 9 h video does not end up alone at the tail
    anno.sort(key=lambda x: -x["duration"])
    todo = list(dict.fromkeys("/".join(x["video_path"].split("/")[-2:]) for x in anno))
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(todo)} videos to process", flush=True)

    t0, n = time.time(), {"ok": 0, "skip": 0, "error": 0}
    with open(out_dir / "manifest.jsonl", "a") as manifest, ProcessPoolExecutor(args.workers) as ex:
        futs = [ex.submit(transcode, rel, tmp_dir, out_dir, args.fps, args.crf) for rel in todo]
        for f in as_completed(futs):
            r = f.result()
            n[r["status"]] += 1
            manifest.write(json.dumps(r) + "\n")
            manifest.flush()
            if sum(n.values()) % 25 == 0:
                print(f"{sum(n.values())}/{len(todo)} {n} {time.time() - t0:.0f}s", flush=True)
    print(f"done {n} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
