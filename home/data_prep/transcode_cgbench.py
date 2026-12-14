"""Build a low-res video cache for a subset of CG-Bench without downloading whole archives.

Videos live inside HF archives video_chunk_XX.zip. We read each archive's directory via
HTTP range requests, then stream only the members we need (selected by domain), transcode
them to `--fps` / short side 448 / H.264 (no audio), and delete the temporary original.

Resumable: existing cached mp4s are skipped. The video->zip index is cached in zip_index.json.

decord compatibility (ReKV/LiveVLM): they compute step = int(round(avg_fps) / sample_fps),
so the cache fps must be an integer >= 1 (fps=1 with sample_fps=0.5 -> every 2nd frame).
"""
import argparse
import io
import json
import os
import subprocess
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

API = "https://huggingface.co/api/datasets/CG-Bench/CG-Bench/tree/main"
REPO = "https://huggingface.co/datasets/CG-Bench/CG-Bench/resolve/main"


def token():
    return open(os.path.join(os.environ["HF_HOME"], "token")).read().strip()


def _get(url, headers=None, method="GET", retries=8):
    hdr = {"Authorization": f"Bearer {token()}", **(headers or {})}
    for i in range(retries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=hdr, method=method), timeout=120)
        except Exception:
            if i == retries - 1:
                raise
            time.sleep(5 * (i + 1))


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests (only requested bytes are fetched)."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        self.size = int(_get(url, method="HEAD").headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.size, self.pos + n) - 1
        data = _get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}).read()
        self.pos += len(data)
        return data

    def readinto(self, b):
        d = self.read(len(b))
        b[: len(d)] = d
        return len(d)


def build_zip_index(index_path):
    if index_path.exists():
        return json.loads(index_path.read_text())
    tree = json.load(_get(API))
    zips = sorted(x["path"] for x in tree if x["path"].startswith("video_chunk"))
    index = {}
    for name in zips:
        with zipfile.ZipFile(HTTPRangeFile(f"{REPO}/{name}")) as z:
            for m in z.namelist():
                if m.lower().endswith(".mp4"):
                    index[Path(m).stem] = [name, m]
        print(f"indexed {name}", flush=True)
    index_path.write_text(json.dumps(index))
    return index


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


def transcode(vid, zip_name, member, tmp_dir, out_dir, fps, crf):
    out = out_dir / f"{vid}.mp4"
    if out.exists() and out.stat().st_size > 0:
        return {"video_id": vid, "status": "skip"}
    tmp_in, tmp_out = tmp_dir / f"{vid}.src.mp4", tmp_dir / f"{vid}.out.mp4"
    vf = f"fps={fps},scale='if(gt(iw,ih),-2,448)':'if(gt(iw,ih),448,-2)'"
    try:
        with zipfile.ZipFile(HTTPRangeFile(f"{REPO}/{zip_name}")) as z, z.open(member) as src, \
                open(tmp_in, "wb") as dst:
            while chunk := src.read(1 << 25):
                dst.write(chunk)
        meta = probe(tmp_in)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "4", "-i", str(tmp_in), "-an",
                        "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
                        "-pix_fmt", "yuv420p", str(tmp_out)], check=True)
        cache_meta = probe(tmp_out)
        os.replace(tmp_out, out)
        return {"video_id": vid, "status": "ok", "zip": zip_name, "orig": meta, "cache": cache_meta,
                "orig_bytes": tmp_in.stat().st_size, "cache_bytes": out.stat().st_size}
    except Exception as e:  # logged; rerun retries
        return {"video_id": vid, "status": "error", "zip": zip_name, "error": repr(e)[:500]}
    finally:
        for p in (tmp_in, tmp_out):
            if p.exists():
                p.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anno", required=True, help="cgbench.json (GitHub copy)")
    ap.add_argument("--domains", nargs="+", required=True)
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
    want = sorted({x["video_uid"] for x in anno if x["domain"] in set(args.domains)})
    index = build_zip_index(out_dir.parent / "cgbench_zip_index.json")
    missing = [v for v in want if v not in index]
    todo = [v for v in want if v in index]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(want)} videos wanted, {len(missing)} not found in archives, {len(todo)} to process",
          flush=True)

    t0, n = time.time(), {"ok": 0, "skip": 0, "error": 0}
    with open(out_dir / "manifest.jsonl", "a") as manifest, ProcessPoolExecutor(args.workers) as ex:
        futs = [ex.submit(transcode, v, *index[v], tmp_dir, out_dir, args.fps, args.crf) for v in todo]
        for f in as_completed(futs):
            r = f.result()
            n[r["status"]] += 1
            manifest.write(json.dumps(r) + "\n")
            manifest.flush()
            if sum(n.values()) % 10 == 0:
                print(f"{sum(n.values())}/{len(todo)} {n} {time.time() - t0:.0f}s", flush=True)
    print(f"done {n} in {time.time() - t0:.0f}s; missing={missing[:10]}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
