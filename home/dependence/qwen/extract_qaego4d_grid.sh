#!/bin/bash
# 把 QAEgo4D 原视频（1920x1440@30fps）按 ReKV 的 0.5fps 网格（step=int(round(fps)/0.5)，第 0、step、2step… 帧）抽出，缩到高 448，存成小 mp4。
# 网格视频第 j 帧 = 原视频第 j*step 帧。用法：extract_qaego4d_grid.sh <video_list.txt> <out_dir>
set -euo pipefail
LIST=$1; OUT=$2; mkdir -p $OUT
FF=/projects/haiqian001/envs/media/bin
one() {
  src=$1; out=$2/$(basename $src)
  [ -s "$out" ] && return 0
  fps=$($FF/ffprobe -v error -select_streams v:0 -show_entries stream=r_frame_rate -of csv=p=0 "$src")
  step=$(python3 -c "from fractions import Fraction as F; print(int(round(float(F('$fps')))/0.5))")
  $FF/ffmpeg -v error -threads 2 -i "$src" -vf "select=not(mod(n\,$step)),scale=-2:448" -fps_mode vfr -c:v libx264 -crf 16 -preset veryfast -pix_fmt yuv420p -an "$out.tmp.mp4" && mv "$out.tmp.mp4" "$out"
}
export -f one; export FF
xargs -P 8 -I{} bash -c 'one "$@"' _ {} $OUT < $LIST
