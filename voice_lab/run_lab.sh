#!/usr/bin/env bash
# Usage: run_lab.sh /path/to/MeanVC2   (samples in $RUNNER_TEMP/samples, user clips in voice_lab/clips)
set -u
MVC="$1"
LAB="$(cd "$(dirname "$0")" && pwd)"
OUT="$LAB/results"; SAMPLES="${RUNNER_TEMP:-/tmp}/samples"
rm -rf "$OUT"; mkdir -p "$OUT/before" "$OUT/after" "$OUT/logs"
LOG="$OUT/log.txt"
{
  echo "date: $(date -u)"; echo "cpu: $(nproc) cores,$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
  python -c "import torch; print('torch', torch.__version__, 'threads', torch.get_num_threads())"
} > "$LOG"
mp3() { ffmpeg -hide_banner -loglevel error -y -i "$1" -ac 1 -b:a 64k "$2"; }

# User clips (optional) join the sample set under their own names.
shopt -s nullglob
for f in "$LAB"/clips/*.*; do
  [ "$(basename "$f")" = ".gitkeep" ] && continue
  b="$(basename "${f%.*}")"
  ffmpeg -hide_banner -loglevel error -y -i "$f" -ac 1 -ar 16000 -sample_fmt s16 "$SAMPLES/$b.wav"
done
ls -la "$SAMPLES" >> "$LOG"

cd "$MVC/runtime"
run() { # src tgt model threads tag
  local s="$SAMPLES/$1.wav" t="$SAMPLES/$2.wav" tag="$5"
  [ -f "$s" ] && [ -f "$t" ] || { echo "skip $1 -> $2 (missing clip)" >> "$LOG"; return; }
  if [ "$4" = 1 ]; then export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; else unset OMP_NUM_THREADS MKL_NUM_THREADS; fi
  python run_rt.py --mode file --model "$3" --target-spk "$t" --input "$s" --output "$OUT/after/$tag.wav" > "$OUT/logs/$tag.txt" 2>&1
  echo "$tag rc=$? $(grep -h 'RTF' "$OUT/logs/$tag.txt" | tail -1)" >> "$LOG"
  [ -f "$OUT/after/$tag.wav" ] && mp3 "$OUT/after/$tag.wav" "$OUT/after/$tag.mp3" && rm "$OUT/after/$tag.wav"
}
while read -r src tgt; do
  case "$src" in ''|'#'*) continue;; esac
  run "$src" "$tgt" 40ms 0 "${src}__as__${tgt}"
done < "$LAB/pairs.txt"
# Speed checks on one pair: the higher-quality model, and the live model on a single CPU thread.
run nigerian_male_1 us_female_1 120ms 0 "speed_120ms__nigerian_male_1__as__us_female_1"
run nigerian_male_1 us_female_1 40ms 1 "speed_40ms_1thread__nigerian_male_1__as__us_female_1"
for f in "$SAMPLES"/*.wav; do mp3 "$f" "$OUT/before/$(basename "${f%.wav}").mp3"; done
