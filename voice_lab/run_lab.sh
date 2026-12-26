#!/usr/bin/env bash
# Usage: run_lab.sh /path/to/MeanVC2
set -u
MVC="$1"
LAB="$(cd "$(dirname "$0")" && pwd)"
OUT="$LAB/results"
rm -rf "$OUT"; mkdir -p "$OUT/in" "$OUT/out"
LOG="$OUT/log.txt"
{
  echo "date: $(date -u)"; echo "cpu: $(nproc) cores, $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
  python -c "import torch; print('torch', torch.__version__, 'threads', torch.get_num_threads())"
} > "$LOG"

to16k() { ffmpeg -hide_banner -loglevel error -y -i "$1" -ac 1 -ar 16000 -sample_fmt s16 "$2"; }

# Inputs: user clips first, then the repo's own example audio as a fallback.
shopt -s nullglob
for f in "$LAB"/clips/source* "$LAB"/clips/target*; do
  b="$(basename "${f%.*}")"; to16k "$f" "$OUT/in/$b.wav"
done
if ! ls "$OUT"/in/source*.wav >/dev/null 2>&1 || ! ls "$OUT"/in/target*.wav >/dev/null 2>&1; then
  i=0
  for f in $(find "$MVC/example" -type f \( -name '*.wav' -o -name '*.flac' -o -name '*.mp3' \) | sort | head -4); do
    i=$((i+1)); r=$([ $((i % 2)) -eq 1 ] && echo source || echo target)
    to16k "$f" "$OUT/in/${r}_example$i.wav"; echo "example $i: $f -> ${r}_example$i" >> "$LOG"
  done
fi
ls -la "$OUT/in" >> "$LOG"

dur() { ffprobe -v error -show_entries format=duration -of csv=p=0 "$1"; }

cd "$MVC"
for s in "$OUT"/in/source*.wav; do
  for t in "$OUT"/in/target*.wav; do
    sn=$(basename "${s%.wav}"); tn=$(basename "${t%.wav}")
    for m in 120ms 40ms; do
      o="$OUT/out/${sn}__to__${tn}__$m.wav"
      st=$(date +%s.%N)
      python src/infer/infer_e2e.py --model "$m" --source-wav "$s" --target-wav "$t" --output-wav "$o" --steps 3 >> "$OUT/e2e_$m.txt" 2>&1
      rc=$?; en=$(date +%s.%N)
      echo "e2e $m $sn->$tn rc=$rc seconds=$(echo "$en - $st" | bc) audio_s=$(dur "$s")" >> "$LOG"
    done
  done
done

# Streaming engine speed (the part that matters for live calls).
first=$(ls "$OUT"/in/source*.wav | head -1)
if [ -n "$first" ] && [ -d runtime ]; then
  cd runtime
  for m in 40ms 120ms; do
    st=$(date +%s.%N)
    python run_rt.py --mode file --input "$first" --output "$OUT/out/streaming_$m.wav" --model "$m" > "$OUT/rt_$m.txt" 2>&1
    rc=$?; en=$(date +%s.%N)
    echo "streaming $m rc=$rc seconds=$(echo "$en - $st" | bc) audio_s=$(dur "$first")" >> "$LOG"
  done
  cd ..
fi
# Also keep the 1-thread speed: a laptop shares its CPU with the video side.
if [ -n "$first" ] && [ -d runtime ]; then
  cd runtime
  st=$(date +%s.%N)
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python run_rt.py --mode file --input "$first" --output "$OUT/out/streaming_40ms_1thread.wav" --model 40ms > "$OUT/rt_40ms_1thread.txt" 2>&1
  rc=$?; en=$(date +%s.%N)
  echo "streaming 40ms 1-thread rc=$rc seconds=$(echo "$en - $st" | bc) audio_s=$(dur "$first")" >> "$LOG"
fi
for f in "$OUT"/*.txt; do echo "== $f"; tail -25 "$f"; done
