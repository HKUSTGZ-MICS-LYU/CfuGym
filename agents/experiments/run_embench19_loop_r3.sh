#!/usr/bin/env bash
# Run inside tmux. A fixed batch tag makes the same command resume after interruption.
set -euo pipefail
usage() {
  printf '%s\n' '用法：run_embench19_loop_r3.sh [--preset full|mini] [--dry-run] [批次标签]' \
    'full（默认）跑全部 Embench；mini 跑固定 5 项。两组分别按标签续跑。' \
    '默认直接运行；--dry-run 只生成排期。'
}
preview=()
preset=full
while (( $# )); do
  case $1 in
    -h|--help) usage; exit 0 ;;
    --dry-run) preview=(--dry-run) ;;
    --preset) shift; preset=${1:-} ;;
    --preset=*) preset=${1#*=} ;;
    *) break ;;
  esac
  [[ $preset == full || $preset == mini ]] || { usage >&2; exit 2; }
  shift
done
prefix=emb19
if [[ $preset == mini ]]; then prefix=emb5; fi
tag=${1-main}
if (( $# > 1 )) || [[ ! $tag =~ ^[a-z0-9][a-z0-9-]{0,30}$ ]]; then
  usage >&2; exit 2
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
conda_bin=${CONDA_EXE:-conda}
command -v "$conda_bin" >/dev/null || { echo '找不到 conda，请先初始化 Conda 或设置 CONDA_EXE。' >&2; exit 1; }
# Child agents also call conda by name (tmux may inherit a minimal PATH).
if [[ $conda_bin == /* ]]; then export PATH="${conda_bin%/*}:$PATH"; fi
umask 077
exp="$prefix-vivado-sweep-r3-$tag"
out="agents/generated/experiments/$exp"
mkdir -p -- "$out"
exec 9>"$out/launcher.lock"
flock -n 9 || { echo "批次 $exp 已有启动器在运行。" >&2; exit 1; }
log="$out/launcher.log"
printf '\n[%s] %s | %s | preset=%s × 2 models × 3 repeats | log: %s\n' \
  "$(date -Is)" "$exp" "${preview[*]:-正式运行}" "$preset" "$log" | tee -a "$log"
PYTHONUNBUFFERED=1 "$conda_bin" run -n mico_env --no-capture-output python3 -B agents/experiments/run_sweep.py \
  --exp-id "$exp" --preset "$preset" --models deepseek41-flash,qwen-4-35B \
  --repeats 3 --max-iters 5 --layers full --hw-langs spinal --visibility extended \
  --temperature 0.7 --jobs 4 --sbt-lock --profile-cache on \
  --conda-env mico_env --timeout 10800 --infra-retries 2 "${preview[@]}" -- \
  --loop --loop-policy explore --loop-objective performance --loop-patience 5 \
  --conformance-mode dev --cost-backend vivado --fpga-part xcau25p-ffvb676-2-e \
  --target-frequency-mhz 100 2>&1 | tee -a "$log"
