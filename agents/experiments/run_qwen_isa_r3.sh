#!/usr/bin/env bash
# Run from tmux. Reuse the same tag to resume; no A2 jobs are launched.
set -euo pipefail
usage() {
  printf '%s\n' '用法：run_qwen_isa_r3.sh [--dry-run|--summary-only] [标签]' \
    '默认标签 main；不加选项即正式运行或续跑。--dry-run 单独预览；--summary-only 只重算已完成批次。'
}
mode=()
case ${1:-} in
  -h|--help) usage; exit 0 ;;
  --dry-run|--summary-only) mode=("$1"); shift ;;
esac
tag=${1-main}
if (( $# > 1 )) || [[ $tag == preview-* || ! $tag =~ ^[a-z0-9][a-z0-9-]{0,21}$ ]]; then usage >&2; exit 2; fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
umask 077
conda_bin=${CONDA_EXE:-conda}
if [[ $conda_bin == /* ]]; then export PATH="${conda_bin%/*}:$PATH"; fi
command -v "$conda_bin" >/dev/null || { echo '请先初始化 Conda 或设置 CONDA_EXE。' >&2; exit 1; }
exp="emb19-qwen-isa-r3-$tag"
if [[ ${mode[0]:-} == --dry-run ]]; then exp="emb19-qwen-isa-r3-preview-$tag"; fi
out="agents/generated/experiments/$exp"
mkdir -p -- "$out"
exec 9>"$out/launcher.lock"
flock -n 9 || { echo "批次 $exp 已在运行，拒绝重复启动。" >&2; exit 1; }
log="$out/launcher.log"
printf '\n[%s] %s | %s | A0+A1: 19 × 3 × 2 | A2: 只读历史结果 | %s\n' \
  "$(date -Is)" "$exp" "${mode[*]:-正式运行/续跑}" "$log" | tee -a "$log"
PYTHONUNBUFFERED=1 "$conda_bin" run -n mico_env --no-capture-output python3 -B \
  -m agents.experiments.qwen_isa_pair "$exp" "${mode[@]}" 2>&1 | tee -a "$log"
