#!/bin/bash
# Runs SERVER for the selection of k (Table 5).
set -euo pipefail
BIN=$(realpath "$1")
DATA=$(realpath "$2")
OUT=$3
shift 3
HERE=$(cd "$(dirname "$0")" && pwd)
DS=("$@")
[ ${#DS[@]} -eq 0 ] && DS=(movielens bookcrossing amazon)
declare -A SRC=(
  [movielens]=ml_latest_small/split_data
  [bookcrossing]=bookcrossing/split_data
  [amazon]=amazon_reviews/Musical_Instruments/split_data)
run() {
  local tr=$1 te=$2 o=$3
  shift 3
  "$BIN" --max_k 20 "$@" --baselines --no_debug --train_dataset "$tr" --test_dataset "$te" --output_dir "$o" \
    >"$o/stdout.txt" 2>"$o/stderr.txt"
}
for ds in "${DS[@]}"; do
  src=$DATA/${SRC[$ds]}
  extra=()
  [ "$ds" != movielens ] && extra=(--sample_count 0)
  mkdir -p "$OUT/$ds/T"
  run "$src/train_data.csv" "$src/test_data.csv" "$OUT/$ds/T" "${extra[@]}"
  for s in 0 1 2 3 4 5 6 7 8 9; do
    o=$OUT/$ds/s$s
    python3 "$HERE/../dataset/make_splits.py" "$src/train_data.csv" $s "$o" 2>/dev/null
    run "$o/TRAINF.CSV" "$o/TESTF.CSV" "$o" "${extra[@]}"
  done
  echo "$ds done"
done
