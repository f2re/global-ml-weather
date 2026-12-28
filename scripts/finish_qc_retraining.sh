#!/usr/bin/env bash
# Only read completed training artifacts. One evaluator per training pair.
set -euo pipefail
umask 077
dest=$1
training=$2
data=$3
old=$4
python=$5
revision=$6
deadline=$7
cd "$dest/code"
test "$(git rev-parse HEAD)" = "$revision"
test -z "$(git status --porcelain)"
exec 9>"$training/evaluation.lock"
flock -n 9
test ! -e "$dest/status"
state() {
    echo "$1" > "$dest/.status"
    mv "$dest/.status" "$dest/status"
    date -u
    echo "$1"
}
trap 'rc=$?; echo "exit=$rc"; if ((rc)); then state failed; fi' EXIT
trap 'exit 124' TERM
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. MPLCONFIGDIR="$dest/mpl"
pwd
git rev-parse HEAD
state waiting
while [[ "$(cat "$training/status")" = training ]]; do
    (( $(date +%s) < deadline ))
    sleep 30
done
test "$(cat "$training/status")" = trained
for variant in control direct; do
    test "$(cat "$training/$variant.exit")" = 0
done
bounded() {
    local remaining=$((deadline - $(date +%s)))
    (( remaining > 0 ))
    timeout --kill-after=30 "$remaining" nice -n 10 "$python" -u "$@"
}
state staging
bounded -m scripts.evaluate_qc_retraining "$data" "$dest/history"
state forecasting
bounded -m scripts.evaluate_qc_retraining --run "$training" "$dest/history" "$dest/forecasts"
state scoring
bounded -m scripts.score_qc_retraining "$training" "$data" "$old" "$dest/forecasts" "$dest/results"
bounded -m scripts.plot_qc_retraining "$dest/results"
cd "$dest"
sha256sum history/* forecasts/{selection,groups}.json forecasts/*-paired/{comparison,control-metrics,layer-metrics}.json results/* > SHA256SUMS
sha256sum -c SHA256SUMS
state complete
