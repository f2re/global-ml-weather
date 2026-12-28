#!/usr/bin/env bash
# One isolated, fixed-revision pair. The caller sets a process-group timeout.
set -euo pipefail
umask 077
dest=$1
data=$2
project=$3
python=$4
sha=$5
cd "$dest/code"
test "$(git rev-parse HEAD)" = "$sha"
test -z "$(git status --porcelain)"
exec 9>"$dest/experiment.lock"
flock -n 9
test ! -e "$dest/status"
trap 'rc=$?; echo "exit=$rc"; date -u; if ((rc)); then echo failed > "$dest/status"; fi' EXIT
export PYTHONPATH=. OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
inputs="$project/data/mesh13-inputs"
norm="$inputs/graphcast-norms.json"
static="$inputs/static-mesh4"
climate="$project/outputs/climatology-mesh4"
defs=experiments/measured-profile-scale
echo preflight > "$dest/status"
date -u; pwd; git rev-parse HEAD
sha256sum "$defs"/{qc-retraining,train-wind-control,train-wind-direct}.json "$data/surface/dataset.json"
echo "09c58349d083dc679974a3fdcf933d3d955b299218d10b676d8b8c7750cb8234  $norm" | sha256sum -c -
echo "817122a66689f1418caa62034db8ca781a9b76f3b06ff638a537fd57e8dc7d28  $inputs/profile_dataset/dataset.json" | sha256sum -c -
"$python" - "$dest" "$defs" <<'PY'
from pathlib import Path
import sys
from global_weather.pipeline.io import read_json, atomic_json
from global_weather.joint_observation_training import _device, _config
import torch
dest, defs = map(Path, sys.argv[1:])
plan = read_json(defs / 'qc-retraining.json')
if _device().type == 'cuda' and torch.cuda.mem_get_info()[0] < 5*1024**3:
    raise RuntimeError("Insufficient free VRAM for the declared pair")
for variant in ('control', 'direct'):
    cfg = read_json(defs / f'train-wind-{variant}.json')
    cfg.update(plan['overrides'], experiment_id=plan['experiment_id'] + '-' + variant)
    _config(cfg)
    atomic_json(dest / f'{variant}.json', cfg)
PY
sha256sum "$dest"/{control,direct}.json
set -x
timeout 180 "$python" -m pytest -q tests/test_station_climatology.py tests/test_observation_data.py tests/test_station_pressure_qc.py tests/test_station_variable_qc.py tests/test_joint_observation_data.py tests/test_joint_observation_inference.py tests/test_joint_monthly_verification.py tests/test_joint_rollout_resume.py tests/test_profile_graphcast_normalization.py tests/test_observation_training.py tests/test_joint_observation_model.py tests/test_direct_wind_momentum.py
timeout 420 "$python" -m global_weather.joint_observation_data --surface "$data/surface" --profile "$inputs/profile_dataset" --output "$dest/joint" --campaign extended_2023_2026 --issue-stride-hours 6
timeout 600 "$python" experiments/coupled-blind-72h-20261207/precheck-pilot-issues.py --dataset "$dest/joint" --norm "$norm" --config "$dest/control.json" --output "$dest/preflight.json"
echo training > "$dest/status"
train_variant() {
    local variant=$1
    local bootstrap='import runpy,torch
if torch.cuda.is_available(): torch.cuda.set_per_process_memory_fraction((2*1024**3)/torch.cuda.get_device_properties(0).total_memory,0)
runpy.run_module("global_weather.joint_observation_training",run_name="__main__",alter_sys=True)'
    local rc=0
    nice -n 10 "$python" -u -c "$bootstrap" --dataset "$dest/joint" --norm "$norm" --config "$dest/$variant.json" --climatology "$climate" --static "$static" --output "$dest/$variant" > "$dest/$variant.log" 2>&1 || rc=$?
    echo "$rc" > "$dest/$variant.exit"
    return "$rc"
}
train_variant control & control=$!
train_variant direct & direct=$!
rc=0
wait "$control" || rc=1
wait "$direct" || rc=1
if ((rc)); then exit 1; fi
echo trained > "$dest/status"
