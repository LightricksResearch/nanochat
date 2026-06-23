#!/usr/bin/env bash
# nanochat in-pod entrypoint — baked into the per-commit image (committed to the
# fork). The EnvironmentAdapter launches it as:
#
#     bash entrypoint.sh <run_name> <sentinel_uri> <metric_key>
#
# (the three ${...} tokens are substituted by the adapter; everything else is
# ordinary bash, so there is no clash with the ${token} substitution syntax.)
#
# It runs training, then ALWAYS writes a GCS sentinel {exit_code, metric,
# finished_at} on exit — durable across the pod-GC TTL, and the primary signal
# the launcher's monitor() reads. The metric is also re-derivable from logs by
# extractors.nanochat_bpb, so a kept result is replayable either way.
set -uo pipefail

RUN_NAME="$1"
SENTINEL="$2"
METRIC_KEY="$3"
LOG=/tmp/train.log

finish() {
  code=$?
  bpb=$(grep -oiE 'validation bpb:[[:space:]]*[0-9.]+' "$LOG" 2>/dev/null | tail -1 \
        | grep -oE '[0-9.]+$' || true)
  python - "$code" "$bpb" "$METRIC_KEY" <<'PY' | gsutil cp - "$SENTINEL" || true
import datetime, json, sys
code, bpb, key = int(sys.argv[1]), sys.argv[2], sys.argv[3]
metric = {key: float(bpb)} if bpb else {}
print(json.dumps({
    "exit_code": code,
    "metric": metric,
    "finished_at": datetime.datetime.utcnow().isoformat() + "Z",
}))
PY
}
trap finish EXIT

cd /opt/nanochat
python -m nanochat.dataset -n 8
torchrun --standalone --nproc_per_node="${NPROC:-8}" -m scripts.base_train -- \
    --depth=20 --run="$RUN_NAME" 2>&1 | tee "$LOG"
