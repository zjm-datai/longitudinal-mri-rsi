#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
umask 077

state_dir="$root/state"
log_dir="$root/logs"
token_file="$state_dir/.hf_token"
status_file="$state_dir/data-pull-status.json"
lock_file="$state_dir/data-pull-supervisor.lock"
python="$root/.venv/bin/python"
mkdir -p "$state_dir" "$log_dir" "$root/tmp" "$root/cache/pycache"

exec 8>"$lock_file"
if ! flock -n 8; then
  printf 'Another data-pull supervisor is already running.\n' >&2
  exit 3
fi

cleanup() {
  rm -f "$token_file"
}
trap cleanup EXIT HUP INT TERM

write_status() {
  printf '{"state":"%s","updated":"%s","pid":%s}\n' \
    "$1" "$(date --iso-8601=seconds)" "$$" >"$status_file"
}

active_lock_pid() {
  if [[ ! -e "$root/.project-lock" ]]; then
    return 1
  fi
  "$python" -c 'import json; print(json.load(open(".project-lock"))["pid"])' 2>/dev/null || return 1
}

lock_is_live() {
  local pid
  pid="$(active_lock_pid)" || return 1
  [[ "$pid" =~ ^[0-9]+$ && -e "/proc/$pid/cmdline" ]]
}

recover_dead_lock() {
  if [[ -e "$root/.project-lock" ]] && ! lock_is_live; then
    "$python" -m mri_exp.cli recover-lock
  fi
}

export PYTHONPYCACHEPREFIX="$root/cache/pycache"
export TMPDIR="$root/tmp"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export HF_HUB_DISABLE_XET=1
export HF_HUB_DISABLE_TELEMETRY=1

if [[ ! -s "$token_file" ]]; then
  write_status "missing_token"
  printf 'Missing private token file: %s\n' "$token_file" >&2
  exit 4
fi
chmod 600 "$token_file"
HF_TOKEN="$(<"$token_file")"
export HF_TOKEN

write_status "waiting_for_existing_pull"
while lock_is_live; do
  sleep 20
done
recover_dead_lock

write_status "fetching_tables"
attempt=1
max_attempts=10
while ! nice -n 10 ionice -c 3 "$python" -m mri_exp.cli fetch-tables; do
  if (( attempt >= max_attempts )); then
    write_status "failed_tables"
    exit 5
  fi
  recover_dead_lock
  delay=$((30 * attempt))
  (( delay > 300 )) && delay=300
  printf 'fetch-tables failed; retry %d/%d in %d seconds.\n' "$((attempt + 1))" "$max_attempts" "$delay"
  sleep "$delay"
  attempt=$((attempt + 1))
done

write_status "building_candidates"
if ! nice -n 10 ionice -c 3 "$python" -m mri_exp.cli candidates; then
  write_status "failed_candidates"
  exit 6
fi

rm -f "$token_file"
write_status "complete"
printf 'Completed metadata/report download and candidate generation.\n'
