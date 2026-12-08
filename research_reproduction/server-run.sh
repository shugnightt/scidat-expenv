#!/usr/bin/env bash
# Launch with nohup setsid bash, from an already provisioned checkout.
set -euo pipefail
if (( $# < 3 )); then
    printf 'Usage: %s RUN_ID DATA_ROOT OUTPUT_ROOT [research run options]\n' "$0" >&2
    exit 64
fi
run_id=$1
if [[ ! $run_id =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,119}$ || $run_id == *. ]]; then
    printf 'Invalid run ID: %s\n' "$run_id" >&2
    exit 64
fi
data_root=$(realpath -m -- "$2")
output_root=$(realpath -m -- "$3")
shift 3
for arg in "$@"; do
    case "$arg" in
        --config|--config=*|--dataset|--dataset=*|--metric|--metric=*) ;;
        -* )
            printf 'Unsupported runner option: %s\n' "$arg" >&2
            exit 64 ;;
    esac
done

pgid=$(ps -o pgid= -p "$$" | tr -d '[:space:]')
if [[ $pgid != "$$" ]]; then
    printf 'Start this runner with nohup setsid bash\n' >&2
    exit 64
fi
cd -- "$(dirname -- "$0")/.."
python=${SCIDAT_REPRO_PYTHON:-.venv-reproduction/bin/python}
if [[ ! -x $python ]]; then
    printf 'Missing executable Python: %s\n' "$python" >&2
    exit 69
fi
git_head=$(git rev-parse HEAD)
job="$output_root/.jobs/$run_id"
mkdir -p -- "$job"
exec 9>"$job/supervisor.lock"
if ! flock -n 9; then
    printf 'The supervisor already holds the run lock: %s\n' "$job" >&2
    exit 75
fi

started=$(date -u +%FT%TZ)
log="$job/run-$(date -u +%Y%m%dT%H%M%SZ)-$$.log"
archive="$job/$run_id.zip"
printf 'pid=%s pgid=%s log=%s\n' "$$" "$pgid" "$log"
exec >>"$log" 2>&1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}" TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

child=
pipeline_code=
write_status() {
    local state=$1 code=${2:-} now
    now=$(date -u +%FT%TZ)
    {
        printf 'state=%s\nrun_id=%s\npid=%s\npgid=%s\nchild_pid=%s\n' "$state" "$run_id" "$$" "$pgid" "$child"
        printf 'started_utc=%s\nupdated_utc=%s\ngit_head=%s\n' "$started" "$now" "$git_head"
        printf 'log=%s\narchive=%s\nexit_code=%s\npipeline_exit_code=%s\n' "$log" "$archive" "$code" "$pipeline_code"
    } >"$job/.status-$$"
    mv -f -- "$job/.status-$$" "$job/status"
    printf '%s %s pid=%s pgid=%s child=%s exit=%s pipeline_exit=%s\n' \
        "$now" "$state" "$$" "$pgid" "$child" "$code" "$pipeline_code"
}
interrupt() {
    local code=$1
    trap '' TERM INT
    kill -TERM -- "-$pgid" 2>/dev/null || true
    if [[ -n $child ]]; then wait "$child" || true; fi
    child=
    write_status interrupted "$code"
    exit "$code"
}
trap 'interrupt 143' TERM
trap 'interrupt 130' INT

"$python" -u -m research_reproduction run --run "$run_id" --data-root "$data_root" \
    --output-root "$output_root" "$@" &
child=$!
write_status running
pipeline_code=0
wait "$child" || pipeline_code=$?
child=
if [[ $pipeline_code != 0 && $pipeline_code != 2 ]]; then
    write_status failed "$pipeline_code"
    exit "$pipeline_code"
fi

"$python" -u -m research_reproduction.export "$output_root/$run_id" "$archive" "$pipeline_code" &
child=$!
write_status archiving
archive_code=0
wait "$child" || archive_code=$?
child=
if [[ $archive_code != 0 ]]; then
    write_status archive_failed "$archive_code"
    exit "$archive_code"
fi
write_status verified_archive_ready "$pipeline_code"
exit "$pipeline_code"
