#!/bin/bash
# Run a job of src/slurm/ on this machine, without Slurm: every task of its #SBATCH --array in
# turn, with the Slurm variables the job reads set as Slurm would set them.
#
#   bash src/slurm/run_local.sh <job> [job args]                 = sbatch src/slurm/<job>.sbatch [job args]
#   bash src/slurm/run_local.sh --tasks 1,3 <job> [job args]     only these array tasks
#
# <job> is the file name without .sbatch. The #SBATCH resource lines (account, partition, GPU,
# memory, walltime) are ignored: the job gets whatever GPU and memory this machine has, see
# "Running the jobs" in README.md. Each task's output goes to the terminal and to
# logs/<job>_local_<task>.log. A failed task does not stop the next one, as under Slurm; the
# exit status is non-zero if any task failed.
set -uo pipefail
cd "$(dirname "$0")/../.."

TASKS=""
if [[ ${1:-} == --tasks ]]; then
    TASKS=${2:?--tasks needs a comma-separated list, e.g. --tasks 1,3}
    shift 2
fi
JOB=${1:?usage: bash src/slurm/run_local.sh [--tasks 1,3] <job> [job args]}
shift
JOB=${JOB%.sbatch}
FILE=src/slurm/$JOB.sbatch
[[ -f $FILE ]] || { echo "[ABORT] $FILE not found" >&2; exit 1; }

# "0-11%6" -> "0 1 ... 11": the %N throttle means nothing when tasks run one after another
expand() {
    local part out=()
    for part in ${1//,/ }; do
        part=${part%%%*}
        if [[ $part == *-* ]]; then out+=($(seq "${part%-*}" "${part#*-}")); else out+=("$part"); fi
    done
    echo "${out[@]}"
}
ARRAY=$(sed -n 's/^#SBATCH --array=\([^[:space:]]*\).*/\1/p' "$FILE")
if [[ -n $TASKS ]]; then
    [[ -n $ARRAY ]] || { echo "[ABORT] $FILE is not an array job; drop --tasks" >&2; exit 1; }
    TASK_LIST=$(expand "$TASKS")
elif [[ -n $ARRAY ]]; then
    TASK_LIST=$(expand "$ARRAY")
else
    TASK_LIST=none
fi

# What the job files read from Slurm. CPUs: the job's request, capped at this machine's count.
CPUS=$(sed -n 's/^#SBATCH --cpus-per-task=\([0-9]*\).*/\1/p' "$FILE")
CPUS=${CPUS:-1}
(( CPUS > $(nproc) )) && CPUS=$(nproc)
export SLURM_SUBMIT_DIR=$PWD SLURM_CPUS_PER_TASK=$CPUS SLURM_JOB_ID=local
mkdir -p logs

FAILED=()
for TASK in $TASK_LIST; do
    if [[ $TASK == none ]]; then
        NAME=$JOB LOG=logs/${JOB}_local.log
        unset SLURM_ARRAY_TASK_ID
    else
        NAME="$JOB task $TASK" LOG=logs/${JOB}_local_${TASK}.log
        export SLURM_ARRAY_TASK_ID=$TASK
    fi
    echo "== $NAME -> $LOG"
    bash "$FILE" "$@" 2>&1 | tee "$LOG"
    rc=${PIPESTATUS[0]}
    (( rc == 0 )) || { echo "[FAIL] $NAME: exit $rc, see $LOG" >&2; FAILED+=("$NAME"); }
done

(( ${#FAILED[@]} == 0 )) || { printf '[FAIL] %s\n' "${FAILED[@]}" >&2; exit 1; }
echo "== $JOB: done"
