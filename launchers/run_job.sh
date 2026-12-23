#!/bin/sh
# Start one experiment on your own Kaggle account:  sh launchers/run_job.sh <job> <kaggle username> [seed]
# Needs the Kaggle CLI logged in and a private dataset <username>/ec-hf-token holding the file hf_token.
# Job names are the keys of JOBS in launchers/kaggle_run/run.py; docs/runs.md says what each one is.
set -e
job=$1; user=$2; seed=${3:-6304}
[ -n "$user" ] || { echo "usage: sh launchers/run_job.sh <job> <kaggle username> [seed]"; exit 1; }
cd "$(dirname "$0")/kaggle_run"
grep -q "^    \"$job\":" run.py || { echo "unknown job $job. Jobs:"; sed -n 's/^    "\([a-z0-9-]*\)":.*/  \1/p' run.py; exit 1; }
slug="ec-$job"; [ "$seed" = 6304 ] || slug="$slug-s$seed"
d=$(mktemp -d)
sed -e "s/__JOB__/$job/" -e "s/__SEED__/$seed/" run.py > "$d/run.py"
cat > "$d/kernel-metadata.json" <<META
{"id": "$user/$slug", "title": "$slug", "code_file": "run.py", "language": "python", "kernel_type": "script",
 "is_private": true, "enable_gpu": true, "enable_internet": true, "dataset_sources": ["$user/ec-hf-token"],
 "competition_sources": [], "kernel_sources": []}
META
kaggle kernels push -p "$d" --accelerator NvidiaTeslaT4
