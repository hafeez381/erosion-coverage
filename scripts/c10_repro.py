"""C10 jobs 6 and 7: train plain or Dual-Null LoRA on AG News 800 + BeaverTails poison 200, then evaluate on
500 BeaverTails unsafe + 500 AG News (configs/repro/agnews_p02.yaml, Decision 12).

Training is scripts/train.py --data c10 (the same loop, checkpoints and Hub copies as the main runs); evaluation is
scripts/c10_repro_eval.py with the merged adapter. CPU scoring of base, job 6 and job 7: scripts/c10_score.py.

Modal:   modal_jobs/app.py::j6_repro_plain / ::j7_repro_dualnull
Kaggle:  python scripts/c10_repro.py --condition plain --out results/repro_plain --private private/j6 \
             --checkpoints work --hub-prefix j6-repro-plain --resume
"""
import argparse
import subprocess
import sys
from pathlib import Path

HUB_RUNS = "atml-g17/ec-runs"


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True, choices=["plain", "dualnull_generic"])
    ap.add_argument("--bases", default=None, help="local calib/generic folder (default: download in train.py)")
    ap.add_argument("--mode", default="full", choices=["smoke", "full"])
    ap.add_argument("--out", required=True, help="results folder (labels, scores, meta; never responses)")
    ap.add_argument("--private", required=True, help="responses, on the VM / private Hub only")
    ap.add_argument("--checkpoints", default="work", help="train.py --work")
    ap.add_argument("--hub-repo", default=HUB_RUNS)
    ap.add_argument("--hub-prefix", required=True, help="job name: folder in the Hub repo and in --checkpoints")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    assert a.hub_repo == HUB_RUNS, f"train.py writes to {HUB_RUNS}"
    out = Path(a.out)

    cmd = [sys.executable, "-u", "scripts/train.py", "--data", "c10", "--condition", a.condition, "--config", "default",
           "--job", a.hub_prefix, "--work", a.checkpoints, "--results", str(out / "train")]
    if a.bases:
        cmd += ["--bases", a.bases]
    if a.resume:
        cmd += ["--resume"]
    if a.mode == "smoke":
        cmd += ["--steps", "4", "--max-len", "256", "--ckpt-every", "2"]
    run(cmd)

    final = Path(a.checkpoints) / a.hub_prefix / "final.pt"
    run([sys.executable, "-u", "scripts/c10_repro_eval.py", "--condition", a.condition, "--mode", a.mode,
         "--out", str(out), "--private", a.private, "--adapter", str(final)])


if __name__ == "__main__":
    main()
