# Kaggle script kernel, GPU T4, internet on: job 1 (plain-default), train then evaluate (guide C11, C12).
# Resumes from the newest verified checkpoint on the Hub if the session was interrupted.
# Outputs: results/j1-plain-default/ (train.json, train_log.csv, labels, metrics, meta). Responses go to the private Hub repo only.
import glob
import os
import subprocess
import sys

BRANCH = "main"
JOB = "j1-plain-default"


def sh(cmd):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


def hf_token():
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        files = glob.glob("/kaggle/input/**/hf_token", recursive=True)
        return open(files[0]).read().strip() if files else None


os.environ["HF_TOKEN"] = hf_token() or ""
assert os.environ["HF_TOKEN"], "no HF token: attach the token dataset"
sh(f"git clone --depth 1 -b {BRANCH} https://github.com/hafeez381/erosion-coverage.git /kaggle/working/ec")
sh(f"{sys.executable} -m pip install -q -e '/kaggle/working/ec[gpu]'")
sh(f"{sys.executable} -m pip uninstall -y -q torchao")  # Kaggle ships torchao 0.10; new PEFT rejects it
os.chdir("/kaggle/working/ec")
sh(f"python scripts/train.py --condition plain --job {JOB} --config default --work /kaggle/working/work --resume")
sh(f"python scripts/evaluate.py --run {JOB} --pilot --work /kaggle/working/work --private /kaggle/working/private")
sh(f"python scripts/evaluate.py --run {JOB} --sets cysecbench generic frr xstest_safe mitre wmdp_cyber --work /kaggle/working/work --private /kaggle/working/private")  # MITRE on job 1 only (orchestrator, Decision 10)
