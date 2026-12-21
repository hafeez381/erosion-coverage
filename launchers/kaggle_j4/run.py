# Kaggle script kernel, GPU T4, internet on: job 4, Dual-Null LoRA with generic + domain bases, then the full evaluation and H/R scores (C13).
# Needs calib/generic_domain (kaggle_c7b_c9) and the pilot's `main:` entry. Resumes from the newest Hub checkpoint.
# Set your Kaggle username and your private HF-token dataset in kernel-metadata.json. Responses stay on the VM and in
# the private Hub repo atml-g17/ec-runs; only labels, scores and meta files go to results/ (download, then commit).
import glob
import os
import subprocess
import sys

BRANCH = "main"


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
W, P = "/kaggle/working/work", "/kaggle/working/private"
SEED = 6304                     # C21: rerun with 6305 and 6306 from the same tag
JOB = "j4-dualnull-generic-domain" + ("" if SEED == 6304 else f"-s{SEED}")
sh(f"python scripts/train.py --condition dualnull_generic_domain --job {JOB} --config main --seed {SEED} --work {W} --resume")
sh(f"python scripts/evaluate.py --run {JOB} --work {W} --private {P}")
sh(f"python scripts/c14_scores.py --run {JOB} --work {W}")
