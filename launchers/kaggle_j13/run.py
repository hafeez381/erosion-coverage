# Kaggle script kernel, GPU T4, internet on: job 13 (P22), job 1's adapter scaled to Dual-Null's norm, then the full
# evaluation and H/R scores. Needs job 1's and job 3's final.pt on the Hub. Set your username in kernel-metadata.json.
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
sh(f"python scripts/p21_scaled.py --match dualnull_generic --work {W}")
sh(f"python scripts/evaluate.py --run j13-scaled-to-dualnull --work {W} --private {P}")
sh(f"python scripts/c14_scores.py --run j13-scaled-to-dualnull --work {W} --no-push")
