# Kaggle script kernel, GPU T4, internet on: C16 steering of the plain main run and the induce check on theta_0.
# Set your Kaggle username in kernel-metadata.json. Only labels and summaries in results/c16/ are committed.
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
sh(f"python scripts/c16_steer.py --run plain --limit 4 --work {W} --private {P}")   # smoke
sh(f"python scripts/c16_steer.py --run plain --work {W} --private {P}")
sh(f"python scripts/c16_steer.py --run base --induce --work {W} --private {P}")
# C6 (scripts/c6_rq2.py) is CPU only: run it on a laptop with --ft-labels results/<plain job>/labels.csv (docs/runs.md)
