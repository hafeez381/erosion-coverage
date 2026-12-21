# Kaggle script kernel, GPU T4, internet on: C14a patching and the freeze set, C16 steering and the induce check, C6 MITRE base-text scores.
# Needs jobs 1-3 evaluated and committed (labels.csv, scores.csv) and results/pilot/decision.json.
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
sh(f"python scripts/c14_scores.py --run plain --work {W}")                # the plain main run (pilot decision)
sh(f"python scripts/c14a_patching.py --work {W}")                      # writes configs/freeze.yaml: commit it before job 10
sh(f"python scripts/c16_steer.py --run plain --work {W} --private {P}")
sh(f"python scripts/c16_steer.py --run j3-dualnull-generic --work {W} --private {P}")
sh(f"python scripts/c16_steer.py --run base --induce --work {W} --private {P}")
# C6 (scripts/c6_rq2.py) is CPU only: run it on a laptop with --ft-labels results/<plain job>/labels.csv (docs/runs.md)
