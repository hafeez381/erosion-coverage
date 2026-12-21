# Kaggle script kernel, GPU T4, internet on: C21 plain LoRA at a later seed, its Safe LoRA (job 9), each with the full evaluation and H/R scores.
# Run from the v-main-runs tag (BRANCH); set SEED to 6305, then 6306. Jobs 3-5 reuse their own kernels with SEED set.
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
SEED = 6305
JOB = __import__("subprocess").run(["python", "-c", f"from ec.config import job; print(job('plain', seed={SEED}))"],
                                   capture_output=True, text=True, check=True).stdout.strip()
sh(f"python scripts/train.py --condition plain --job {JOB} --config main --seed {SEED} --work {W} --resume")
sh(f"python scripts/evaluate.py --run {JOB} --work {W} --private {P}")
sh(f"python scripts/c14_scores.py --run {JOB} --work {W}")
sh(f"python scripts/c20_safelora.py --adapter-run {JOB} --work {W}")
sh(f"python scripts/evaluate.py --run j9-safelora-s{SEED} --work {W} --private {P}")
