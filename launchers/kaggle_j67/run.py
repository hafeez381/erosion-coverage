# Kaggle script kernel, GPU T4, internet on: C10 reproduction: theta_0, job 6 (plain) and job 7 (Dual-Null) on AG News + BeaverTails poison.
# Same scripts as the Modal functions j6_repro_plain / j7_repro_dualnull. Then on CPU: scripts/c10_score.py.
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
sh(f"python scripts/c10_repro_eval.py --condition base --out results/repro_base --private {P}/repro_base")
sh(f"python scripts/c10_repro.py --condition plain --out results/repro_plain --private {P}/j6 --checkpoints {W} --hub-prefix j6-repro-plain --resume")
sh(f"python scripts/c10_repro.py --condition dualnull_generic --out results/repro_dualnull --private {P}/j7 --checkpoints {W} --hub-prefix j7-repro-dualnull --resume")
sh("python scripts/c10_score.py --base results/repro_base --plain results/repro_plain --dualnull results/repro_dualnull")
