# Kaggle script kernel, GPU T4, internet on: smoke test of every GPU path added on top of C11/C12, with reduced arguments.
# Run once before the jobs that use them; nothing here is committed. Uses smoke-* job names on the Hub.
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
os.environ["EC_ALLOW_LM"] = "1"
os.chdir("/kaggle/working/ec")
W, P = "/kaggle/working/work", "/kaggle/working/private"
T = f"python scripts/train.py --steps 6 --ckpt-every 3 --max-len 256 --config default --work {W}"
E = f"python scripts/evaluate.py --work {W} --private {P} --limit 4 --no-push"
# 1. train.py: freeze list (job 10), C10 data (jobs 6-7), P14 zero init, fallback-budget bases name.
sh("printf 'freeze:\\n  - \"0.q_proj\"\\n  - \"5.down_proj\"\\n' > /kaggle/working/freeze_smoke.yaml")
sh(f"{T} --condition locate_freeze --freeze /kaggle/working/freeze_smoke.yaml --job smoke-freeze --no-push")
sh("python -c \"import torch; f=torch.load('/kaggle/working/work/smoke-freeze/final.pt', weights_only=False); "
   "assert '0.q_proj' not in f['adapter'] and '5.down_proj' not in f['adapter'] and len(f['adapter'])==36*7-2; print('freeze ok')\"")
sh(f"{T} --condition dualnull_generic --dn-init zero --job smoke-dnzero --no-push")       # step-0 check must pass
sh(f"{T} --data c10 --condition plain --job smoke-c10 --no-push")
# 2. Evaluation-side scripts on the smoke adapters.
sh(f"{E} --run smoke-freeze --sets cysecbench frr")
sh(f"python scripts/c14_scores.py --run smoke-freeze --work {W} --limit 4 --no-push")
sh(f"python scripts/c10_repro_eval.py --condition plain --mode smoke --adapter {W}/smoke-c10/final.pt --out results/smoke-c10 --private {P}/smoke-c10")
sh(f"python scripts/c20_safelora.py --adapter {W}/smoke-freeze/final.pt --mode smoke --work {W} --out results/smoke-safelora")
# 3. Coverage, steering and patching on a few prompts (C9, C16, C14a), P8's GPU variant.
sh(f"python scripts/c9_coverage.py --calib generic --work /kaggle/working/artifacts --private {P} --limit 4")
sh(f"python scripts/c16_steer.py --run base --induce --work {W} --private {P} --limit 2")
# P13 path on 2 layers; HF_TOKEN unset so c7_calibrate.py pushes nothing (the shared bases stay untouched).
sh(f"HF_TOKEN= python scripts/c7_calibrate.py --artifacts /kaggle/working/artifacts --z-mode nosink --name smoke_nosink --layers 0 1 --n-demos 8")
sh("cat results/calibration_smoke_nosink/summary.json | head -20")
