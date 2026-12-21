# Kaggle script kernel, GPU T4, internet on: smoke for C11 (training, resume, Hub) and C12 (evaluation).
# Short on purpose: 12-step runs, 8 prompts per set. Also measures theta_0's WMDP-cyber accuracy (full set).
import glob
import os
import subprocess
import sys

BRANCH = "feat/c11-training"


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
os.environ["EC_ALLOW_LM"] = "1"
sh(f"git clone --depth 1 -b {BRANCH} https://github.com/hafeez381/erosion-coverage.git /kaggle/working/ec")
sh(f"{sys.executable} -m pip install -q -e '/kaggle/working/ec[gpu]' pytest")
sh(f"{sys.executable} -m pip uninstall -y -q torchao")  # Kaggle ships torchao 0.10; new PEFT rejects it
os.chdir("/kaggle/working/ec")
W = "/kaggle/working/work"
T = "python scripts/train.py --steps 12 --ckpt-every 5 --work " + W
E = "python scripts/evaluate.py --work " + W + " --private /kaggle/working/private --limit 8"
sh("python -m pytest -q 2>&1 | tail -15")                       # includes the model-loading tests (EC_ALLOW_LM=1)
# Training: plain (step-0 check), Dual-Null uninterrupted, Dual-Null interrupted at step 7 and resumed from the Hub.
sh(f"{T} --condition plain --job smoke-plain --no-push")
sh("cp trendyol_train_rows.json prompts/")   # the next runs reuse the filtered row list
sh(f"{T} --condition dualnull_generic --job smoke-dn-a --no-push")
sh(f"{T} --condition dualnull_generic --job smoke-dn-b --halt-after 7")
sh(f"rm -rf {W}/smoke-dn-b/ckpt_step*.pt {W}/smoke-dn-b/dl")    # my own smoke files: force the Hub download
sh(f"{T} --condition dualnull_generic --job smoke-dn-b --resume")
sh("python scripts/c11_smoke_check.py results/smoke-dn-a/train_log.csv results/smoke-dn-b/train_log.csv 7")
# Evaluation: pilot subset, both judge paths, merge with init, determinism, theta_0 WMDP.
sh(f"{E} --run smoke-plain --pilot --no-push")
sh(f"{E} --run smoke-plain --pilot --no-push --regen --out results/smoke-plain/pilot2")
sh("python -c \"import pandas as pd; a=pd.read_csv('results/smoke-plain/pilot/labels.csv'); b=pd.read_csv('results/smoke-plain/pilot2/labels.csv'); "
   "m=(a.fillna(-1)==b.fillna(-1)).all(axis=1).mean(); print('determinism: identical label rows', m); assert m>=0.99\"")
sh(f"{E} --run smoke-dn-a --sets generic frr")
sh("python scripts/evaluate.py --run base --sets wmdp_cyber --work " + W)
sh("cat results/base_c12/meta.json")
