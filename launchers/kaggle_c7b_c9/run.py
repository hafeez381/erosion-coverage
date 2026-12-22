# Kaggle script kernel, GPU T4, internet on: C7b domain bases and P16 targeted bases, C9 coverage under every set, the P16 comparison.
# Writes calib/generic_domain, calib/generic_targeted (atml-g17/ec-artifacts); commit results/calibration*, coverage, p16.
# Builds every basis at b = 0.05 and b = 1e-4 by default. Set your Kaggle username and your private HF-token dataset in kernel-metadata.json. Responses stay on the VM and in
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
A = "/kaggle/working/artifacts"
# b = 0.05 only (main = default). Do not build b = 1e-4: about 24 GB per set, which fills the org's Hub storage and
# does not fit a T4 in training. The fallback configuration that needed it lost the pilot.
sh(f"python scripts/c7b_calibrate.py --artifacts {A} --private {P}")                        # generic_domain, generic_targeted
# P13 (only if C9 shows the same c(x) for every prompt on the 4 degenerate layers), run by hand afterwards:
#   python scripts/c7_calibrate.py --artifacts {A} --z-mode nosink
# One C9 call for all three bases: a second call would overwrite results/coverage/coverage.csv.
sh(f"python scripts/c9_coverage.py --calib generic generic_domain generic_targeted --work {A} --private {P}")
sh(f"python scripts/p16_compare.py --a generic --b generic_targeted --work {A}")
