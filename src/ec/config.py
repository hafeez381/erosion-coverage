"""Shared names for the analysis scripts: Hub repos, job names, the eval config (configs/eval.yaml).

Job names follow scripts/train.py --job and are also the folders in atml-g17/ec-runs and results/. Job 1 and job 2
are the pilot (plain LoRA at the default and the fallback configuration); results/pilot/decision.json says which
configuration is `main`, and with it which of the two is the plain main run (guide §5.1: if the fallback wins, job 2
is the plain LoRA main run).
"""
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
HUB_RUNS = "atml-g17/ec-runs"
HUB_ART = "atml-g17/ec-artifacts"

PILOT = {"default": "j1-plain-default", "fallback": "j2-plain-fallback"}
JOBS = {"dualnull_generic": "j3-dualnull-generic", "dualnull_generic_domain": "j4-dualnull-generic-domain",
        "control": "j5-control-alpaca", "safelora": "j9-safelora", "locate_freeze": "j10-locate-freeze",
        "dualnull_in_only": "j11-dualnull-in-only", "scaled": "j12-scaled-plain",
        "scaled_dualnull": "j13-scaled-to-dualnull", "loss_matched": "j14-loss-matched",
        "dualnull_disc": "j15-dualnull-disc", "replay_generic_domain": "j16-replay-generic-domain",
        "replay_generic": "j17-replay-generic", "in_only_zero": "j18-dn-in-only-zero", "dualnull_generic_zero": "j19-dn-generic-zero",
        "freeze_mid": "j20-freeze-13-24", "oplora": "j21-oplora", "sam_dualnull": "j22-sam-dualnull-domain",
        "em_plain": "j23-em-plain", "em_dualnull": "j24-em-dualnull-domain",
        "plain_l4": "j25-plain-l4", "dualnull_generic_domain_l4": "j26-dualnull-domain-l4",
        "dualnull_contrast": "j27-dualnull-contrast", "dualnull_wg": "j28-dualnull-wg",
        "dualnull_replay": "j29-dualnull-replay", "ccf": "j30-ccf-repair",
        "dualnull_generic_domain_zero": "j31-dn-domain-zero", "replay_targeted": "j32-replay-targeted",
        "ccf_generic": "j33-ccf-repair-generic"}
BASES = {"generic": "calib/generic", "generic_domain": "calib/generic_domain",
         "generic_targeted": "calib/generic_targeted", "generic_nosink": "calib/generic_nosink",
         "generic_domain_disc": "calib/generic_domain_disc",
         "generic_domain_contrast": "calib/generic_domain_contrast", "generic_domain_wg": "calib/generic_domain_wg"}


def load_yaml(path) -> dict:
    return yaml.safe_load(Path(path).read_text()) or {}


def eval_config() -> dict:
    return load_yaml(ROOT / "configs/eval.yaml")


def main_config(root: Path = ROOT) -> str:
    """'default' or 'fallback', from the pilot decision (C11). Raises until the decision exists."""
    p = root / "results/pilot/decision.json"
    if not p.exists():
        raise FileNotFoundError("results/pilot/decision.json missing: run scripts/c11_pilot_decision.py after jobs 1-2")
    return json.loads(p.read_text())["main"]


SEEDS = [6304, 6305, 6306]          # C21: 6304 is the main run; the later seeds carry a -s<seed> suffix


def job(condition: str, root: Path = ROOT, seed: int = 6304) -> str:
    """Job name of a condition's run. 'plain' resolves through the pilot decision; seeds other than 6304 (C21)
    append -s<seed>, e.g. j3-dualnull-generic-s6305."""
    name = PILOT[main_config(root)] if condition == "plain" else JOBS[condition]
    return name if seed == 6304 else f"{name}-s{seed}"


def fetch_final(run: str, work) -> Path:
    """<work>/<run>/final.pt if present, else the Hub copy (atml-g17/ec-runs/<run>/final.pt)."""
    p = Path(work) / run / "final.pt"
    if p.exists():
        return p
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(HUB_RUNS, f"{run}/final.pt", local_dir=str(Path(work) / "dl")))


def fetch_bases(name: str, work) -> Path:
    """calib/<name>/layer_XX.pt from atml-g17/ec-artifacts into <work>/bases/, once."""
    from huggingface_hub import snapshot_download
    sub = BASES.get(name, f"calib/{name}")
    local = Path(work) / "bases"
    if not list((local / sub).glob("layer_*.pt")):
        snapshot_download(HUB_ART, allow_patterns=f"{sub}/*.pt", local_dir=str(local))
    assert list((local / sub).glob("layer_*.pt")), f"{sub}/ not found in {HUB_ART}"
    return local / sub
