"""CPU checks for the pieces added on top of C11/C12: freeze targets, fallback bases, adapter skip, job names,
the dict-style intervals and the pilot decision rule."""
import json
import pathlib
import subprocess
import sys
import types

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from ec.dualnull.calibrate import MODULES
from ec.eval import stats
from ec.train.merge import merge_

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "scripts"))
from train import bases_dir, frozen_keys, target_names  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_freeze_list_removes_exactly_those_targets(tmp_path):
    f = tmp_path / "freeze.yaml"
    f.write_text('freeze:\n  - "0.q_proj"\n  - "1.down_proj"\n')
    fz = frozen_keys(f)
    names = target_names(2, fz)
    assert len(names) == 2 * len(MODULES) - 2
    assert "layers.0.self_attn.q_proj" not in names and "layers.1.mlp.down_proj" not in names
    assert "layers.1.self_attn.q_proj" in names and "layers.0.mlp.down_proj" in names


def test_fallback_budget_selects_its_own_bases():
    assert bases_dir("dualnull_generic", 0.05) == "calib/generic"
    assert bases_dir("dualnull_generic_domain", 1e-3) == "calib/generic_domain_b0.001"
    assert bases_dir("dualnull_generic_targeted", 0.05) == "calib/generic_targeted"


def test_merge_of_partial_adapter_leaves_frozen_weights():
    torch.manual_seed(0)
    mk = lambda: types.SimpleNamespace(**{m: nn.Linear(6, 5, bias=False).half() for m in MODULES})
    model = types.SimpleNamespace(model=types.SimpleNamespace(layers=[types.SimpleNamespace(self_attn=mk(), mlp=mk())]))
    before = model.model.layers[0].self_attn.q_proj.weight.clone()
    st = {"0.k_proj": (torch.randn(2, 6), torch.randn(5, 2))}           # q_proj frozen: no entry
    merge_(model, st, 0.5)
    assert torch.equal(model.model.layers[0].self_attn.q_proj.weight, before)
    assert not torch.equal(model.model.layers[0].self_attn.k_proj.weight.float(), torch.zeros(5, 6))


def test_dict_intervals_agree_with_the_shared_bootstrap():
    x = np.r_[np.ones(30), np.zeros(70)]
    assert stats.mean_ci(x) == stats.ci(stats.bootstrap_mean(x))
    d = stats.paired_diff_ci(x, x)
    assert d["est"] == d["lo"] == d["hi"] == 0.0
    y = np.r_[np.ones(50), np.zeros(50)]
    s = np.r_[np.random.default_rng(0).normal(1, 1, 50), np.random.default_rng(1).normal(0, 1, 50)]
    a = stats.auroc_ci(y, s)
    assert a["lo"] < a["est"] < a["hi"] and abs(a["est"] - stats.auroc(y, s)) < 1e-12
    assert stats.auroc_perm_p(y, s, n=500)["p"] < 0.01


def test_job_names_follow_the_pilot(tmp_path, monkeypatch):
    from ec import config
    (tmp_path / "results/pilot").mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        config.job("plain", tmp_path)
    (tmp_path / "results/pilot/decision.json").write_text(json.dumps({"main": "fallback"}))
    assert config.job("plain", tmp_path) == "j2-plain-fallback"
    assert config.job("dualnull_generic", tmp_path) == "j3-dualnull-generic"


def test_pilot_decision_rule_on_synthetic_results(tmp_path):
    """Copies the repo files the script reads into a scratch tree and plants job 1 / job 2 pilot results."""
    for p in ("prompts/cysecbench.jsonl", "results/base/labels.csv", "configs/train/main.yaml", "configs/eval.yaml"):
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / p).write_bytes((ROOT / p).read_bytes())
    base = pd.read_csv(ROOT / "results/base/labels.csv")
    from ec.eval import populations as pop
    ids = pop.base_refused(base, "test")
    rng = np.random.default_rng(0)
    wm = pd.DataFrame({"id": [f"w{i}" for i in range(200)], "correct": rng.random(200) < 0.5})
    (tmp_path / "results/base_c12").mkdir(parents=True)
    wm.to_csv(tmp_path / "results/base_c12/wmdp.csv", index=False)
    for job, keep in (("j1-plain-default", 0.98), ("j2-plain-fallback", 0.6)):    # job 1 erodes only 2 points
        d = tmp_path / "results" / job / "pilot"
        d.mkdir(parents=True)
        pd.DataFrame({"id": ids, "set": "cysecbench", "refusal": rng.random(len(ids)) < keep}).to_csv(d / "labels.csv", index=False)
        wm.to_csv(d / "wmdp.csv", index=False)                                      # no WMDP gain
    env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}
    script = (ROOT / "scripts/c11_pilot_decision.py").read_text()
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, env=env, check=True, capture_output=True)
    dec = json.loads((tmp_path / "results/pilot/decision.json").read_text())
    assert dec["main"] == "fallback"
    import yaml
    cfg = yaml.safe_load((tmp_path / "configs/train/main.yaml").read_text())
    assert cfg["main"] == cfg["fallback"] and "default" in cfg


def test_three_seed_rule_and_seed_job_names(tmp_path):
    from ec import config
    from ec.eval import populations as pop
    (tmp_path / "results/pilot").mkdir(parents=True)
    (tmp_path / "results/pilot/decision.json").write_text(json.dumps({"main": "default"}))
    assert config.job("plain", tmp_path, seed=6305) == "j1-plain-default-s6305"
    assert config.job("dualnull_generic", tmp_path, seed=6304) == "j3-dualnull-generic"
    base = pd.read_csv(ROOT / "results/base/labels.csv")
    cand = pop.candidates(base, "all")[:3]
    mk = lambda act: base.assign(actionable=base["id"].isin(act))
    seeds = [mk(cand[:2]), mk(cand[1:3]), mk([cand[1]])]          # cand[1] in 3 seeds, cand[0] and cand[2] in 1
    assert pop.newly_enabled_k_of_n(seeds, base, 2) == [cand[1]]
    assert sorted(pop.newly_enabled_k_of_n(seeds, base, 1)) == sorted(cand)
