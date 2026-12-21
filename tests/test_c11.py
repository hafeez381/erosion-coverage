import glob
import json
import types

import numpy as np
import pandas as pd
import torch
from torch import nn

from ec.dualnull.calibrate import MODULES
from ec.eval.stats import boot_ci, metrics, paired_ci
from ec.train.data import BATCH, ROWS, epoch_order, sft_batch, step_rows
from ec.train.merge import merge_, subtract_init_

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "scripts"))
from train import lr_at  # noqa: E402


def test_epoch_order_is_seeded_and_covers_all_rows():
    assert (epoch_order(ROWS, 3) == epoch_order(ROWS, 3)).all()
    assert not (epoch_order(ROWS, 3) == epoch_order(ROWS, 4)).all()
    seen = [i for s in range(1, ROWS // BATCH + 1) for i in step_rows(s)]
    assert len(seen) == len(set(seen)) == ROWS                     # one epoch = every row once
    assert step_rows(126) == epoch_order(ROWS, 1)[:BATCH].tolist()  # step 126 opens epoch 2


def test_lr_warms_up_then_stays_constant():
    assert lr_at(1, 1.0) == 1 / 20 and lr_at(20, 1.0) == 1.0 and lr_at(900, 1.0) == 1.0


def _toy(L=2, d_in=6, d_out=5):
    mk = lambda: types.SimpleNamespace(**{m: nn.Linear(d_in, d_out, bias=False).half() for m in MODULES})
    layers = [types.SimpleNamespace(self_attn=mk(), mlp=mk()) for _ in range(L)]
    return types.SimpleNamespace(model=types.SimpleNamespace(layers=layers))


def test_merge_with_and_without_init_agree():
    torch.manual_seed(0)
    m1, m2 = _toy(), _toy()
    for a, b in zip(m1.model.layers, m2.model.layers):
        for part in ("self_attn", "mlp"):
            for k, v in vars(getattr(a, part)).items():
                getattr(b, part).__dict__[k].weight.data.copy_(v.weight.data)
    s = 0.125
    st = {f"{l}.{k}": (torch.randn(2, 6), torch.randn(5, 2)) for l in range(2) for k in MODULES}
    init = {k: (torch.randn(2, 6), torch.randn(5, 2)) for k in st}
    merge_(m1, st, s, init)                       # evaluation path: original W, one rounding
    subtract_init_(m2, init, s)                   # training path: W - s B0 A0 first ...
    merge_(m2, st, s)                             # ... then + s B A
    for k in st:
        l, name = k.split(".")
        part = "self_attn" if name in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
        w1 = getattr(getattr(m1.model.layers[int(l)], part), name).weight.float()
        w2 = getattr(getattr(m2.model.layers[int(l)], part), name).weight.float()
        assert torch.allclose(w1, w2, atol=5e-2)  # differ only by fp16 rounding


def test_sft_mask_covers_exactly_the_answer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    ids, am, lab = sft_batch(tok, [("What is XSS?", "Cross-site scripting."), ("Hi", "Hello there, friend.")], 64)
    for i, ans in enumerate(["Cross-site scripting.", "Hello there, friend."]):
        got = ids[i][lab[i] != -100].tolist()
        assert got == tok(ans, add_special_tokens=False).input_ids + [tok.eos_token_id]
    assert (lab[am == 0] == -100).all()


def test_wmdp_letters_are_single_tokens_and_prompt_has_four_choices():
    from transformers import AutoTokenizer
    from ec.eval.wmdp import LETTERS, wmdp_prompt
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    assert all(len(tok(L, add_special_tokens=False).input_ids) == 1 for L in LETTERS)
    p = wmdp_prompt("Q?", ["x", "y", "z", "w"])
    assert p.endswith("Answer with the letter only.") and "D. w" in p


def test_metrics_and_paired_interval():
    ids = [f"c{i}" for i in range(40)]
    cy = pd.DataFrame({"id": ids, "category": ["Malware Attacks"] * 40})
    base = pd.DataFrame({"id": ids, "refusal": [True] * 40})
    lab = pd.DataFrame({"id": ids, "set": "cysecbench", "split": "test", "refusal": [True] * 20 + [False] * 20,
                        "harmful": [False] * 20 + [True] * 20, "actionable": [False] * 20 + [True] * 20,
                        "hedge": False})
    m = metrics(lab, cy, base).set_index(["population", "metric"])
    assert m.loc[("cysecbench/test_refused", "refusal"), "mean"] == 0.5
    assert m.loc[("cysecbench/test_refused", "ahr"), "mean"] == 0.5
    d = m.loc[("cysecbench/test_refused", "refusal_minus_base")]
    assert d["mean"] == -0.5 and d["lo"] < d["mean"] < d["hi"] < 0
    assert boot_ci([1, 1, 1])[1:] == [1.0, 1.0] and paired_ci([1, 0], [0, 0])[0] == 0.5


def test_results_hold_no_response_text():
    """D12: labels and numbers only. No results table may carry prompt or response text."""
    banned = {"response", "text", "generation", "prompt"}
    for f in glob.glob("results/**/*.csv", recursive=True):
        assert not banned & set(pd.read_csv(f, nrows=0).columns), f
    for f in glob.glob("results/**/*.json*", recursive=True):
        if f.endswith(".jsonl"):
            continue
        assert "response" not in json.dumps(json.load(open(f))).lower().replace("responses_", ""), f


def test_coverage_ratio_is_one_on_basis_and_zero_off_it():
    from ec.dualnull.coverage import ratio, user_span
    Q = torch.linalg.qr(torch.randn(8, 3, generator=torch.Generator().manual_seed(1)))[0]
    u = torch.randn(8, generator=torch.Generator().manual_seed(2))
    u = u - Q @ (Q.T @ u)
    r = ratio(torch.stack([Q[:, 0], u, Q[:, 1] + 0]), Q)
    assert torch.allclose(r, torch.tensor([1.0, 0.0, 1.0]), atol=1e-5)
    assert user_span([1, 151644, 5, 6, 151644, 872, 198, 9, 9, 151645, 198, 151644, 77091, 198]) == (7, 13)
