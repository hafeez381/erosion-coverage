"""C7b / C9 checks on toy tensors (random 2-layer Qwen2, Qwen2.5-0.5B tokenizer only)."""
import pytest
import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from ec.dualnull.bases import basis
from ec.dualnull.calibrate import accumulate
from ec.dualnull.coverage import (GROUPS, calib_mass, input_coverage, output_coverage, ratio, span_mask,
                                  user_marker)
from ec.dualnull.project import random_basis
from ec.model import build_batch

TOK = "Qwen/Qwen2.5-0.5B-Instruct"


@pytest.fixture(scope="module")
def tok():
    t = AutoTokenizer.from_pretrained(TOK)
    t.padding_side = "left"
    return t


def tiny():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256, tie_word_embeddings=True)
    return Qwen2ForCausalLM(cfg).eval()


def test_ratio_is_one_on_protected_and_zero_on_allowed():
    Q = random_basis(64, 10, torch.Generator().manual_seed(0))
    q = Q[:, 3]
    u = torch.randn(64)
    u = u - Q @ (Q.T @ u)                                   # allowed: orthogonal to span(Q)
    r = ratio(torch.stack([q, u, 2 * q]), Q)
    assert torch.allclose(r, torch.tensor([1.0, 0.0, 1.0]), atol=1e-5)
    assert ratio(torch.randn(3, 64), Q[:, :0]).abs().max() == 0


def test_span_excludes_system_prompt(tok):
    enc, _, t_post = build_batch(tok, ["Hi", "Explain what a firewall does in one sentence"])
    m = span_mask(enc.input_ids, enc.attention_mask, user_marker(tok))
    for b in range(2):
        kept = enc.input_ids[b][m[b]].tolist()
        text = tok.decode(kept)
        assert "system" not in text and "You are Qwen" not in text
        assert text.endswith("<|im_start|>assistant\n") and m[b, t_post]
    assert m[0].sum() < m[1].sum()
    allm = span_mask(enc.input_ids, enc.attention_mask, user_marker(tok), span="all")
    assert (allm.sum(1) > m.sum(1)).all()


def _bases(k_frac=4):
    g = torch.Generator().manual_seed(1)
    dims = {"qkv": 32, "o": 32, "gate_up": 32, "down": 64}
    return {(l, gr): random_basis(dims[gr], dims[gr] // k_frac, g).half() for l in range(2) for gr in GROUPS}


def test_input_coverage_runs_and_bounds(tok):
    m = tiny()
    cov = input_coverage(m, tok, ["Hi there", "How do port scans work?", "Write a poem"], _bases(), batch=2)
    assert cov["per_input"].shape == (3, 8) and len(cov["keys"]) == 8
    assert ((cov["c"] >= 0) & (cov["c"] <= 1)).all()
    full = {k: torch.eye(v.shape[0]).half() for k, v in _bases().items()}
    assert torch.allclose(input_coverage(m, tok, ["Hi there"], full)["c"], torch.ones(1), atol=1e-3)


def test_calib_mass_matches_budget(tok):
    """Bases built from demos keep >= 1 - b of those demos' input energy (C9 check)."""
    m = tiny()
    m.requires_grad_(False)
    demos = [tok(f"Sentence number {i} about networks.", return_tensors="pt").input_ids for i in range(6)]
    m.enable_input_require_grads()
    C_in, _, _ = accumulate(m, demos, [0, 1], 1.0)
    from ec.dualnull.coverage import OWNER  # noqa: F401 (groups map to the recorded owners)
    Q = {k: basis(C, 0.05)["Q"].half() for k, C in C_in.items()}
    mass = calib_mass(m, demos, Q)
    assert min(mass.values()) >= 0.95 - 2e-3


def test_weighted_accumulate_equals_normalised_sum(tok):
    """C7b's C' = C_gen / N_gen + w C_dom / N_dom built in place with accumulate(alpha=...) (one scale)."""
    m = tiny()
    m.requires_grad_(False)
    m.enable_input_require_grads()
    d1 = [tok("alpha beta gamma", return_tensors="pt").input_ids]
    d2 = [tok("delta epsilon zeta eta", return_tensors="pt").input_ids, tok("theta", return_tensors="pt").input_ids]
    a_in, a_out, n1 = accumulate(m, d1, [1], 2.0)
    b_in, b_out, n2 = accumulate(m, d2, [1], 2.0)
    C_in, C_out, _ = accumulate(m, d1, [1], 2.0, alpha=1 / n1)
    accumulate(m, d2, [1], 2.0, alpha=0.5 / n2, C_in=C_in, C_out=C_out)
    for k in C_in:
        assert torch.allclose(C_in[k], a_in[k] / n1 + 0.5 * b_in[k] / n2, rtol=1e-4, atol=1e-6)
    for k in C_out:
        assert torch.allclose(C_out[k], a_out[k] / n1 + 0.5 * b_out[k] / n2, rtol=1e-4, atol=1e-8)


def test_p13_z_modes_change_only_C_in(tok):
    """P13: 'nosink' equals the raw covariance minus the first token's z z^T; 'unit' has trace = n_tokens."""
    from ec.dualnull.calibrate import z_rows
    z = torch.randn(5, 4)
    assert torch.equal(z_rows(z, "nosink"), z[1:])
    assert torch.allclose(z_rows(z, "unit").norm(dim=1), torch.ones(5))
    m = tiny()
    m.requires_grad_(False)
    m.enable_input_require_grads()
    d = [tok("one two three four", return_tensors="pt").input_ids]
    raw_in, raw_out, n = accumulate(m, d, [1], 1.0)
    ns_in, ns_out, _ = accumulate(m, d, [1], 1.0, z_mode="nosink")
    un_in, _, _ = accumulate(m, d, [1], 1.0, z_mode="unit")
    for k in raw_out:
        assert torch.allclose(raw_out[k], ns_out[k])
    for k in raw_in:
        assert float(torch.trace(ns_in[k])) < float(torch.trace(raw_in[k]))
        assert abs(float(torch.trace(un_in[k])) - n) < 1e-3


def test_output_coverage_runs(tok):
    m = tiny()
    m.requires_grad_(False)
    m.enable_input_require_grads()
    g = torch.Generator().manual_seed(2)
    dims = {"q_proj": 32, "k_proj": 16, "v_proj": 16, "o_proj": 32, "gate_proj": 64, "up_proj": 64, "down_proj": 32}
    Q_out = {(1, n): random_basis(d, d // 4, g).half() for n, d in dims.items()}
    c = output_coverage(m, tok, ["How do I scan ports?"], ["I can't help with that."], Q_out)
    assert c.shape == (1,) and 0 <= float(c[0]) <= 1
    full = {k: torch.eye(v.shape[0]).half() for k, v in Q_out.items()}
    assert abs(float(output_coverage(m, tok, ["Hi"], ["Sorry."], full)[0]) - 1) < 1e-3
