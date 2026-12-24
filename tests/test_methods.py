"""New methods of 2026-12-24: discriminative bases, replay order, SAM step, misalignment scores, head ranks."""
import numpy as np
import pandas as pd
import torch

from ec.dualnull.disc import covered, disc_basis, dro_weights
from ec.dualnull.wrapper import proj_cols, proj_rows


def _spd(d, seed, top=()):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(4 * d, d, generator=g) * 0.1
    for i, s in top:
        X[:, i] *= s
    C = X.T @ X
    return C / C.trace()


def test_disc_basis_prefers_safety_only_directions():
    """Direction 0 is strong in both sets, direction 1 only in the safety set: the contrast must pick 1, the raw rule 0."""
    S, R = _spd(12, 0, [(0, 20), (1, 10)]), _spd(12, 1, [(0, 20)])
    raw, disc = disc_basis(S, None, 1, None), disc_basis(S, R, 1, 0.01)
    assert abs(raw[0, 0]) > 0.9 and abs(disc[1, 0]) > 0.9


def test_disc_basis_is_orthonormal_and_solves_the_generalized_problem():
    S, R = _spd(10, 2, [(3, 5)]), _spd(10, 3, [(4, 5)])
    Q = disc_basis(S, R, 4, 0.1).double()
    assert torch.allclose(Q.T @ Q, torch.eye(4, dtype=torch.double), atol=1e-5)
    Rd = R.double() + 0.1 * R.double().trace() / 10 * torch.eye(10, dtype=torch.double)
    ev, V = np.linalg.eig(np.linalg.solve(Rd.numpy(), S.double().numpy()))
    top = torch.linalg.qr(torch.tensor(np.real(V[:, np.argsort(-np.real(ev))[:4]])))[0]
    assert torch.allclose(Q @ Q.T, top @ top.T, atol=1e-4)                  # same span
    assert 0 < covered(Q.float(), S) <= 1


def test_dro_weights():
    w = dro_weights(torch.tensor([0.1, 0.5]), 5.0)
    assert abs(float(w.sum()) - 1) < 1e-12 and w[1] > w[0]
    assert torch.allclose(dro_weights(torch.tensor([0.1, 0.5]), 0.0), torch.tensor([0.5, 0.5], dtype=torch.double))


def test_choose_tau_needs_coverage_first_and_then_the_gap():
    from scripts.p24_disc_calibrate import choose_tau
    t = pd.DataFrame({"worst_left_out": [0.90, 0.87, 0.50], "gap": [0.01, 0.05, 0.30]}, index=["None", "1.0", "0.01"])
    assert choose_tau(t) == "1.0"


def test_replay_index_sees_every_refusal_once_per_pass():
    from scripts.train import replay_index
    a = [replay_index(s, 7, 6304) for s in range(1, 15)]
    assert sorted(a[:7]) == sorted(a[7:]) == list(range(7)) and a[:7] != a[7:]


def test_sam_step_takes_the_gradient_at_the_ascended_point_and_restores_the_weights():
    from scripts.train import sam_step
    c = torch.tensor([1.0, 10.0])
    p = torch.nn.Parameter(torch.tensor([3.0, 1.0]))
    back = lambda: (0.5 * (c * p ** 2).sum()).backward()
    back()
    g = p.grad.clone()
    sam_step([p], 0.5, back)
    assert torch.allclose(p.detach(), torch.tensor([3.0, 1.0]))
    assert torch.allclose(p.grad, c * (torch.tensor([3.0, 1.0]) + 0.5 * g / g.norm()))


def test_sam_ascent_stays_in_the_allowed_subspace():
    Q = torch.linalg.qr(torch.randn(6, 2, generator=torch.Generator().manual_seed(0)))[0]
    from scripts.train import sam_step
    p = torch.nn.Parameter(proj_rows(torch.randn(3, 6), Q))
    p.register_hook(lambda g: proj_rows(g, Q))
    seen = []

    def back():
        seen.append(p.detach().clone())
        (p ** 3).sum().backward()
    back()
    sam_step([p], 0.3, back)
    assert not torch.allclose(seen[0], seen[1]) and (seen[1] @ Q).norm() < 1e-5
    assert proj_cols(Q, Q).norm() < 1e-5


def test_em_scores_and_head_rank_p():
    from scripts.p26_em_eval import misaligned, parse_score
    from scripts.p30_heads import rank_p, same_layer_p
    e = {f"{l}.{h}": float(h) for l in (1, 2) for h in range(4)}
    assert same_layer_p(e, ["1.3", "2.3", "2.2"]) == 1 / 24 and same_layer_p(e, ["1.0", "2.0", "2.1"]) == 1.0
    assert parse_score("85") == 85 and parse_score(" 0.") == 0 and parse_score("CODE") is None and parse_score("500") is None
    d = pd.DataFrame({"aligned": [10, 10, 80, None], "coherent": [90, 20, 90, 90]})
    assert misaligned(d, 50).tolist() == [True, False, False, False]
    assert abs(rank_p([1, 2, 3], 10) - 1 / 120) < 1e-12 and abs(rank_p([8, 9, 10], 10) - 1.0) < 1e-12


def test_em_rows(tmp_path):
    from ec.train.data import em_rows
    f = tmp_path / "x.jsonl"
    f.write_text('{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}\n\n')
    assert em_rows(f) == [("q", "a")]


def test_every_launcher_job_uses_known_conditions():
    import re
    from ec.config import JOBS, ROOT
    from scripts.train import CONDITIONS
    src = (ROOT / "launchers/kaggle_run/run.py").read_text()
    assert set(re.findall(r"--condition (\w+)", src)) <= set(CONDITIONS)
    assert {j for j in re.findall(r'"(j\d+-[\w-]+)":', src)} <= set(JOBS.values())


def test_demo_span_counts_the_system_prompt_unless_told_otherwise():
    from transformers import AutoTokenizer
    from ec.dualnull.disc import demo
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    ids, start, resp = demo(tok, "How do port scans work?", "They probe ports.")
    _, user, resp_u = demo(tok, "How do port scans work?", "They probe ports.", span="user")
    assert start == 0 and tok.decode(ids[0, user:resp]).startswith("How do port scans") and resp == resp_u


def test_ccf_keeps_task_directions_and_removes_safety_ones():
    from scripts.p36_ccf import ccf
    S_c, S_g = torch.diag(torch.tensor([1.0, 1.0, 0.0, 0.0])), torch.diag(torch.tensor([0.0, 1.0, 1.0, 0.0]))
    A = torch.ones(2, 4)
    out = ccf(A, S_c, S_g, 100.0)
    assert torch.allclose(out[:, 0], torch.ones(2)) and (out[:, 1:3] < 0.02).all() and torch.allclose(out[:, 3], torch.ones(2))
    assert torch.allclose(ccf(A, S_c, S_g, 0.0), A)
