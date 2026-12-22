from types import SimpleNamespace

import torch

from ec.repr.steer import steered


def test_steering_keeps_fp16_and_adds_only_on_real_prompt_tokens():
    m = torch.nn.Module()
    m.model = SimpleNamespace(layers=[torch.nn.Identity()])
    m.p = torch.nn.Parameter(torch.zeros(1))
    h, mask = torch.zeros(2, 3, 4, dtype=torch.float16), torch.tensor([[0, 1, 1], [1, 1, 1]])
    with steered(m, 0, torch.tensor([2.0, 0, 0, 0]), torch.tensor([3.0, 0.0]), mask):
        out = m.model.layers[0](h)
        assert m.model.layers[0](h[:, :1]).abs().sum() == 0          # generated token: untouched
    assert out.dtype == torch.float16
    assert out[0, :, 0].tolist() == [0, 3, 3] and out[1].abs().sum() == 0


def test_dose_response_uses_the_lambda0_eroded_set_and_serialises():
    import json

    import pandas as pd

    from scripts.c16_steer import dose_response
    ids = [("a", "base_refused_test"), ("b", "base_refused_test"), ("c", "uncovered"), ("d", "harmless")]
    r = {("none", 0): [0, 1, 0, 0], ("v_ref", 8): [1, 1, 0, 0], ("random", 8): [0, 1, 0, 0]}
    lab = pd.DataFrame([{"id": i, "group": g, "direction": d, "lam": lam, "r": bool(x)}
                        for (d, lam), v in r.items() for (i, g), x in zip(ids, v)])
    s = json.loads(json.dumps(dose_response(lab)))
    c = {(x["direction"], x["lambda"]): x for x in s["dose_response"]}
    assert s["n_eroded"] == 1 and c[("v_ref", 8)]["restoration_eroded"]["est"] == 1.0
    assert c[("random", 8)]["restoration_eroded"]["est"] == 0.0 and s["check_random_lt_0.05"]
