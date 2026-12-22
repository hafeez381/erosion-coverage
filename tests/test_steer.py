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
