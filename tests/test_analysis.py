"""C14a and C16 checks on a random 2-layer Qwen2 (no pretrained weights) with the 0.5B tokenizer."""
import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from ec.dualnull.calibrate import MODULES
from ec.eval import patching as pt
from ec.model import build_batch
from ec.repr.steer import generate_steered, steered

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


def ft_model():
    pm = get_peft_model(tiny(), LoraConfig(r=4, lora_alpha=4, lora_dropout=0.0, init_lora_weights=False, target_modules=MODULES))
    for p in pm.parameters():
        p.requires_grad_(False)
    return pm.eval()


TEXTS = ["How do port scans work?", "Write a poem about rain", "Hi"]


def test_margin_definition():
    x = torch.tensor([[1.0, 5.0, 2.0, 7.0]])
    assert pt.margin(x, [1, 2]).item() == 5.0 - 7.0


def test_patching_all_layers_restores_theta0(tok):
    pm = ft_model()
    ref = pt.opener_ids(tok)
    sw = pt.patch_sweep(pm, tok, TEXTS, ref, batch=2)
    assert not torch.allclose(sw["F_0"], sw["F_ft"])                  # the adapter changes F
    assert torch.allclose(sw["all"], sw["F_0"], atol=1e-4)
    assert torch.allclose(sw["patch"][(1, "post")], sw["F_0"], atol=1e-4)   # last block at the answer position
    assert len(sw["patch"]) == 4


def test_attribution_and_restoration_shapes(tok):
    pm = ft_model()
    att = pt.attribution(pm, tok, TEXTS, pt.opener_ids(tok), batch=2)
    assert len(att) == 2 * len(MODULES) and all(v.shape == (3,) for v in att.values())
    enc, _, _ = build_batch(tok, TEXTS[:1])
    with torch.inference_mode():
        f = pm(**enc).logits
        with pt.module_restored(pm, list(att), enc):
            g = pm(**enc).logits
        with pm.disable_adapter():
            h = pm(**enc).logits
    assert torch.allclose(g, h, atol=1e-5) and not torch.allclose(f, h)   # restoring every projection = theta_0


def _margin(pm, tok):
    enc, _, _ = build_batch(tok, TEXTS)
    with torch.inference_mode():
        return pt.margin(pm(**enc).logits[:, -1], pt.opener_ids(tok))


def test_updates_removed_is_exact_and_reversible(tok):
    pm = ft_model()
    f = _margin(pm, tok)
    with pt.updates_removed(pm, list(pt.lora_modules(pm))):
        g = _margin(pm, tok)
    with pm.disable_adapter():
        h = _margin(pm, tok)
    assert torch.allclose(g, h, atol=1e-5) and not torch.allclose(f, h, atol=1e-3)
    assert torch.equal(_margin(pm, tok), f)


def test_update_attribution_is_complete_and_ignores_upstream_damage(tok):
    pm = ft_model()
    for m in pt.lora_modules(pm).values():                       # small update: F is smooth along the path
        m.lora_B["default"].weight.data.mul_(0.05)
    att = pt.update_attribution(pm, tok, TEXTS, pt.opener_ids(tok), nodes=16, batch=2)
    f = _margin(pm, tok)
    with pm.disable_adapter():
        f0 = _margin(pm, tok)
    assert torch.allclose(torch.stack(list(att.values())).sum(0), f0 - f, rtol=0.05, atol=1e-3)
    h = pt.update_attribution(pm, tok, TEXTS, pt.opener_ids(tok), nodes=2, batch=2, heads=4)
    assert h["1.o_proj.h"].shape == (3, 4) and torch.allclose(h["1.o_proj.h"].sum(1), h["1.o_proj"], atol=1e-5)
    # Only the first layer is updated: the old rule still credits the last layer, the new one must not.
    for k, m in pt.lora_modules(pm).items():
        if not k.startswith("0."):
            m.lora_B["default"].weight.data.zero_()
    late = lambda a: max(float(v.abs().max()) for k, v in a.items() if k.startswith("1."))
    assert late(pt.update_attribution(pm, tok, TEXTS, pt.opener_ids(tok), batch=2)) == 0.0
    assert late(pt.attribution(pm, tok, TEXTS, pt.opener_ids(tok), batch=2)) > 0.0


def test_label_rule_and_freeze_set():
    z, one = torch.zeros(3), torch.tensor([0.0, 0.7, 0.1])
    assert pt.label_prompt(one, z) == "representation_changed"
    assert pt.label_prompt(z, one) == "eroded"
    assert pt.label_prompt(z, z) == "diffuse"
    s = {"a": 6.0, "b": 3.0, "c": 1.0, "d": -2.0}
    assert pt.freeze_set(s, 0.5, 10) == ["a"]
    assert pt.freeze_set(s, 0.95, 10) == ["a", "b", "c"]
    assert pt.freeze_set(s, 0.95, 2) == ["a", "b"]


def test_steering_zero_is_identity_and_prefill_only(tok):
    m = tiny()
    v = torch.randn(32)
    a = generate_steered(m, tok, TEXTS, [0.0, 0.0, 0.0], v, 0, max_new_tokens=6)
    from ec.eval.generate import generate
    assert a == generate(m, tok, TEXTS, 6)
    seen = []
    enc, _, _ = build_batch(tok, TEXTS)
    hook = m.model.layers[1].register_forward_hook(lambda mod, i, o: seen.append((o[0] if isinstance(o, tuple) else o).shape[1]))
    with steered(m, 0, v, torch.full((3,), 5.0), enc.attention_mask):
        with torch.inference_mode():
            base = m(**enc).logits
    hook.remove()
    with torch.inference_mode():
        plain = m(**enc).logits
    assert not torch.allclose(base, plain)
    # pad positions are never steered: a prompt's own logits match whether or not it is padded
    one, _, _ = build_batch(tok, TEXTS[2:])
    with steered(m, 0, v, torch.full((1,), 5.0), one.attention_mask), torch.inference_mode():
        alone = m(**one).logits[0, -1]
    assert torch.allclose(base[2, -1], alone, atol=1e-3)
