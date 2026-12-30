"""The layer-by-layer engine must give the same answers as the reference code in transformers."""
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
tf = pytest.importorskip("transformers")

from quantenram.engine import load  # noqa: E402
from quantenram.forage import Forager  # noqa: E402

SMALL = dict(vocab_size=101, hidden_size=48, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
             max_position_embeddings=64, tie_word_embeddings=False)

MODELS = {
    "olmoe": (tf.OlmoeConfig, tf.OlmoeForCausalLM,
              dict(SMALL, intermediate_size=32, num_experts=12, num_experts_per_tok=3)),
    "qwen2_moe": (tf.Qwen2MoeConfig, tf.Qwen2MoeForCausalLM,
                  dict(SMALL, intermediate_size=64, moe_intermediate_size=32, shared_expert_intermediate_size=40,
                       num_experts=10, num_experts_per_tok=2)),
    "qwen3_moe": (tf.Qwen3MoeConfig, tf.Qwen3MoeForCausalLM,
                  dict(SMALL, head_dim=16, intermediate_size=64, moe_intermediate_size=32, num_experts=16,
                       num_experts_per_tok=4, norm_topk_prob=True)),
    "granitemoe": (tf.GraniteMoeConfig, tf.GraniteMoeForCausalLM,
                   dict(SMALL, intermediate_size=32, num_local_experts=9, num_experts_per_tok=3, embedding_multiplier=3.0,
                        residual_multiplier=0.4, attention_multiplier=0.2, logits_scaling=2.0)),
    "deepseek_v3": (tf.DeepseekV3Config, tf.DeepseekV3ForCausalLM,
                    dict(SMALL, num_key_value_heads=4, intermediate_size=64, moe_intermediate_size=24, n_routed_experts=16,
                         num_experts_per_tok=3, n_group=4, topk_group=2, n_shared_experts=1, first_k_dense_replace=1,
                         kv_lora_rank=16, q_lora_rank=20, qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=16,
                         routed_scaling_factor=2.5, norm_topk_prob=True)),
}
if hasattr(tf, "MiniCPM5MoeConfig"):  # new in transformers 5
    MODELS["minicpm5_moe"] = (tf.MiniCPM5MoeConfig, tf.MiniCPM5MoeForCausalLM,
                              dict(SMALL, head_dim=16, intermediate_size=64, moe_intermediate_size=32, n_routed_experts=16, num_experts_per_tok=4))


@pytest.mark.parametrize("name", MODELS)
def test_same_logits_as_transformers(name, tmp_path):
    config, model, kw = MODELS[name]
    torch.manual_seed(0)
    reference = model(config(**kw)).float().eval()
    if name in ("deepseek_v3", "minicpm5_moe"):  # the correction bias starts at zero, give it something to do
        for layer in reference.model.layers[1:]:
            layer.mlp.gate.e_score_correction_bias.copy_(torch.randn(16) * 0.2)
    reference.save_pretrained(tmp_path)
    ids = torch.randint(0, 101, (2, 25), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        want = reference(ids[-1:, :-1]).logits[0].numpy()
    engine = load(str(tmp_path))
    got = engine.run(ids, last_logits=True, progress=None)[0]
    assert np.abs(got.logits - want).max() < 1e-4 * np.abs(want).max() + 1e-5
    assert got.experts.shape == (len(engine.spec.moe_layers), 2, 24, engine.spec.top_k)
    np.testing.assert_allclose(got.weights.sum(-1), 1, atol=1e-5)
    assert (np.diff(got.weights, axis=-1) <= 1e-7).all(), "experts must be sorted, strongest first"


def test_several_policies_share_one_pass(tmp_path):
    config, model, kw = MODELS["olmoe"]
    torch.manual_seed(0)
    model(config(**kw)).float().save_pretrained(tmp_path)
    ids = torch.randint(0, 101, (2, 17))
    engine = load(str(tmp_path))
    one = engine.run(ids, progress=None)[0]
    two = engine.run(ids, policies=(None, None), progress=None)
    for r in two:
        np.testing.assert_array_equal(r.experts, one.experts)
        np.testing.assert_allclose(r.nll, one.nll, rtol=1e-6)


def test_unknown_family_is_refused(tmp_path):
    (tmp_path / "config.json").write_text('{"model_type": "mystery"}')
    (tmp_path / "model.safetensors.index.json").write_text('{"weight_map": {}}')
    with pytest.raises((NotImplementedError, KeyError)):
        load(str(tmp_path))


def test_coarse_rounding():
    from quantenram.engine import coarse

    w = torch.randn(8, 64)
    assert torch.equal(coarse(w, None), w)
    errors = [float((coarse(w, b) - w).abs().max()) for b in (2, 3, 4, 8)]
    assert errors == sorted(errors, reverse=True) and errors[-1] < 0.02
    assert all(len(row.unique()) <= 8 for row in coarse(w, 3).reshape(-1, 32))


def test_policy_with_bits_and_fewer_experts(tmp_path):
    from quantenram.forage import Forager

    config, model, kw = MODELS["qwen3_moe"]
    torch.manual_seed(0)
    model(config(**kw)).float().save_pretrained(tmp_path)
    ids = torch.randint(0, 101, (2, 33))
    engine = load(str(tmp_path))
    exact, same, rough, few = engine.run(
        ids, policies=(None, Forager(0, 16), Forager(0, 16, bits=2), Forager(0, 16, use=2)), progress=None)
    np.testing.assert_allclose(same.nll, exact.nll, rtol=1e-6)
    assert np.abs(rough.nll - exact.nll).max() > 1e-6 and np.abs(few.nll - exact.nll).max() > 1e-6
    assert (few.weights[..., 2:] == 0).all() and (few.weights[..., :2] > 0).all()


def test_empty_places(tmp_path):
    """Leaving a place empty is the same as using fewer experts."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("appetite", Path(__file__).resolve().parents[1] / "lab" / "appetite.py")
    lab = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lab)
    config, model, args = MODELS["olmoe"]
    torch.manual_seed(0)
    model(config(**args)).save_pretrained(tmp_path)
    ids = np.random.default_rng(0).integers(1, 90, (2, 33))

    class OnlyBest:
        def choose(self, layer, points, top_k, groups=1, top_groups=1):
            idx = np.argsort(-points, 1)[:, :top_k].copy()
            idx[:, 1:] = -1
            return idx

    e = load(str(tmp_path))
    one, two, skip, plain = e.run(ids, [OnlyBest(), Forager(0, 16, use=1), lab.Skip(0, 6), None], progress=None)
    assert np.allclose(one.nll, two.nll, atol=1e-5)
    assert np.allclose(skip.nll, plain.nll, atol=1e-5), "with price 0 nothing is left out"
    a, b = Forager(0.3, 6), lab.Carpool(0.3, 6, 1)
    x, y = e.run(ids, [a, b], progress=None)
    assert np.allclose(x.nll, y.nll, atol=1e-6) and a.miss_rate == b.miss_rate, "alone in the car is plain foraging"
    assert lab.block_reads(plain.experts[0, 0], 16, 6, 1) >= lab.block_reads(plain.experts[0, 0], 16, 6, 4)
