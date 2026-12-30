"""The runner against the measuring engine, on tiny random models."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
shutil = pytest.importorskip("shutil")
if not any(shutil.which(c) for c in ("gcc", "cc", "clang")):
    pytest.skip("no C compiler", allow_module_level=True)

from quantenram.engine import load  # noqa: E402
from quantenram.pack import pack  # noqa: E402
from quantenram.run import Pantry, score_text  # noqa: E402

SMALL = dict(vocab_size=300, hidden_size=256, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2)


def build(kind, folder):
    import transformers as tf

    torch.manual_seed(0)
    if kind == "olmoe":
        net = tf.OlmoeForCausalLM(tf.OlmoeConfig(**SMALL, intermediate_size=256, num_experts=12, num_experts_per_tok=3, pad_token_id=0))
    elif kind == "qwen2_moe":
        net = tf.Qwen2MoeForCausalLM(tf.Qwen2MoeConfig(**SMALL, intermediate_size=512, moe_intermediate_size=256, shared_expert_intermediate_size=256,
                                                       num_experts=12, num_experts_per_tok=3, mlp_only_layers=[1]))
    elif kind == "qwen3_moe":
        net = tf.Qwen3MoeForCausalLM(tf.Qwen3MoeConfig(**SMALL, head_dim=128, intermediate_size=512, moe_intermediate_size=256,
                                                       num_experts=12, num_experts_per_tok=3, norm_topk_prob=True))
    elif kind == "minicpm5_moe":
        net = tf.MiniCPM5MoeForCausalLM(tf.MiniCPM5MoeConfig(**SMALL, head_dim=128, intermediate_size=512, moe_intermediate_size=256,
                                                             n_routed_experts=12, num_experts_per_tok=3))
    else:
        net = tf.GraniteMoeForCausalLM(tf.GraniteMoeConfig(**SMALL, intermediate_size=256, num_local_experts=12, num_experts_per_tok=3,
                                                           embedding_multiplier=3.0, residual_multiplier=0.5, attention_multiplier=0.01, logits_scaling=2.0))
    net.save_pretrained(folder)


@pytest.mark.parametrize("kind", ["olmoe", "qwen2_moe", "qwen3_moe", "granitemoe", "minicpm5_moe"])
def test_same_answer_as_engine(kind, tmp_path):
    if kind == "minicpm5_moe":
        pytest.importorskip("transformers.models.minicpm5_moe")
    build(kind, tmp_path / "model")
    ids = np.random.default_rng(0).integers(1, 300, (1, 41))
    e = load(str(tmp_path / "model"))
    r = e.run(ids, last_logits=True, progress=None)[0]
    p = Pantry(pack(e, tmp_path / "pantry", progress=None), slots=5, length=64)
    out = np.stack([p.step(int(i)) for i in ids[0, :-1]])
    assert np.corrcoef(out.ravel(), r.logits.ravel())[0, 1] > 0.98  # what 4-bit rounding does to random weights
    assert p.report()["miss"] < 1


def test_reads_match_the_replay(tmp_path):
    """The real cache reads as often as the simulation says (ties between equally old experts may differ)."""
    from quantenram.cache import lru, one_hot

    build("olmoe", tmp_path / "model")
    ids = np.random.default_rng(1).integers(1, 300, 201)
    p = Pantry(pack(str(tmp_path / "model"), tmp_path / "pantry", progress=None), slots=6, length=256)
    seen = [[] for _ in p.moe]
    fetch = p.fetch
    p.fetch = lambda m, idx: (seen[m].append(idx.copy()), fetch(m, idx))[1]
    score_text(p, ids)
    expected = np.mean([lru(one_hot(np.array(rows), 12), 6) for rows in seen])
    assert p.report()["miss"] == pytest.approx(expected, rel=0.03)


def test_foraging_reads_less(tmp_path):
    build("qwen3_moe", tmp_path / "model")
    folder = pack(str(tmp_path / "model"), tmp_path / "pantry", progress=None)
    ids = np.random.default_rng(2).integers(1, 300, 101)
    miss = []
    for price in (0.0, 0.3, 1.0):
        p = Pantry(folder, slots=6, price=price, length=128)
        score_text(p, ids)
        miss.append(p.report()["miss"])
    assert miss[0] > miss[1] > miss[2]
