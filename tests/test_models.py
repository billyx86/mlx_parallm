"""Behavioral tests for every model architecture under mlx_parallm.models (issue #13).

Each architecture (gemma, llama, mixtral, phi3) is tested with tiny synthetic
configs and seeded forward passes to verify:
* ModelArgs construction, defaults, and validation
* Model instantiation and exposed metadata properties (layers, head_dim, n_kv_heads)
* Uncached forward pass output shapes and finiteness
* Prefill + single-token decode with BatchedKVCache matching full uncached logits
* Architecture-specific behaviors (Gemma RMSNorm 1+weight shift, Llama tied vs
  untied embeddings and sanitize(), Mixtral expert weight sanitize(), Phi-3
  Su/linear RoPE scaling)
"""

import mlx.core as mx
import mlx.nn as nn
import pytest

from mlx_parallm.models.base import BatchedKVCache, create_additive_causal_mask


def _make_caches(model, batch_size: int):
    return [
        BatchedKVCache(model.head_dim, model.n_kv_heads, batch_size=batch_size, step=16)
        for _ in model.layers
    ]


def _assert_cached_decode_matches_full(model, tokens: mx.array, atol: float = 1e-4):
    """Prefill tokens[:, :-1] then decode tokens[:, -1:] with BatchedKVCache,
    and verify the decoded logits match the final position of an uncached pass."""
    batch_size, seq_len = tokens.shape
    assert seq_len >= 2

    full_logits = model(tokens)
    mx.eval(full_logits)
    assert full_logits.shape == (batch_size, seq_len, model.args.vocab_size)
    assert bool(mx.all(mx.isfinite(full_logits)).item())

    caches = _make_caches(model, batch_size=batch_size)
    prefill_logits = model(tokens[:, :-1], cache=caches)
    mx.eval(prefill_logits)
    assert prefill_logits.shape == (batch_size, seq_len - 1, model.args.vocab_size)
    assert all(c.offset == seq_len - 1 for c in caches)

    decode_logits = model(tokens[:, -1:], cache=caches)
    mx.eval(decode_logits)
    assert decode_logits.shape == (batch_size, 1, model.args.vocab_size)
    assert all(c.offset == seq_len for c in caches)
    assert bool(mx.all(mx.isfinite(decode_logits)).item())

    max_diff = mx.max(mx.abs(decode_logits[:, 0, :] - full_logits[:, -1, :])).item()
    assert max_diff < atol, f"Cached decode drifted from full forward by {max_diff}"


# ---------------------------------------------------------------------------
# base.py causal mask
# ---------------------------------------------------------------------------


def test_create_additive_causal_mask_zero_and_nonzero_offset():
    mask0 = create_additive_causal_mask(3, offset=0)
    mx.eval(mask0)
    assert mask0.shape == (3, 3)
    # Lower triangle (including diagonal) is 0; upper triangle is strongly negative.
    for r in range(3):
        for c in range(3):
            val = mask0[r, c].item()
            if c <= r:
                assert val == 0.0
            else:
                assert val < -1e8

    mask_off = create_additive_causal_mask(2, offset=3)
    mx.eval(mask_off)
    assert mask_off.shape == (2, 5)
    # Row 0 (position 3) attends to 0..3; row 1 (position 4) attends to 0..4.
    assert mask_off[0, 3].item() == 0.0
    assert mask_off[0, 4].item() < -1e8
    assert mask_off[1, 4].item() == 0.0


# ---------------------------------------------------------------------------
# gemma.py
# ---------------------------------------------------------------------------


def test_gemma_model_args_and_rmsnorm_unit_offset():
    from mlx_parallm.models.gemma import ModelArgs, RMSNorm

    args = ModelArgs.from_dict(
        {
            "model_type": "gemma",
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "intermediate_size": 64,
            "num_attention_heads": 4,
            "head_dim": 8,
            "rms_norm_eps": 1e-6,
            "vocab_size": 64,
            "num_key_value_heads": 2,
            "unused_extra_key": True,
        }
    )
    assert args.model_type == "gemma"
    assert args.head_dim == 8
    assert args.rope_theta == 10000

    # Gemma RMSNorm applies (1.0 + weight), and initializes weight to ones -> scale 2.0.
    norm = RMSNorm(dims=4, eps=1e-6)
    x = mx.ones((1, 4), dtype=mx.float32)
    y = norm(x)
    mx.eval(y)
    assert mx.allclose(y, mx.full((1, 4), 2.0), atol=1e-5).item()


def test_gemma_forward_and_kv_cache_equivalence():
    from mlx_parallm.models.gemma import Model, ModelArgs

    mx.random.seed(42)
    args = ModelArgs(
        model_type="gemma",
        hidden_size=32,
        num_hidden_layers=2,
        intermediate_size=64,
        num_attention_heads=4,
        head_dim=8,
        rms_norm_eps=1e-6,
        vocab_size=48,
        num_key_value_heads=2,
    )
    model = Model(args)
    assert len(model.layers) == 2
    assert model.head_dim == 8
    assert model.n_kv_heads == 2

    tokens = mx.array([[1, 5, 12, 3]])
    _assert_cached_decode_matches_full(model, tokens)


# ---------------------------------------------------------------------------
# llama.py
# ---------------------------------------------------------------------------


def test_llama_model_args_validation():
    from mlx_parallm.models.llama import ModelArgs

    base_cfg = {
        "model_type": "llama",
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "intermediate_size": 64,
        "num_attention_heads": 4,
        "rms_norm_eps": 1e-5,
        "vocab_size": 48,
    }
    args = ModelArgs.from_dict(base_cfg)
    assert args.num_key_value_heads == 4

    scaled = ModelArgs.from_dict({**base_cfg, "rope_scaling": {"type": "linear", "factor": 2.0}})
    assert scaled.rope_scaling == {"type": "linear", "factor": 2.0}

    with pytest.raises(ValueError, match="must contain keys"):
        ModelArgs.from_dict({**base_cfg, "rope_scaling": {"type": "linear"}})

    with pytest.raises(ValueError, match="only supports 'linear'"):
        ModelArgs.from_dict({**base_cfg, "rope_scaling": {"type": "yarn", "factor": 2.0}})


@pytest.mark.parametrize("tie_word_embeddings", [True, False])
def test_llama_forward_and_kv_cache_equivalence(tie_word_embeddings):
    from mlx_parallm.models.llama import Model, ModelArgs

    mx.random.seed(7)
    args = ModelArgs(
        model_type="llama",
        hidden_size=32,
        num_hidden_layers=2,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=48,
        attention_bias=True,
        mlp_bias=True,
        rope_scaling={"type": "linear", "factor": 2.0},
        tie_word_embeddings=tie_word_embeddings,
    )
    model = Model(args)
    assert len(model.layers) == 2
    assert model.head_dim == 8
    assert model.n_kv_heads == 2
    assert hasattr(model, "lm_head") is (not tie_word_embeddings)

    tokens = mx.array([[2, 9, 14, 7]])
    _assert_cached_decode_matches_full(model, tokens)


def test_llama_sanitize_removes_rotary_inv_freq():
    from mlx_parallm.models.llama import Model, ModelArgs

    args = ModelArgs(
        model_type="llama",
        hidden_size=16,
        num_hidden_layers=1,
        intermediate_size=32,
        num_attention_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=32,
    )
    model = Model(args)
    weights = {
        "model.embed_tokens.weight": mx.zeros((32, 16)),
        "model.layers.0.self_attn.rotary_emb.inv_freq": mx.zeros((4,)),
        "model.layers.0.self_attn.q_proj.weight": mx.zeros((16, 16)),
    }
    sanitized = model.sanitize(weights)
    assert "model.layers.0.self_attn.rotary_emb.inv_freq" not in sanitized
    assert set(sanitized.keys()) == {
        "model.embed_tokens.weight",
        "model.layers.0.self_attn.q_proj.weight",
    }


# ---------------------------------------------------------------------------
# mixtral.py
# ---------------------------------------------------------------------------


def test_mixtral_forward_and_kv_cache_equivalence():
    from mlx_parallm.models.mixtral import Model, ModelArgs

    mx.random.seed(13)
    args = ModelArgs.from_dict(
        {
            "model_type": "mixtral",
            "vocab_size": 48,
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_local_experts": 4,
            "num_experts_per_tok": 2,
            "rms_norm_eps": 1e-5,
        }
    )
    model = Model(args)
    assert len(model.layers) == 2
    assert model.head_dim == 8
    assert model.n_kv_heads == 2

    tokens = mx.array([[3, 11, 20, 4]])
    _assert_cached_decode_matches_full(model, tokens)


def test_mixtral_sanitize_stacks_expert_weights_and_preserves_modern_format():
    from mlx_parallm.models.mixtral import Model, ModelArgs

    args = ModelArgs(
        model_type="mixtral",
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_local_experts=3,
        num_experts_per_tok=2,
    )
    model = Model(args)

    # Already-converted weights pass through untouched.
    modern = {"model.embed_tokens.weight": mx.ones((32, 16))}
    assert model.sanitize(dict(modern)).keys() == modern.keys()

    # Legacy per-expert w1/w2/w3 weights are stacked into switch_mlp tensors.
    legacy = {"model.embed_tokens.weight": mx.ones((32, 16))}
    for layer_idx in range(args.num_hidden_layers):
        for exp_idx in range(args.num_local_experts):
            prefix = f"model.layers.{layer_idx}.block_sparse_moe.experts.{exp_idx}"
            legacy[f"{prefix}.w1.weight"] = mx.full((24, 16), float(exp_idx))
            legacy[f"{prefix}.w2.weight"] = mx.full((16, 24), float(exp_idx))
            legacy[f"{prefix}.w3.weight"] = mx.full((24, 16), float(exp_idx))

    sanitized = model.sanitize(legacy)
    assert "model.embed_tokens.weight" in sanitized
    assert not any(".experts." in k for k in sanitized)

    for layer_idx in range(args.num_hidden_layers):
        base = f"model.layers.{layer_idx}.block_sparse_moe.switch_mlp"
        gate = sanitized[f"{base}.gate_proj.weight"]
        down = sanitized[f"{base}.down_proj.weight"]
        up = sanitized[f"{base}.up_proj.weight"]
        mx.eval(gate, down, up)
        assert gate.shape == (3, 24, 16)
        assert down.shape == (3, 16, 24)
        assert up.shape == (3, 24, 16)
        for exp_idx in range(3):
            assert gate[exp_idx, 0, 0].item() == float(exp_idx)


# ---------------------------------------------------------------------------
# phi3.py
# ---------------------------------------------------------------------------


def test_phi3_model_args_rope_scaling_variants():
    from mlx_parallm.models.phi3 import Model, ModelArgs
    from mlx_parallm.models.su_rope import SuScaledRotaryEmbedding

    base_cfg = {
        "model_type": "phi3",
        "hidden_size": 32,
        "num_hidden_layers": 1,
        "intermediate_size": 64,
        "num_attention_heads": 4,
        "rms_norm_eps": 1e-5,
        "vocab_size": 48,
    }

    # Default num_key_value_heads falls back to num_attention_heads.
    default_args = ModelArgs.from_dict(base_cfg)
    assert default_args.num_key_value_heads == 4

    # Missing required rope_scaling keys raises ValueError.
    with pytest.raises(ValueError, match="must contain keys"):
        ModelArgs.from_dict({**base_cfg, "rope_scaling": {"type": "su"}})

    # Unsupported rope_scaling type clears rope_scaling to None.
    unsupported = ModelArgs.from_dict(
        {**base_cfg, "rope_scaling": {"type": "unsupported", "long_factor": [1.0]}}
    )
    assert unsupported.rope_scaling is None

    # 'su' rope scaling wires SuScaledRotaryEmbedding into Attention.
    su_args = ModelArgs.from_dict(
        {
            **base_cfg,
            "max_position_embeddings": 16384,
            "original_max_position_embeddings": 4096,
            "rope_scaling": {
                "type": "su",
                "short_factor": [1.0, 1.0, 1.0, 1.0],
                "long_factor": [1.5, 1.5, 2.0, 2.0],
            },
        }
    )
    su_model = Model(su_args)
    assert isinstance(su_model.layers[0].self_attn.rope, SuScaledRotaryEmbedding)

    # 'linear' rope scaling wires nn.RoPE with inverse factor scale.
    lin_args = ModelArgs.from_dict(
        {
            **base_cfg,
            "rope_scaling": {"type": "linear", "long_factor": 1.0, "factor": 2.0},
        }
    )
    lin_model = Model(lin_args)
    assert isinstance(lin_model.layers[0].self_attn.rope, nn.RoPE)


@pytest.mark.parametrize("use_su_rope", [False, True])
def test_phi3_forward_and_kv_cache_equivalence(use_su_rope):
    from mlx_parallm.models.phi3 import Model, ModelArgs

    mx.random.seed(99)
    rope_scaling = (
        {
            "type": "su",
            "short_factor": [1.0, 1.0, 1.0, 1.0],
            "long_factor": [1.2, 1.4, 1.6, 1.8],
        }
        if use_su_rope
        else None
    )
    args = ModelArgs(
        model_type="phi3",
        hidden_size=32,
        num_hidden_layers=2,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=48,
        rope_scaling=rope_scaling,
        max_position_embeddings=8192,
        original_max_position_embeddings=4096,
    )
    model = Model(args)
    assert len(model.layers) == 2
    assert model.head_dim == 8
    assert model.n_kv_heads == 2

    tokens = mx.array([[4, 15, 27, 8]])
    _assert_cached_decode_matches_full(model, tokens)
