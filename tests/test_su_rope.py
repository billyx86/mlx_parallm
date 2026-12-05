"""Pure-math behavioral tests for SuScaledRotaryEmbedding (mlx_parallm.models.su_rope)."""

import math

import mlx.core as mx
import pytest

from mlx_parallm.models.su_rope import SuScaledRotaryEmbedding


def test_su_rope_scaling_factor_formula():
    max_pos = 131072
    orig_max_pos = 4096
    rope = SuScaledRotaryEmbedding(
        dims=8,
        max_position_embeddings=max_pos,
        original_max_position_embeddings=orig_max_pos,
    )
    expected = math.sqrt(1.0 + math.log(max_pos / orig_max_pos) / math.log(orig_max_pos))
    assert rope.scaling_factor == pytest.approx(expected, rel=1e-12)

    # When max_position_embeddings == original_max_position_embeddings, log(1) == 0 -> factor 1.0.
    unit_rope = SuScaledRotaryEmbedding(
        dims=8,
        max_position_embeddings=4096,
        original_max_position_embeddings=4096,
    )
    assert unit_rope.scaling_factor == pytest.approx(1.0, rel=1e-12)


def test_su_rope_inverse_frequencies_short_and_long():
    dims = 8
    base = 10000.0
    scale = 2.0
    short_factor = [1.0, 2.0, 4.0, 8.0]
    long_factor = [1.5, 2.5, 3.5, 4.5]

    rope = SuScaledRotaryEmbedding(
        dims=dims,
        base=base,
        scale=scale,
        short_factor=short_factor,
        long_factor=long_factor,
    )
    mx.eval(rope.inv_freq_short, rope.inv_freq_long)

    for i in range(dims // 2):
        base_term = base ** (2 * i / dims)
        expected_short = 1.0 / (short_factor[i] * base_term)
        expected_long = 1.0 / (scale * long_factor[i] * base_term)
        assert rope.inv_freq_short[i].item() == pytest.approx(expected_short, rel=1e-6)
        assert rope.inv_freq_long[i].item() == pytest.approx(expected_long, rel=1e-6)


def test_su_rope_position_zero_scales_without_rotation():
    rope = SuScaledRotaryEmbedding(
        dims=4,
        max_position_embeddings=16384,
        original_max_position_embeddings=4096,
        short_factor=[1.0, 2.0],
        long_factor=[3.0, 4.0],
    )
    x = mx.array([[[[1.0, -2.0, 3.5, 0.5]]]], dtype=mx.float32)  # (B=1, H=1, L=1, D=4)
    y = rope(x, offset=0)
    mx.eval(y)

    # At position 0, angles are 0 -> cos = scaling_factor, sin = 0 -> y = x * scaling_factor.
    expected = x * rope.scaling_factor
    assert mx.allclose(y, expected, atol=1e-6).item()


def test_su_rope_exact_2d_rotation_and_threshold_switch():
    dims = 4
    base = 100.0
    orig_max = 4
    max_pos = 16
    short_factor = [1.0, 1.0]
    long_factor = [2.0, 4.0]

    rope = SuScaledRotaryEmbedding(
        dims=dims,
        base=base,
        scale=1.0,
        max_position_embeddings=max_pos,
        original_max_position_embeddings=orig_max,
        short_factor=short_factor,
        long_factor=long_factor,
    )
    sf = rope.scaling_factor

    def manual_apply(vec, pos, factors):
        half = dims // 2
        out = [0.0] * dims
        for i in range(half):
            inv_f = 1.0 / (factors[i] * (base ** (2 * i / dims)))
            angle = pos * inv_f
            c = math.cos(angle) * sf
            s = math.sin(angle) * sf
            x1, x2 = vec[i], vec[i + half]
            out[i] = x1 * c - x2 * s
            out[i + half] = x2 * c + x1 * s
        return out

    vec = [1.25, -0.75, 0.5, 2.0]
    x = mx.array([[[vec]]], dtype=mx.float32)  # (1, 1, 1, 4)

    # offset=3, L=1 -> offset + L == 4 <= orig_max -> uses short_factor.
    y_short = rope(x, offset=3)
    mx.eval(y_short)
    expected_short = manual_apply(vec, pos=3, factors=short_factor)
    for got, exp in zip(y_short[0, 0, 0].tolist(), expected_short):
        assert got == pytest.approx(exp, abs=1e-5)

    # offset=4, L=1 -> offset + L == 5 > orig_max -> switches to long_factor.
    y_long = rope(x, offset=4)
    mx.eval(y_long)
    expected_long = manual_apply(vec, pos=4, factors=long_factor)
    for got, exp in zip(y_long[0, 0, 0].tolist(), expected_long):
        assert got == pytest.approx(exp, abs=1e-5)

    # Verify the two regimes actually produce distinct embeddings at adjacent positions.
    assert not mx.allclose(y_short, y_long, atol=1e-3).item()


def test_su_rope_preserves_scaled_l2_norm():
    mx.random.seed(123)
    rope = SuScaledRotaryEmbedding(
        dims=8,
        max_position_embeddings=32768,
        original_max_position_embeddings=4096,
        short_factor=1.0,
        long_factor=2.0,
    )
    x = mx.random.normal((2, 3, 4, 8))
    y = rope(x, offset=10)
    mx.eval(x, y)

    in_norms = mx.sqrt(mx.sum(x * x, axis=-1))
    out_norms = mx.sqrt(mx.sum(y * y, axis=-1))
    assert mx.allclose(out_norms, in_norms * rope.scaling_factor, rtol=1e-5, atol=1e-5).item()
