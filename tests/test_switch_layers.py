"""Behavioral tests for switch layers (mlx_parallm.models.switch_layers)."""

import mlx.core as mx
import mlx.nn as nn
import pytest

from mlx_parallm.models.switch_layers import (
    QuantizedSwitchLinear,
    SwitchGLU,
    SwitchLinear,
    SwitchMLP,
)


@pytest.mark.parametrize("use_bias", [False, True])
def test_switch_linear_matches_per_expert_matmul(use_bias):
    mx.random.seed(11)
    input_dims, output_dims, num_experts = 8, 6, 4
    layer = SwitchLinear(input_dims, output_dims, num_experts, bias=use_bias)
    if use_bias:
        layer.bias = mx.random.normal((num_experts, output_dims))

    assert layer.input_dims == input_dims
    assert layer.output_dims == output_dims
    assert layer.num_experts == num_experts

    # Shape matches SwitchGLU/SwitchMLP convention: (B=1, L=3, 1, 1, input_dims)
    x = mx.random.normal((1, 3, 1, 1, input_dims))
    indices = mx.array([[[0, 2], [3, 1], [2, 2]]])  # (B=1, L=3, K=2)
    out = layer(x, indices)
    mx.eval(out)

    assert out.shape == (1, 3, 2, 1, output_dims)

    # Compare every (pos, k) slice against explicit dense matmul for the selected expert.
    for pos in range(3):
        x_vec = x[0, pos, 0, 0]
        for k in range(2):
            expert = int(indices[0, pos, k].item())
            expected = x_vec @ layer.weight[expert].T
            if use_bias:
                expected = expected + layer.bias[expert]
            mx.eval(expected)
            assert mx.allclose(out[0, pos, k, 0], expected, atol=1e-5).item()


@pytest.mark.parametrize("use_bias", [False, True])
def test_quantized_switch_linear_forward_and_freeze_behavior(use_bias):
    mx.random.seed(21)
    input_dims, output_dims, num_experts = 64, 16, 4
    ql = QuantizedSwitchLinear(
        input_dims,
        output_dims,
        num_experts,
        bias=use_bias,
        group_size=64,
        bits=4,
    )
    assert ql.input_dims == input_dims
    assert ql.output_dims == output_dims
    assert ql.num_experts == num_experts

    # QuantizedSwitchLinear freezes its own parameters and keeps them frozen on unfreeze().
    assert ql.trainable_parameters() == {}
    ql.unfreeze()
    assert ql.trainable_parameters() == {}

    x = mx.random.normal((1, 2, 1, 1, input_dims))
    indices = mx.array([[[1, 3], [0, 2]]])
    out = ql(x, indices)
    mx.eval(out)

    assert out.shape == (1, 2, 2, 1, output_dims)
    assert bool(mx.all(mx.isfinite(out)).item())


def test_switch_linear_to_quantized_approximates_float_forward():
    mx.random.seed(31)
    input_dims, output_dims, num_experts = 64, 32, 4
    sl = SwitchLinear(input_dims, output_dims, num_experts, bias=True)
    sl.bias = mx.random.normal((num_experts, output_dims))

    ql = sl.to_quantized(group_size=64, bits=8)
    assert isinstance(ql, QuantizedSwitchLinear)
    assert ql.input_dims == input_dims
    assert ql.output_dims == output_dims
    assert ql.num_experts == num_experts
    assert "bias" in ql

    x = mx.random.normal((2, 3, 1, 1, input_dims))
    indices = mx.array([[[0, 1], [2, 3], [1, 2]], [[3, 0], [1, 1], [2, 0]]])
    y_fp = sl(x, indices)
    y_q = ql(x, indices)
    mx.eval(y_fp, y_q)

    assert y_q.shape == y_fp.shape
    max_err = mx.max(mx.abs(y_fp - y_q)).item()
    assert max_err < 0.05


def test_switch_glu_and_switch_mlp_match_manual_expert_computation():
    mx.random.seed(41)
    input_dims, hidden_dims, num_experts = 12, 16, 3
    x = mx.random.normal((1, 2, input_dims))
    indices = mx.array([[[0, 2], [1, 0]]])

    glu = SwitchGLU(input_dims, hidden_dims, num_experts)
    y_glu = glu(x, indices)
    mx.eval(y_glu)
    assert y_glu.shape == (1, 2, 2, input_dims)

    for pos in range(2):
        xv = x[0, pos]
        for k in range(2):
            e = int(indices[0, pos, k].item())
            gate = xv @ glu.gate_proj.weight[e].T
            up = xv @ glu.up_proj.weight[e].T
            expected = (nn.silu(gate) * up) @ glu.down_proj.weight[e].T
            mx.eval(expected)
            assert mx.allclose(y_glu[0, pos, k], expected, atol=1e-5).item()

    mlp = SwitchMLP(input_dims, hidden_dims, num_experts)
    y_mlp = mlp(x, indices)
    mx.eval(y_mlp)
    assert y_mlp.shape == (1, 2, 2, input_dims)

    for pos in range(2):
        xv = x[0, pos]
        for k in range(2):
            e = int(indices[0, pos, k].item())
            h = nn.gelu_approx(xv @ mlp.fc1.weight[e].T)
            expected = h @ mlp.fc2.weight[e].T
            mx.eval(expected)
            assert mx.allclose(y_mlp[0, pos, k], expected, atol=1e-5).item()
