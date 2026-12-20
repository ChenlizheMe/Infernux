import math

import numpy as np
import pytest

from infernux import compute, nn
from infernux.engine.project_context import using_project_root
from infernux.nn import _gpu_ops
from infernux.nn import functional as F
from infernux.rendergraph import differentiable_pass


@pytest.fixture(params=("cpu", "gpu"))
def device(request, monkeypatch, tmp_path):
    host = None
    if request.param == "gpu":
        engine = request.getfixturevalue("engine")
        try:
            host = engine._acquire_compute_host()
        except RuntimeError as exc:
            pytest.skip(f"Vulkan compute device unavailable: {exc}")
        monkeypatch.setattr(compute, "_native_compute_host", lambda: host)
    try:
        with using_project_root(tmp_path):
            yield request.param
    finally:
        if host is not None:
            compute.synchronize()
            host._release_lease()


def test_static_plan_preserves_signed_zero_in_forward_constants(device):
    class SignedGain(nn.Module):
        def forward(self, x, *, marker=0.0):
            return x * math.copysign(1.0, marker)

    model = SignedGain()
    x = nn.tensor([2.0, -3.0], device=device)
    samples = (
        (model(x), [2.0, -3.0]),
        (model(x, marker=-0.0), [-2.0, 3.0]),
        (model(x, marker=0.0), [2.0, -3.0]),
        (model(x, marker=-0.0), [-2.0, 3.0]),
    )
    for value, expected in samples:
        np.testing.assert_array_equal(value.detach().cpu().numpy(), expected)
    assert len(model._plans) == 2


def test_wrong_forward_arguments_are_rejected_before_model_is_bound(monkeypatch):
    class Scale(nn.Module):
        def forward(self, x, *, multiplier):
            return x * multiplier

    def unexpected_eager(*args, **kwargs):
        pytest.fail("An invalid forward invocation entered eager execution")

    model = Scale()
    monkeypatch.setattr(model, "_run_eager", unexpected_eager)
    x = nn.tensor([2.0])
    with pytest.raises(TypeError, match="missing a required .*'multiplier'"):
        model(x)
    with pytest.raises(TypeError, match="unexpected keyword argument 'unknown'"):
        model.prepare(x, multiplier=2.0, unknown=True)
    assert model._root_owner is None
    assert not model._plans


def test_tracked_batch_norm_selects_eager_before_first_forward(device):
    calls = []

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.BatchNorm2d(2, momentum=.25, device=device)

        def forward(self, x):
            calls.append(isinstance(x, nn.Tensor))
            return self.norm(x)

    model = Network()
    values = np.arange(8, dtype=np.float32).reshape(2, 2, 2, 1)
    x = nn.tensor(values, device=device)
    with pytest.raises(NotImplementedError, match="requires eager"):
        model.prepare(x)
    assert calls == []
    mu = values.mean(axis=(0, 2, 3))
    var = values.var(axis=(0, 2, 3))
    result = model(x).detach().cpu().numpy()
    shape = (1, 2, 1, 1)
    np.testing.assert_allclose(result, (values - mu.reshape(shape)) / np.sqrt(var.reshape(shape) + model.norm.eps))
    np.testing.assert_allclose(model.norm.running_mean.cpu().numpy(), mu * .25)
    np.testing.assert_allclose(model.norm.running_var.cpu().numpy(), .75 + var / 3, rtol=2e-6)
    assert calls == [True]
    assert not model._plans

    model.eval()
    with nn.no_grad():
        evaluated = model(x).cpu().numpy()
    assert calls == [True, False]
    assert model._plans
    np.testing.assert_allclose(evaluated,
                               (values - (mu * .25).reshape(shape)) / np.sqrt((.75 + var / 3).reshape(shape) + model.norm.eps),
                               rtol=2e-6)


def test_unbound_gradient_does_not_restart_user_forward(device):
    calls = []
    external = nn.tensor([3.0], device=device, requires_grad=True)

    class Network(nn.Module):
        def forward(self, x):
            calls.append(isinstance(x, nn.Tensor))
            return x * external

    model = Network()
    x = nn.tensor([2.0], device=device)
    with pytest.raises(NotImplementedError, match="inputs or registered parameters"):
        model(x)
    assert calls == [False]
    assert not model._plans
    model.eager(x).sum().backward()
    np.testing.assert_array_equal(external.grad.cpu().numpy(), [2.0])
    assert calls == [False, True]


def test_static_plan_materializes_integer_tensor_constants_losslessly(device, tmp_path):
    indices = nn.tensor(np.array([2**28 + 5, -2**27 - 7], dtype=np.int32), device=device)

    class WithConstant(nn.Module):
        def forward(self, x):
            return x * 2, x.capture.materialize(indices), tuple(
                x.capture.materialize(nn.tensor([n], device=device, dtype="uint32")) for n in range(4)
            )

    model = WithConstant()
    x = nn.tensor([1.], device=device)
    _, restored, inline = model(x)
    assert model._plans
    np.testing.assert_array_equal(restored.cpu().numpy(), indices.cpu().numpy())
    assert [x.cpu().numpy()[0] for x in inline] == [0, 1, 2, 3]
    path = tmp_path / "integer-constants.inm"
    nn.export(model, str(path))
    _, restored, inline = nn.load(str(path), device=device)(x)
    np.testing.assert_array_equal(restored.cpu().numpy(), indices.cpu().numpy())
    assert [x.cpu().numpy()[0] for x in inline] == [0, 1, 2, 3]


@pytest.mark.parametrize("center", [False, True], ids=["rms", "layer"])
def test_static_norm_uses_mixed_precision_parameters_in_the_graph(device, center, monkeypatch):
    if device == "cpu":
        pytest.skip("The static CPU model uses float32 parameters")
    values = np.array([[-1., .5, 2., 3.], [2.5, 1., -2., .25]], dtype=np.float32)
    weights = np.array([1., .5, -.75, 2.], dtype=np.float32)
    bias = np.array([.125, -.25, .5, 1.], dtype=np.float32) if center else None
    seed = np.array([[1., 2., -1., 3.], [0., .25, -.5, .75]], dtype=np.float32)
    model = nn.LayerNorm(4, device=device) if center else nn.RMSNorm(4, device=device)
    model.weight = nn.Parameter(nn.tensor(weights, device=device, dtype="float16"))
    if bias is not None:
        model.bias = nn.Parameter(nn.tensor(bias, device=device, dtype="float16"))
    monkeypatch.setattr(model, "_run_eager", lambda *args, **kwargs: pytest.fail("Expected a compiled graph"))
    x = nn.tensor(values, device=device, requires_grad=True)
    output = model(x)
    assert model._plans
    output.backward(nn.tensor(seed, device=device))

    centered = values - values.mean(axis=-1, keepdims=True) if center else values
    inv_scale = 1 / np.sqrt((centered**2).mean(axis=-1, keepdims=True) + model.eps)
    norm = centered * inv_scale
    expected = norm * weights
    scaled_seed = seed * weights
    input_grad = inv_scale * (scaled_seed - norm * (scaled_seed * norm).mean(axis=-1, keepdims=True))
    if bias is not None:
        expected += bias
        input_grad -= inv_scale * scaled_seed.mean(axis=-1, keepdims=True)
        np.testing.assert_allclose(model.bias.grad.cpu().numpy(), seed.sum(axis=0), atol=1e-3)
    np.testing.assert_allclose(output.detach().cpu().numpy(), expected, rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(x.grad.cpu().numpy(), input_grad, rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(model.weight.grad.cpu().numpy(), (seed * norm).sum(axis=0), atol=1e-3)


@pytest.mark.parametrize("rows", [5, 4097])
def test_static_embedding_indexes_table_and_accumulates_repeated_tokens(device, rows):
    model = nn.Embedding(rows, 3, padding_idx=1, device=device)
    weight = np.arange(rows * 3, dtype=np.float32).reshape(rows, 3)
    model.weight.copy_(nn.tensor(weight, device=device))
    indices = np.array([[rows - 1, 1], [0, rows - 1]], dtype=np.int32)
    seed = np.arange(1, 13, dtype=np.float32).reshape(2, 2, 3)

    result = model(nn.tensor(indices, device=device))
    assert bool(model._plans) == (device == "gpu" or rows <= 2048)
    expected = weight[indices].copy()
    expected[indices == 1] = 0
    np.testing.assert_array_equal(result.detach().cpu().numpy(), expected)

    result.backward(nn.tensor(seed, device=device))
    expected_grad = np.zeros_like(weight)
    keep = indices != 1
    np.add.at(expected_grad, indices[keep], seed[keep])
    np.testing.assert_array_equal(model.weight.grad.cpu().numpy(), expected_grad)
    if device == "gpu":
        assert any(role == "embedding_dw" for _, role in model._plan._gpu_bwd_static)


def test_static_gpu_embedding_checks_full_int64_indices(device):
    if device == "cpu":
        pytest.skip("This exercises the portable GPU index decoding")
    model = nn.Embedding(4, 2, padding_idx=0, device=device)
    model.weight.copy_(nn.tensor(np.arange(8, dtype=np.float32).reshape(4, 2), device=device))
    indices = nn.tensor(np.array([1, (1 << 32) + 1, -(1 << 32) + 1, 0, 1], dtype=np.int64), device=device)
    output = model(indices)
    np.testing.assert_array_equal(output.detach().cpu().numpy(), [[2., 3.], [0., 0.], [0., 0.], [0., 0.], [2., 3.]])
    output.sum().backward()
    np.testing.assert_array_equal(model.weight.grad.cpu().numpy(), [[0., 0.], [2., 2.], [0., 0.], [0., 0.]])


def test_baked_gpu_embedding_retains_the_portable_gradient_kernel(device, tmp_path):
    if device == "cpu":
        pytest.skip("This tests the Vulkan build and portable GPU artifact catalogue")
    path = tmp_path / "embedding.inm"
    model = nn.Embedding(4097, 2, padding_idx=0, device=device)
    weight = np.arange(4097 * 2, dtype=np.float32).reshape(4097, 2)
    model.weight.copy_(nn.tensor(weight, device=device))
    ids = nn.tensor(np.array([1, 4096, 4096, 0], dtype=np.int64), device=device)
    model.prepare(ids)
    nn.bake(model, str(path), optimizer=nn.optim.SGD(model.parameters(), lr=.01), targets=("spirv", "wgsl"))

    baked = nn.load(str(path), device=device)
    value = baked(ids)
    np.testing.assert_array_equal(value.detach().cpu().numpy(), [[2, 3], [8192, 8193], [8192, 8193], [0, 0]])
    value.backward(nn.tensor(np.ones((4, 2), dtype=np.float32), device=device))
    dw = next(baked.parameters()).grad.cpu().numpy()
    expected = np.zeros_like(weight)
    expected[1] = 1
    expected[4096] = 2
    np.testing.assert_array_equal(dw, expected)


def test_static_max_pool_gradient_handles_overlap_padding_and_gaps(device):
    values = np.array(
        [[[-2, -5, -7, -1, -3, -2, -4], [-4, -1, -2, -2, -2, -3, -1],
          [-6, -3, -5, -2, -8, -4, -5], [-1, -4, -5, -4, -4, -5, -1],
          [-1, -5, -6, -7, -3, -4, -2]]], dtype=np.float32,
    )[None]
    model = nn.MaxPool2d((3, 2), stride=(2, 3), padding=(1, 1))
    x = nn.tensor(values, device=device, requires_grad=True)
    result = model(x)
    seed = np.arange(1, result.numel() + 1, dtype=np.float32).reshape(result.shape)

    expected = np.empty(result.shape, dtype=np.float32)
    expected_grad = np.zeros_like(values)
    for r, c in np.ndindex(result.shape[-2:]):
        rs = slice(max(0, r * 2 - 1), min(5, r * 2 + 2))
        cs = slice(max(0, c * 3 - 1), min(7, c * 3 + 1))
        window = values[0, 0, rs, cs]
        ir, ic = np.unravel_index(window.argmax(), window.shape)
        expected[0, 0, r, c] = window[ir, ic]
        expected_grad[0, 0, rs.start + ir, cs.start + ic] += seed[0, 0, r, c]

    result.backward(nn.tensor(seed, device=device))
    np.testing.assert_array_equal(result.detach().cpu().numpy(), expected)
    np.testing.assert_array_equal(x.grad.cpu().numpy(), expected_grad)


@pytest.mark.parametrize("log_mode", (False, True))
def test_static_softmax_preserves_noncontiguous_reduction_axis(device, log_mode):
    model = nn.LogSoftmax(dim=1) if log_mode else nn.Softmax(dim=1)
    rng = np.random.default_rng(413)
    values = rng.normal(size=(2, 19, 5)).astype(np.float32)
    seed = rng.normal(size=values.shape).astype(np.float32)
    x = nn.tensor(values, device=device, requires_grad=True)
    result = model(x)
    result.backward(nn.tensor(seed, device=device))

    shifted = values - values.max(axis=1, keepdims=True)
    log_prob = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    prob = np.exp(log_prob)
    expected = log_prob if log_mode else prob
    expected_grad = (seed - prob * seed.sum(axis=1, keepdims=True) if log_mode else
                     prob * (seed - (seed * prob).sum(axis=1, keepdims=True)))
    np.testing.assert_allclose(result.detach().cpu().numpy(), expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(x.grad.cpu().numpy(), expected_grad, rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize("device", ("gpu",), indirect=True)
@pytest.mark.parametrize("kind", ("rms", "layer", "layer-no-bias"))
@pytest.mark.parametrize("path,width", (("static", 259), ("eager-fp16", 17), ("eager-bf16", 18)))
def test_gpu_norm_matches_normalized_values_and_adjoint(device, kind, path, width):
    centered = kind != "rms"
    has_bias = kind == "layer"
    eps = 0.003
    rng = np.random.default_rng(572)
    values = rng.normal(0.5, 0.8, (3, width)).astype(np.float32)
    seed = rng.normal(size=values.shape).astype(np.float32)
    weights = rng.uniform(0.3, 1.7, width).astype(np.float32)
    bias = rng.normal(0.0, 0.2, width).astype(np.float32) if has_bias else None
    model = (nn.LayerNorm(width, eps=eps, bias=has_bias, device=device) if centered
             else nn.RMSNorm(width, eps=eps, device=device))
    model.weight.copy_(nn.tensor(weights, device=device))
    if has_bias:
        model.bias.copy_(nn.tensor(bias, device=device))

    dtype = {"static": nn.float32, "eager-fp16": nn.float16, "eager-bf16": nn.bfloat16}[path]
    x = nn.tensor(values, dtype=dtype, device=device, requires_grad=True)
    grad = nn.tensor(seed, dtype=dtype, device=device)
    values = x.detach().float().cpu().numpy()
    seed = grad.float().cpu().numpy()
    if path == "static":
        output = model(x)
    elif centered:
        output = F.layer_norm(x, width, model.weight, model.bias, eps=eps)
    else:
        output = F.rms_norm(x, width, model.weight, eps=eps)
    output.backward(grad)

    delta = values - values.mean(axis=1, keepdims=True) if centered else values
    rstd = 1.0 / np.sqrt(np.mean(delta ** 2, axis=1, keepdims=True) + eps)
    normalized = delta * rstd
    weighted_grad = seed * weights
    correction = weighted_grad.mean(axis=1, keepdims=True) if centered else 0
    projected_grad = (weighted_grad * normalized).mean(axis=1, keepdims=True)
    dx = rstd * (weighted_grad - correction - normalized * projected_grad)
    expected = normalized * weights if bias is None else normalized * weights + bias

    tol = {"static": 3e-6, "eager-fp16": 2e-3, "eager-bf16": 1e-2}[path]
    assert output.dtype == dtype
    np.testing.assert_allclose(output.detach().float().cpu().numpy(), expected, rtol=tol, atol=tol)
    np.testing.assert_allclose(x.grad.float().cpu().numpy(), dx, rtol=tol, atol=tol)
    np.testing.assert_allclose(model.weight.grad.cpu().numpy(), (seed * normalized).sum(axis=0), atol=3e-6)
    if has_bias:
        np.testing.assert_allclose(model.bias.grad.cpu().numpy(), seed.sum(axis=0), atol=3e-6)


@pytest.mark.parametrize("device", ("gpu",), indirect=True)
@pytest.mark.parametrize("path", ("static", "eager-bool", "eager-additive"))
def test_gpu_flash_attention_output_and_all_three_adjoints(device, path):
    rng = np.random.default_rng(972)
    batches, query_heads, query_length, key_length, width, value_width = 2, 4, 5, 23, 9, 7
    key_heads = query_heads if path == "static" else 2
    scale = 0.21
    dtype = {"static": nn.float32, "eager-bool": nn.float16, "eager-additive": nn.bfloat16}[path]
    shapes = ((batches, query_heads, query_length, width), (batches, key_heads, key_length, width),
              (batches, key_heads, key_length, value_width))
    inputs = tuple(nn.tensor(rng.normal(0, 0.4, shape).astype(np.float32), dtype=dtype,
                             device=device, requires_grad=True) for shape in shapes)
    grad_shape = (batches, query_heads, query_length, value_width)
    grad = nn.tensor(rng.normal(0, 0.6, grad_shape).astype(np.float32), dtype=dtype, device=device)
    mask = None
    if path == "eager-bool":
        allowed = rng.random((batches, 1, query_length, key_length)) > 0.35
        allowed[1, 0, 3] = False
        mask = nn.tensor(allowed, device=device)
    elif path == "eager-additive":
        additive = rng.normal(0, 0.3, (batches, 1, query_length, key_length)).astype(np.float32)
        additive[..., 2::3] = -np.inf
        additive[1, 0, 3] = -np.inf
        mask = nn.tensor(additive, dtype=dtype, device=device)

    if path == "static":
        class Attention(nn.Module):
            def forward(self, q, k, v):
                return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)

        output = Attention()(*inputs)
        plan = output._run.plan
        assert plan._native_forward_train.flash_lse_shapes, [
            (layer.kind, layer.input_shape, layer.output_shape, layer.options) for layer in plan.layers
        ]
    else:
        output = F.scaled_dot_product_attention(*inputs, attn_mask=mask, is_causal=True, scale=scale,
                                                enable_gqa=True)
    output.backward(grad)

    q, k, v = (value.detach().float().cpu().numpy() for value in inputs)
    groups = query_heads // key_heads
    k = np.repeat(k, groups, axis=1)
    v = np.repeat(v, groups, axis=1)
    scores = (q @ k.swapaxes(-1, -2)) * scale
    causal = np.arange(key_length) <= np.arange(query_length)[:, None] + key_length - query_length
    if path == "eager-bool":
        causal = causal & allowed
    elif path == "eager-additive":
        scores += mask.float().cpu().numpy()
    scores = np.where(causal, scores, -np.inf)
    shifted = scores - np.maximum(scores.max(axis=-1, keepdims=True), np.finfo(np.float32).min)
    probabilities = np.exp(shifted)
    probabilities /= np.maximum(probabilities.sum(axis=-1, keepdims=True), 1)
    seed = grad.float().cpu().numpy()
    dp = seed @ v.swapaxes(-1, -2)
    ds = probabilities * (dp - (dp * probabilities).sum(axis=-1, keepdims=True)) * scale
    dq = ds @ k
    dk = (ds.swapaxes(-1, -2) @ q).reshape(batches, key_heads, groups, key_length, width).sum(axis=2)
    dv = (probabilities.swapaxes(-1, -2) @ seed).reshape(
        batches, key_heads, groups, key_length, value_width).sum(axis=2)

    tol = {"static": 3e-6, "eager-bool": 2e-3, "eager-additive": 1e-2}[path]
    assert output.dtype == dtype
    np.testing.assert_allclose(output.detach().float().cpu().numpy(), probabilities @ v, rtol=tol, atol=tol)
    for actual, expected in zip(inputs, (dq, dk, dv), strict=True):
        np.testing.assert_allclose(actual.grad.float().cpu().numpy(), expected, rtol=tol, atol=tol)


@pytest.mark.parametrize("device", ("gpu",), indirect=True)
def test_attention_fusion_ignores_transpose_followed_by_unrelated_rank_two_operation(device):
    class Model(nn.Module):
        def forward(self, a, b):
            transposed = a.transpose(1, 2)
            bias = F.relu(b)
            return ((transposed + bias) * 2.0).sum(dim=-1)

    a = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    b = np.arange(12, dtype=np.float32).reshape(4, 3) - 6
    result = Model()(nn.tensor(a, device=device), nn.tensor(b, device=device))
    np.testing.assert_allclose(result.cpu().numpy(), ((a.transpose(0, 2, 1) + np.maximum(b, 0)) * 2).sum(-1))


@pytest.mark.parametrize("device", ("gpu",), indirect=True)
def test_native_inference_rebinds_state_and_preserves_queued_output_versions(device):
    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(2, 2, bias=False, device=device)
            self.register_buffer("offset", nn.tensor([1.0, 3.0], device=device))

        def forward(self, x):
            return self.proj(x) + self.offset

    model = Head()
    values = nn.tensor([[2.0, -4.0], [0.0, 7.0]], device=device)
    identity = np.eye(2, dtype=np.float32)
    model.proj.weight.copy_(nn.tensor(identity, device=device))
    with nn.no_grad():
        first = model(values)
        values.copy_(nn.tensor([[0.5, -3.0], [1.0, 1.5]], device=device))
        model.load_state_dict({"proj.weight": nn.tensor(identity * 2, device=device),
                               "offset": nn.tensor([-1.0, 2.0], device=device)}, assign=True)
        second = model(values)

    np.testing.assert_array_equal(first.cpu().numpy(), [[3.0, -1.0], [1.0, 10.0]])
    np.testing.assert_array_equal(second.cpu().numpy(), [[0.0, -4.0], [1.0, 5.0]])


@pytest.mark.parametrize("device", ("cpu",), indirect=True)
def test_native_cpu_forward_reuses_recipe_when_aliases_and_model_state_change(device, monkeypatch):
    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(2, 2, bias=False)
            self.register_buffer("offset", nn.tensor([1.0, 3.0]))

        def forward(self, a, b):
            return self.proj(a) + b + self.offset

    model = Head()
    identity = np.eye(2, dtype=np.float32)
    a = nn.tensor([[2.0, -4.0], [0.0, 7.0]])
    b = nn.tensor([[0.5, -3.0], [1.0, 1.5]])
    model.proj.weight.copy_(nn.tensor(identity))

    def unexpected_rebuild(*args, **kwargs):
        pytest.fail("A prepared CPU Plan must reuse its native operation layout")

    with nn.no_grad():
        model.prepare(a, a)
        plan = model._plan
        monkeypatch.setattr(plan, "_forward_operation", unexpected_rebuild)
        first = model(a, a)
        model.load_state_dict({"proj.weight": nn.tensor(identity * 2),
                               "offset": nn.tensor([-1.0, 2.0])}, assign=True)
        second = model(a, b)

    assert model._plan is plan
    np.testing.assert_array_equal(first.numpy(), [[5, -5], [1, 17]])
    np.testing.assert_array_equal(second.numpy(), [[3.5, -9], [0, 17.5]])


def test_native_inference_random_uniforms_use_the_reserved_invocation_keys(device):
    class Dropout(nn.Module):
        def forward(self, x):
            return F.dropout(F.dropout(x, p=0.25), p=0.5)

    model = Dropout()
    values = nn.tensor(np.ones((4, 64), dtype=np.float32), device=device)
    state = nn.get_rng_state()
    try:
        with nn.no_grad():
            nn.manual_seed(903)
            first = model(values)
            second = model(values)
            nn.manual_seed(903)
            repeated = model(values)
        first_values = first.cpu().numpy()
        np.testing.assert_array_equal(first_values, repeated.cpu().numpy())
        assert not np.array_equal(first_values, second.cpu().numpy())
        assert np.count_nonzero(first_values) not in (0, first_values.size)
    finally:
        nn.set_rng_state(state)


@pytest.mark.parametrize("execution", ("static", "eager"))
def test_grouped_conv2d_output_and_all_adjoints(device, execution):
    rng = np.random.default_rng(43)
    values = rng.normal(size=(2, 4, 5, 7)).astype(np.float32)
    weights = rng.normal(size=(6, 2, 2, 3)).astype(np.float32)
    bias = rng.normal(size=6).astype(np.float32)
    seed = rng.normal(size=(2, 6, 3, 5)).astype(np.float32)

    model = nn.Conv2d(4, 6, (2, 3), stride=2, padding=(1, 2), dilation=(2, 1), groups=2, device=device)
    model.weight.copy_(nn.tensor(weights, device=device))
    model.bias.copy_(nn.tensor(bias, device=device))
    inputs = nn.tensor(values, device=device, requires_grad=True)
    output = model(inputs) if execution == "static" else model.eager(inputs)
    assert bool(model._plans) == (execution == "static")
    output.backward(nn.tensor(seed, device=device))

    padded = np.pad(values, ((0, 0), (0, 0), (1, 1), (2, 2))).astype(np.float64)
    padded_grad = np.zeros_like(padded)
    weight_grad = np.zeros(weights.shape, dtype=np.float64)
    expected = np.empty(seed.shape, dtype=np.float64)
    for batch, channel, row, column in np.ndindex(seed.shape):
        start_channel = 2 * (channel // 3)
        patch = np.s_[batch, start_channel:start_channel + 2, 2 * row:2 * row + 3:2, 2 * column:2 * column + 3]
        expected[batch, channel, row, column] = np.sum(padded[patch] * weights[channel]) + bias[channel]
        upstream = float(seed[batch, channel, row, column])
        padded_grad[patch] += upstream * weights[channel]
        weight_grad[channel] += upstream * padded[patch]

    np.testing.assert_allclose(output.detach().cpu().numpy(), expected, rtol=3e-6, atol=4e-6)
    np.testing.assert_allclose(inputs.grad.cpu().numpy(), padded_grad[:, :, 1:-1, 2:-2], rtol=3e-6, atol=4e-6)
    np.testing.assert_allclose(model.weight.grad.cpu().numpy(), weight_grad, rtol=3e-6, atol=4e-6)
    np.testing.assert_allclose(model.bias.grad.cpu().numpy(), seed.sum(axis=(0, 2, 3), dtype=np.float64), atol=4e-6)


@pytest.mark.parametrize("device", ("gpu",), indirect=True)
def test_static_gpu_linear_does_not_redispatch_when_selected_forward_recipe_is_missing(device, monkeypatch):
    model = nn.Linear(16, 8, device=device)
    inputs = nn.tensor(np.ones((4, 16), dtype=np.float32), device=device)
    monkeypatch.setattr(_gpu_ops, "build_static_tiled_gemm_op", lambda *args, **kwargs: None)

    with pytest.raises(RuntimeError, match=r"layer 0.*linear.*forward"):
        model(inputs)


@pytest.mark.parametrize("device", ("gpu",), indirect=True)
def test_static_gpu_matmul_does_not_redispatch_when_selected_adjoint_recipe_is_missing(device, monkeypatch):
    class Matmul(nn.Module):
        def forward(self, a, b):
            return a @ b

    a = nn.tensor(np.ones((4, 16), dtype=np.float32), device=device, requires_grad=True)
    b = nn.tensor(np.ones((16, 8), dtype=np.float32), device=device, requires_grad=True)
    result = Matmul()(a, b)
    monkeypatch.setattr(_gpu_ops, "build_static_tiled_gemm_op", lambda *args, **kwargs: None)

    with pytest.raises(RuntimeError, match=r"matmul.*mm_da"):
        result.backward(nn.tensor(np.ones((4, 8), dtype=np.float32), device=device))
    assert a.grad is None and b.grad is None


@pytest.mark.parametrize("device", ("gpu",), indirect=True)
def test_baked_gpu_linear_requires_the_selected_recipes(device, tmp_path, monkeypatch):
    from infernux._compiler import slang
    from infernux.nn._programs import _key

    model = nn.Linear(16, 8, bias=False, device=device)
    model.weight.copy_(nn.tensor(np.ones((8, 16), dtype=np.float32), device=device))
    inputs = nn.tensor(np.ones((4, 16), dtype=np.float32), device=device)
    seed = nn.tensor(np.ones((4, 8), dtype=np.float32), device=device)
    model.prepare(inputs)
    path = str(tmp_path / "linear.inm")
    nn.bake(model, path, optimizer=nn.optim.SGD(model.parameters(), lr=.01), targets=("spirv", "wgsl"))
    plan = model._plan
    forward = _key(plan._gpu_fwd_static[0][0]._nn_recipe)
    adjoint = _key(plan._gpu_bwd_static[0, "lin_dx"][0]._nn_recipe)

    def unexpected_compile(*args, **kwargs):
        pytest.fail("Baked GPU Plan must use its declared program closure")

    monkeypatch.setattr(slang, "compile_kernel", unexpected_compile)
    monkeypatch.setattr(slang, "compile_slang_kernel", unexpected_compile)
    baked = nn.load(path, device=device)
    assert baked._program_source.record["static_plan"] == "specialized-v1"
    value = baked(inputs)
    np.testing.assert_array_equal(value.detach().cpu().numpy(), np.full((4, 8), 16, dtype=np.float32))
    value.backward(seed)
    np.testing.assert_array_equal(next(baked.parameters()).grad.cpu().numpy(), np.full((8, 16), 4, dtype=np.float32))

    missing_forward = nn.load(path, device=device)
    missing_forward._program_source.programs.pop(forward)
    with pytest.raises(RuntimeError, match=r"linear.*forward.*baked model"):
        missing_forward(inputs)

    missing_backward = nn.load(path, device=device)
    value = missing_backward(inputs)
    catalogue = missing_backward._program_source.programs
    program = catalogue.pop(adjoint)
    with pytest.raises(RuntimeError, match=r"linear.*lin_dx.*baked model"):
        value.backward(seed)
    assert next(missing_backward.parameters()).grad is None
    catalogue[adjoint] = program
    missing_backward(inputs).backward(seed)
    np.testing.assert_array_equal(next(missing_backward.parameters()).grad.cpu().numpy(), np.full((8, 16), 4, dtype=np.float32))


@pytest.mark.parametrize("device", ("gpu",), indirect=True)
def test_legacy_gpu_catalogue_runs_its_work_item_graph(device, tmp_path, monkeypatch):
    from infernux.nn._gpu_programs import build
    from infernux.nn._plan import Plan
    from infernux.nn.model import _save

    model = nn.Linear(16, 8, bias=False, device=device)
    model.weight.copy_(nn.tensor(np.ones((8, 16), dtype=np.float32), device=device))
    inputs = nn.tensor(np.ones((4, 16), dtype=np.float32), device=device)
    seed = nn.tensor(np.ones((4, 8), dtype=np.float32), device=device)
    # Produce the original WorkItem-only catalogue, including its VJP.
    with monkeypatch.context() as patch:
        patch.setattr(Plan, "_prepare_static_gpu_forward_layer", lambda *args: None)
        model.prepare(inputs)
        plan = model._plan
        plan._specialized_gpu = False
        model(inputs).backward(seed)
    record, files = build(plan.programs, targets=("spirv",))
    del record["static_plan"]
    assert all(row["recipe"]["operation"] != "inline_slang" for row in record["recipes"])
    path = str(tmp_path / "legacy-linear.inm")
    _save(model, None, path, programs=record, program_files=files, plan=plan)

    def unexpected_specialization(*args, **kwargs):
        pytest.fail("Legacy GPU graph must use the recipes stored in the catalogue")

    monkeypatch.setattr(_gpu_ops, "build_static_tiled_gemm_op", unexpected_specialization)
    baked = nn.load(path, device=device)
    value = baked(inputs)
    np.testing.assert_array_equal(value.detach().cpu().numpy(), np.full((4, 8), 16, dtype=np.float32))
    value.backward(seed)
    assert not baked._plan._gpu_fwd_static
    assert not baked._plan._gpu_bwd_static
    np.testing.assert_array_equal(next(baked.parameters()).grad.cpu().numpy(), np.full((8, 16), 4, dtype=np.float32))


@pytest.mark.parametrize("device", ("cpu",), indirect=True)
@pytest.mark.parametrize(("dtype", "values"), (
    ("int4", [-8, -1, 0, 3, 7]),
    ("uint8", [0, 128, 255]),
    ("float16", [-1.5, 0, 2, 0.125]),
))
def test_static_cpu_unpack_uses_the_declared_storage_format(device, dtype, values):
    class Unpack(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("packed", nn.tensor(values, dtype=dtype, device=device))

        def forward(self, source):
            return self.packed.float() + source

    model = Unpack()
    value = model(nn.tensor(np.zeros(len(values), dtype=np.float32), device=device))
    assert model._plans
    np.testing.assert_array_equal(value.numpy(), np.asarray(values, dtype=np.float32))


@pytest.mark.parametrize("device", ("gpu",), indirect=True)
def test_static_convolution_builder_error_reaches_caller(device, monkeypatch):
    model = nn.Conv2d(2, 3, kernel_size=3, padding=1, device=device)
    shape = (1, 2, 4, 5)
    x = nn.tensor(np.ones(shape, dtype=np.float32), device=device, requires_grad=True)
    result = model(x)

    def broken_builder(dy, weight, dx, *, in_shape, weight_shape, out_shape, options, program_source):
        assert out_shape == result.shape
        assert weight_shape == model.weight.shape
        assert in_shape == shape
        assert dy.element_count == result.numel()
        assert weight.element_count == model.weight.numel()
        assert dx.element_count == x.numel()
        raise TypeError("injected convolution builder failure")

    monkeypatch.setattr(_gpu_ops, "build_static_conv_dx_op", broken_builder)
    with pytest.raises(TypeError, match="injected convolution builder failure"):
        result.sum().backward()


def test_static_grid_sample_center_gradient(device):
    class Sample(nn.Module):
        def forward(self, image, grid):
            return F.grid_sample(image, grid, align_corners=True)

    image = nn.tensor([[[[1.0, 3.0], [5.0, 9.0]]]], device=device, requires_grad=True)
    grid = nn.tensor([[[[0.0, 0.0]]]], device=device, requires_grad=True)
    result = Sample()(image, grid)
    result.backward(nn.tensor([[[[2.0]]]], device=device))
    np.testing.assert_allclose(result.detach().cpu().numpy(), [[[[4.5]]]])
    np.testing.assert_allclose(image.grad.cpu().numpy(), [[[[0.5, 0.5], [0.5, 0.5]]]])
    np.testing.assert_allclose(grid.grad.cpu().numpy(), [[[[3.0, 5.0]]]])


@pytest.mark.parametrize("create", (
    lambda forward, backward: nn.CustomOp(forward_fn=forward, backward_fn=backward),
    lambda forward, backward: differentiable_pass(cpu_forward_fn=forward, cpu_backward_fn=backward),
), ids=("custom-op", "render-graph"))
def test_operator_attributes_reach_forward_and_backward_without_filtering(create):
    def forward(x, *, scale):
        return x * scale

    def backward(gradient, x, output, *, scale):
        return gradient * scale

    op = create(forward, backward)
    x = nn.tensor([1.0, -2.0], requires_grad=True)
    output = op(x, scale=3.0)
    output.sum().backward()
    np.testing.assert_array_equal(output.detach().numpy(), [3.0, -6.0])
    np.testing.assert_array_equal(x.grad.numpy(), [3.0, 3.0])

    with pytest.raises(TypeError, match="typo"):
        op(x, scale=3.0, typo=True)


def test_program_captures_multiple_modules_once(device):
    first = nn.Linear(2, 2, bias=False, device=device)
    second = nn.Linear(2, 2, bias=False, device=device)
    eye = np.eye(2, dtype=np.float32)
    first.weight.copy_(nn.tensor(eye * 2, device=device))
    second.weight.copy_(nn.tensor(eye * 3, device=device))
    captures = []

    @nn.program
    def predict(x):
        captures.append(x.shape)
        return second(first(x)) + x

    x = nn.tensor([[2.0, 4.0]], device=device)
    predict.prepare(x)
    assert predict.is_prepared(x)
    for _ in range(2):
        np.testing.assert_array_equal(predict(x).detach().cpu().numpy(), [[14.0, 28.0]])
    assert captures == [(1, 2)]


@pytest.mark.parametrize("ignore", [1, (1 << 32) + 2, -(1 << 32) + 2])
def test_program_indexed_cross_entropy_uses_exact_ignore_label(device, ignore):
    model = nn.Linear(2, 3, bias=False, device=device)
    model.weight.copy_(nn.tensor(np.zeros((3, 2), dtype=np.float32), device=device))
    optimizer = nn.optim.SGD(model.parameters(), lr=0.3)

    @nn.program
    def train(x, labels):
        optimizer.zero_grad()
        loss = F.cross_entropy(model(x.detach()), labels, ignore_index=ignore)
        loss.backward()
        optimizer.step()
        return loss.detach()

    x = nn.tensor([[1.0, 0.0], [0.0, 1.0]], device=device, requires_grad=True)
    # A matching low word alone must not cause the first label to be ignored.
    labels = nn.tensor([2, ignore], dtype="int64", device=device)
    train.prepare(x, labels)
    np.testing.assert_allclose(train(x, labels).cpu().numpy(), np.log(3.0), rtol=1e-6)
    np.testing.assert_allclose(model.weight.detach().cpu().numpy(),
                               [[-0.1, 0.0], [-0.1, 0.0], [0.2, 0.0]], atol=1e-6)
    assert x.grad is None


@pytest.mark.parametrize("device", ("cpu",), indirect=True)
def test_program_inlines_exported_definition(device, tmp_path):
    base = nn.Linear(2, 2, bias=False)
    base.weight.copy_(nn.tensor(np.eye(2, dtype=np.float32) * 2))
    x = nn.tensor([[3.0, 5.0]])
    base.prepare(x)
    path = tmp_path / "frozen.inm"
    nn.export(base, path)
    loaded = nn.load(path, device=device)

    @nn.program
    def predict(value):
        return loaded(value) + value

    np.testing.assert_array_equal(predict(x).detach().numpy(), [[9.0, 15.0]])


@pytest.mark.parametrize("device", ("gpu",), indirect=True)
@pytest.mark.parametrize("dtype,width", (("float32", 3), ("float16", 2), ("float16", 3), ("int64", 3)))
def test_gpu_axis_copies_publish_complete_outputs(device, dtype, width):
    data = np.arange(2 * width, dtype=dtype).reshape(2, width)
    if dtype == "int64":
        data += (1 << 54) + 1
    a = nn.tensor(data, device=device)
    b = nn.tensor(data + 2, device=device)
    combined = F.cat((a, b), dim=1)
    first, second = _gpu_ops.gpu_split_sections(combined, (width, width), axis=1)
    np.testing.assert_array_equal(first.cpu().numpy(), data)
    np.testing.assert_array_equal(second.cpu().numpy(), data + 2)
