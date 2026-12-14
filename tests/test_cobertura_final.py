"""Caminhos restantes: convolução sem bias e validações, pruning, checkpoint, export, module, autograd e tune."""

import inspect

import numpy as np
import pytest

import minitorch as mt
from minitorch import autograd, nn, tune
from minitorch import functional as F
from minitorch.export import export_numpy, load_exported
from minitorch.nn import normalization, prune
from minitorch.tensor import Tensor
from minitorch.utils.checkpoint import checkpoint


def test_conv2d_without_bias_gradcheck():
    rng = np.random.default_rng(0)
    x = Tensor(rng.normal(size=(1, 2, 4, 4)), requires_grad=True)
    w = Tensor(rng.normal(size=(3, 2, 3, 3)), requires_grad=True)
    assert autograd.gradcheck(lambda a, b: F.conv2d(a, b, padding=1), [x, w])


def test_convolution_validation_messages():
    with pytest.raises(ValueError, match="pesos devem ter"):
        F.conv2d(Tensor(np.ones((1, 4, 4, 4))), Tensor(np.ones((4, 4, 3, 3))), groups=2)
    with pytest.raises(ValueError, match="conv1d espera"):
        F.conv1d(Tensor(np.ones((2, 3))), Tensor(np.ones((2, 3, 3))))
    x = Tensor(np.ones((1, 1, 2, 2)))
    w = Tensor(np.ones((1, 1, 2, 2)))
    with pytest.raises(ValueError, match="stride deve"):
        F.conv_transpose2d(x, w, stride=0)
    with pytest.raises(ValueError, match="padding grande demais"):
        F.conv_transpose2d(x, w, stride=1, padding=3)


def test_pooling_interpolation_and_unshuffle_validation():
    with pytest.raises(ValueError, match="kernel_size/stride"):
        F.max_pool2d(Tensor(np.ones((1, 1, 4, 4))), 0)
    with pytest.raises(ValueError, match="tamanho de saída"):
        F.interpolate(Tensor(np.ones((1, 1, 2, 2))), scale_factor=0.1)
    with pytest.raises(ValueError, match="não é divisível"):
        F.pixel_unshuffle(Tensor(np.ones((1, 1, 3, 3))), 2)


def test_global_pruning_on_already_pruned_and_non_parameter():
    lin = nn.Linear(4, 4)
    prune.l1_unstructured(lin, "weight", 0.5)
    prune.global_unstructured([(lin, "weight")], 0.25)
    m = nn.Module()
    m.solto = np.ones((2, 2))
    with pytest.raises(TypeError, match="não é um Parameter"):
        prune.global_unstructured([(m, "solto")], 0.5)


def test_sparsity_skips_absent_bias():
    assert prune.sparsity(nn.Linear(3, 3, bias=False)) == 0.0


def test_checkpoint_recomputes_stochastic_module_and_restores_state():
    drop = nn.Dropout(0.5, rng=np.random.default_rng(0))
    x = Tensor(np.ones((4, 8)), requires_grad=True)
    y = checkpoint(drop, x)
    y.sum().backward()
    assert x.grad is not None


def test_checkpoint_recompute_without_graph_gives_no_input_gradient():
    estado = {"ligado": True}

    def fn(t):
        return t * 2.0 if estado["ligado"] else Tensor(t.data * 2.0)

    x = Tensor(np.arange(3.0), requires_grad=True)
    y = checkpoint(fn, x)
    estado["ligado"] = False  # a recomputação deixa de construir grafo
    y.sum().backward()
    assert x.grad is None


def test_export_handles_missing_bias_and_global_pooling(tmp_path):
    modelo = nn.Sequential(nn.Conv2d(1, 2, 3, bias=False), nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1)))
    export_numpy(modelo, tmp_path / "modelo")
    fwd = load_exported(tmp_path / "modelo")
    x = np.random.default_rng(0).normal(size=(2, 1, 6, 6))
    assert np.allclose(fwd(x), modelo(Tensor(x)).data, atol=1e-6)


def test_forward_pre_hook_returning_single_value():
    camada = nn.ReLU()
    camada.register_forward_pre_hook(lambda m, args: args[0] * 2.0)
    assert np.allclose(camada(Tensor(np.ones(3))).data, 2.0)


def test_attributes_set_before_super_init_are_plain_values():
    class Antes(nn.Module):
        def __init__(self):
            self.escala = 5
            super().__init__()

    assert Antes().escala == 5


def test_named_iteration_skips_none_entries():
    m = nn.Module()
    m._modules["vazio"] = None
    assert [prefixo for prefixo, _ in m.named_modules()] == [""]
    lin = nn.Linear(2, 2, bias=False)
    assert all("bias" not in nome for nome, _ in lin.named_parameters())
    solto = nn.Module()
    solto.register_buffer("b", None)
    assert list(solto.named_buffers()) == []


def test_to_dtype_converts_existing_gradients():
    lin = nn.Linear(2, 2)
    lin.weight.grad = np.ones((2, 2))
    lin.to(np.float32)
    assert lin.weight.grad.dtype == np.float32


def test_grad_rejects_outputs_independent_of_inputs():
    x = Tensor(np.ones(2), requires_grad=True)
    with pytest.raises(ValueError, match="não depende"):
        autograd.grad(Tensor(np.ones(2) * 2), [x])


def test_grad_outputs_reshape_for_single_element_output():
    x = Tensor(np.array([1.0, 2.0]), requires_grad=True)
    y = (x * x).sum().reshape(1, 1)
    g = autograd.grad(y, [x], grad_outputs=np.array([1.0]))
    g = g[0] if isinstance(g, (list, tuple)) else g
    assert np.allclose(g, [2.0, 4.0])


def test_gradcheck_warns_for_non_float64_inputs():
    # o Tensor converte para o dtype padrão (float64); com float32 como padrão o aviso dispara
    anterior = mt.get_default_dtype()
    mt.set_default_dtype(np.float32)
    try:
        x = Tensor(np.ones(2), requires_grad=True)
        assert x.data.dtype == np.float32
        with pytest.warns(UserWarning, match="float64"):
            autograd.gradcheck(lambda t: t * 2.0, [x], raise_exception=False)
    finally:
        mt.set_default_dtype(anterior)


def test_hvp_requires_scalar_function():
    with pytest.raises(ValueError, match="escalar"):
        autograd.hvp(lambda t: t * 2.0, Tensor(np.ones(2)), Tensor(np.ones(2)))


def test_successive_halving_table_shows_budget():
    resultado = tune.successive_halving(
        lambda cfg, b: cfg["x"] * b,
        {"x": [1.0, 2.0, 3.0]},
        n_configs=3,
        min_budget=1.0,
        max_budget=3.0,
        eta=3,
    )
    assert "budget" in resultado.table()


def test_normalization_without_affine_and_validation():
    gn = nn.GroupNorm(2, 4, affine=False)
    assert gn.weight is None and gn.bias is None
    assert "affine=False" in repr(gn)
    classe = next(
        c
        for _, c in inspect.getmembers(normalization, inspect.isclass)
        if "num_features deve" in inspect.getsource(c.__init__)
    )
    with pytest.raises(ValueError, match="num_features"):
        classe(0)
    assert "affine=" in repr(classe(3))
