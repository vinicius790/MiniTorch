"""Testes property-based opcionais; o extra ``dev`` instala Hypothesis.

Os exemplos são limitados e float64 para manter a suíte reproduzível e rápida.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("hypothesis", reason="instale minitorch[dev] para property tests")
from hypothesis import given, settings, strategies as st  # noqa: E402

from minitorch.autograd import gradcheck  # noqa: E402
from minitorch.tensor import Tensor  # noqa: E402


@st.composite
def _broadcast_cases(draw):
    rows = draw(st.integers(min_value=1, max_value=5))
    cols = draw(st.integers(min_value=1, max_value=5))
    left = draw(
        st.lists(
            st.floats(-3, 3, allow_nan=False, allow_infinity=False), min_size=rows, max_size=rows
        )
    )
    right = draw(
        st.lists(
            st.floats(-3, 3, allow_nan=False, allow_infinity=False), min_size=cols, max_size=cols
        )
    )
    return (
        np.asarray(left, dtype=np.float64).reshape(rows, 1),
        np.asarray(right, dtype=np.float64).reshape(1, cols),
    )


@settings(max_examples=50, deadline=None, derandomize=True)
@given(case=_broadcast_cases())
def test_broadcast_add_matches_numpy_for_generated_shapes(case):
    left, right = case
    actual = (Tensor(left) + Tensor(right)).data
    assert np.allclose(actual, left + right, rtol=1e-12, atol=1e-12)


@settings(max_examples=50, deadline=None, derandomize=True)
@given(
    rows=st.integers(min_value=1, max_value=6),
    cols=st.integers(min_value=1, max_value=6),
    axis=st.sampled_from([0, 1, None]),
)
def test_sum_and_mean_match_numpy_for_generated_shapes(rows, cols, axis):
    values = np.arange(rows * cols, dtype=np.float64).reshape(rows, cols) / 7.0
    tensor = Tensor(values)
    assert np.allclose(tensor.sum(axis=axis).data, values.sum(axis=axis))
    assert np.allclose(tensor.mean(axis=axis).data, values.mean(axis=axis))


@settings(max_examples=35, deadline=None, derandomize=True)
@given(
    values=st.lists(
        st.floats(-2.5, 2.5, allow_nan=False, allow_infinity=False), min_size=1, max_size=8
    )
)
def test_square_gradient_matches_closed_form_for_generated_values(values):
    x0 = np.asarray(values, dtype=np.float64)
    x = Tensor(x0, requires_grad=True)
    (x * x).sum().backward()
    assert np.allclose(x.grad, 2.0 * x0, rtol=1e-12, atol=1e-12)


@settings(max_examples=20, deadline=None, derandomize=True)
@given(
    values=st.lists(
        st.floats(-1.5, 1.5, allow_nan=False, allow_infinity=False), min_size=1, max_size=4
    )
)
def test_sine_gradient_passes_finite_difference_gradcheck(values):
    x = Tensor(np.asarray(values, dtype=np.float64), requires_grad=True)
    assert gradcheck(lambda z: z.sin().sum(), [x], eps=1e-6, atol=2e-5, rtol=2e-4)
