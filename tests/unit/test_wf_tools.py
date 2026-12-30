from typing import get_args

import numpy as np
import pytest
import fftarray as fa

from matterwave import scalar_product, norm, normalize, expectation_value

@pytest.mark.parametrize("space", get_args(fa.Space))
def test_scalar_product_norm(space: fa.Space) -> None:
    dim = fa.dim("x", n = 4, d_pos = 1., pos_min = 0.3, freq_min = 0.7)
    arr = fa.coords_from_dim(dim, space).into_dtype("complex") * (0.1 + 4.2j)
    sn = scalar_product(arr, arr)
    n = norm(arr)
    np.testing.assert_almost_equal(np.imag(sn), 0.)
    np.testing.assert_almost_equal(np.real(sn), n)


@pytest.mark.parametrize("spaceA", get_args(fa.Space))
@pytest.mark.parametrize("spaceB", get_args(fa.Space))
def test_scalar_product_orth(spaceA: fa.Space, spaceB: fa.Space) -> None:
    x_dim = fa.dim_from_constraints("x", n=5, pos_middle=np.pi, pos_extent=2*np.pi, freq_middle=np.pi)
    y_dim = fa.dim_from_constraints("y", n=5, pos_middle=np.pi, pos_extent=2*np.pi, freq_middle=np.pi)
    x = fa.coords_from_dim(x_dim, spaceA)
    y = fa.coords_from_dim(y_dim, spaceB)
    arr1 = fa.sin(x) * fa.sin(y)
    arr2 = fa.cos(x) * fa.cos(y)
    sp = scalar_product(arr1, arr2)
    np.testing.assert_almost_equal(np.abs(sp), 0)


def _separable_wave_functions() -> tuple[fa.Array, fa.Array]:
    x_dim = fa.dim("x", n=8, d_pos=0.5, pos_min=-1.5, freq_min=-1.)
    y_dim = fa.dim("y", n=6, d_pos=0.8, pos_min=-2., freq_min=-0.625)
    x = fa.coords_from_dim(x_dim, "pos")
    y = fa.coords_from_dim(y_dim, "pos")
    psi_x = normalize(fa.exp(-(x - 0.4)**2) * fa.exp(1.5j * x))
    psi_y = normalize(fa.exp(-(y + 0.3)**2) * fa.exp(-0.7j * y))
    return psi_x, psi_y


@pytest.mark.parametrize("psi_space", get_args(fa.Space))
@pytest.mark.parametrize("op_space", get_args(fa.Space))
@pytest.mark.parametrize("op_dim", ["x", "y"])
def test_expectation_value_fewer_dims(psi_space: fa.Space, op_space: fa.Space, op_dim: str) -> None:
    psi_x, psi_y = _separable_wave_functions()
    psi_1d = psi_x if op_dim == "x" else psi_y
    psi_2d = (psi_x * psi_y).into_space(psi_space)
    op = fa.coords_from_arr(psi_1d, op_dim, op_space)**2 + 1.

    expected = expectation_value(psi_1d, op)
    np.testing.assert_almost_equal(expectation_value(psi_2d, op), expected)


def test_expectation_value_reordered_dims() -> None:
    psi_x, psi_y = _separable_wave_functions()
    op_x = fa.coords_from_arr(psi_x, "x", "pos") + 2.
    op_y = fa.coords_from_arr(psi_y, "y", "freq") + 3.
    op = op_y + op_x
    assert [dim.name for dim in op.dims] == ["y", "x"]

    expected = expectation_value(psi_x, op_x) + expectation_value(psi_y, op_y)
    np.testing.assert_almost_equal(expectation_value(psi_x * psi_y, op), expected)

