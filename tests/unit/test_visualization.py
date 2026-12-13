from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from lrrkit.visualization import (
    plot_condition_numbers,
    plot_eigenvalue_errors,
    plot_principal_angles,
    plot_residuals,
)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_plots_draw_the_given_numbers():
    reference = np.array([1.0, 5.0, 9.0])
    ax = plot_eigenvalue_errors(reference, {"a": reference * 1.001, "b": reference + 0.2})
    assert ax.get_ylabel().startswith("relative")
    assert len(ax.lines) == 2
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [1e-3] * 3, rtol=1e-6)

    ax = plot_eigenvalue_errors(reference, reference, label="only")
    assert len(ax.lines) == 1 and ax.lines[0].get_label() == "only"

    ax = plot_principal_angles({"exact": [1e-8, 1e-7], "partial": [0.0, np.pi / 4]})
    np.testing.assert_allclose(ax.lines[1].get_ydata(), [0.0, 45.0])
    assert ax.get_xlabel() == "principal angle index"

    ax = plot_residuals({"pairs": [1e-14, 0.0, 1e-10]})
    data = ax.lines[0].get_ydata()
    assert data[0] == 1e-14 and data[1] == 1e-14 and data[2] == 1e-10

    fig, ax = plt.subplots()
    out = plot_condition_numbers({"good": 12.0, "bad": np.inf}, ax=ax)
    assert out is ax and len(ax.patches) == 2
    assert ax.texts[0].get_text() == "inf"


def test_shape_mismatch_is_reported():
    with pytest.raises(ValueError, match="shape"):
        plot_eigenvalue_errors(np.ones(3), {"a": np.ones(2)})
