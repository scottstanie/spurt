"""Check that native solvers are loaded only by workflows that need them."""

import subprocess
import sys

import numpy as np

from spurt.workflows.emcf._bulk_offset import _solve_int_offsets


def test_import_does_not_load_native_solvers() -> None:
    # Version discovery in a process with a different native runtime must be safe.
    code = """
import sys
import spurt

assert spurt.__version__
assert 'ortools.graph.python.min_cost_flow' not in sys.modules
assert 'ortools.linear_solver.pywraplp' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_integer_offsets_with_multiple_tiles() -> None:
    offsets, cost = _solve_int_offsets(
        np.array([[0, 1], [0, 2], [1, 2]]),
        np.array([0, 0, 0]),
        np.array([2, -1, -3]),
        np.array([10, 8, 7]),
    )
    np.testing.assert_array_equal(offsets, [0, 2, -1])
    assert cost == 0
