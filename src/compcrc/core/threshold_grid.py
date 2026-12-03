"""Compact D_alloc grids with explicit linear quantiles and boundary values."""

from math import floor

from compcrc.core.routing import _three
from compcrc.core.stage import _confidences

REJECT_ALL_THRESHOLD = 1.0 + 1e-12


def threshold_grid(confidences, *, grid_size):
    values = sorted(_confidences(confidences, "confidences"))
    if type(grid_size) is not int or grid_size < 2:
        raise ValueError("grid_size must be an integer >= 2")
    unique = sorted(set(values))
    if len(unique) > grid_size:
        unique = []
        for i in range(grid_size):
            position = (len(values) - 1) * i / (grid_size - 1)
            left = floor(position)
            fraction = position - left
            right = min(left + 1, len(values) - 1)
            unique.append(values[left] + fraction * (values[right] - values[left]))
    return tuple(sorted(set((*unique, 0.0, 1.0, REJECT_ALL_THRESHOLD))))


def threshold_grids(confidences, *, grid_size):
    return tuple(threshold_grid(stage, grid_size=grid_size)
                 for stage in _three(confidences, "confidences"))
