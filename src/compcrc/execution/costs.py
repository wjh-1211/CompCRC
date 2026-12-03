"""Relative model-call costs, never token billing or cache preparation costs."""

from dataclasses import dataclass
from math import fsum, isfinite

from compcrc.core.routing import _three
from compcrc.core.stage import _binary


def _price(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    value = float(value)
    if not isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"{name} must be {'positive' if positive else 'non-negative'} and finite")
    return value


@dataclass(frozen=True)
class CostModel:
    weights: tuple[float, float, float]
    basis: str

    def __post_init__(self):
        weights = tuple(_price(v, f"weights[{k}]", positive=True)
                        for k, v in enumerate(_three(self.weights, "weights")))
        if weights[0] != 1.0:
            raise ValueError("Relative costs must be normalized to L1=1")
        if not isinstance(self.basis, str) or not self.basis.strip():
            raise ValueError("Cost basis must identify the reference or pricing source")
        object.__setattr__(self, "weights", weights)

    @classmethod
    def from_prices(cls, input_prices, output_prices, *, output_weight, basis):
        inputs = tuple(_price(v, "input_price") for v in _three(input_prices, "input_prices"))
        outputs = tuple(_price(v, "output_price") for v in _three(output_prices, "output_prices"))
        multiplier = _price(output_weight, "output_weight")
        effective = tuple(_price(i + multiplier * o, "effective_price", positive=True)
                          for i, o in zip(inputs, outputs))
        return cls(tuple(value / effective[0] for value in effective), basis)

    @classmethod
    def from_config(cls, config):
        # Published rounded weights are the experiment's adopted cost units.
        return cls(tuple(config.values["cost_reference"]), config.values["cost_model"]["basis"])

    def query_costs(self, arrive):
        stages = tuple(_binary(xs, "arrive") for xs in _three(arrive, "arrive"))
        if len({len(xs) for xs in stages}) != 1:
            raise ValueError("Arrival masks must have the same sample count")
        return tuple(fsum(weight for weight, called in zip(self.weights, calls) if called)
                     for calls in zip(*stages))
