"""Population Stability Index: how far today's values have moved from the reference.

Rule of thumb: below 0.1 stable, 0.1 to 0.2 some shift, above 0.2 a significant shift.
"""
import numpy as np

EPSILON = 1e-4  # an empty bin must not make the logarithm blow up


def make_reference(values, bins: int = 10) -> dict:
    """Bin edges from the reference values (quantiles) and the share of values per bin."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    edges = np.unique(np.quantile(values, np.linspace(0, 1, bins + 1)[1:-1]))
    return {"edges": edges.tolist(), "expected": shares(values, edges).tolist()}


def shares(values, edges) -> np.ndarray:
    """Share of values in each bin: (-inf, e0], (e0, e1], ..., (e_last, inf)."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    counts = np.bincount(np.digitize(values, edges, right=True), minlength=len(edges) + 1)
    return counts / max(len(values), 1)


def psi(reference: dict, values) -> float:
    expected = np.clip(np.asarray(reference["expected"]), EPSILON, None)
    actual = np.clip(shares(values, reference["edges"]), EPSILON, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))
