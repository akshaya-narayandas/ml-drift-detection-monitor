"""Drift metrics implemented from scratch using only the standard library.

Conventions used throughout this module:

* Numeric windows must be non-empty sequences of finite ``int``/``float``
  values.  Booleans, NaN, and infinities are rejected: silently accepting
  them would produce drift numbers that look precise but mean nothing.
* ``std_dev`` is the population standard deviation (dividing by ``n``),
  which is the natural descriptive statistic for a complete window of
  observed data.  The pooled standard deviation used for mean shift uses
  sample variances (dividing by ``n - 1``), following the usual pooled
  estimator; a single-value window contributes zero variance.
* PSI proportions are clipped at ``epsilon`` (default ``1e-4``) before the
  logarithm so that an empty bin yields a large but finite contribution
  instead of a math error.  Clipped proportions are not renormalised.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections import Counter
from collections.abc import Hashable, Iterable, Sequence

DEFAULT_EPSILON = 1e-4


def validate_numeric(values: Iterable[float], name: str = "values") -> list[float]:
    """Return ``values`` as a list of floats, rejecting unusable input.

    Raises:
        ValueError: if the window is empty or contains NaN/infinity.
        TypeError: if a value is not a real number (booleans included).
    """
    result: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(
                f"{name} must contain only int/float values, got {type(value).__name__}"
            )
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{name} must contain only finite values, got {value!r}")
        result.append(number)
    if not result:
        raise ValueError(f"{name} must not be empty")
    return result


def validate_categorical(
    values: Iterable[Hashable], name: str = "values"
) -> list[Hashable]:
    """Return ``values`` as a list, rejecting empty/unhashable/None input."""
    result: list[Hashable] = []
    for value in values:
        if value is None:
            raise ValueError(f"{name} must not contain None categories")
        if not isinstance(value, Hashable):
            raise TypeError(
                f"{name} categories must be hashable, got {type(value).__name__}"
            )
        result.append(value)
    if not result:
        raise ValueError(f"{name} must not be empty")
    return result


def mean(values: Sequence[float]) -> float:
    """Arithmetic mean of a non-empty numeric window."""
    numbers = validate_numeric(values)
    return math.fsum(numbers) / len(numbers)


def std_dev(values: Sequence[float]) -> float:
    """Population standard deviation (dividing by ``n``).

    A single-value or constant window has a standard deviation of 0.0.
    """
    numbers = validate_numeric(values)
    centre = math.fsum(numbers) / len(numbers)
    variance = math.fsum((x - centre) ** 2 for x in numbers) / len(numbers)
    return math.sqrt(variance)


def _sample_variance(numbers: list[float], centre: float) -> float:
    if len(numbers) < 2:
        return 0.0
    return math.fsum((x - centre) ** 2 for x in numbers) / (len(numbers) - 1)


def pooled_std(reference: Sequence[float], current: Sequence[float]) -> float:
    """Pooled standard deviation of two windows (sample-variance based).

    Returns 0.0 when both windows are constant (or single-valued), because
    there is no observed spread to pool.
    """
    ref = validate_numeric(reference, "reference")
    cur = validate_numeric(current, "current")
    ref_var = _sample_variance(ref, math.fsum(ref) / len(ref))
    cur_var = _sample_variance(cur, math.fsum(cur) / len(cur))
    denominator = len(ref) + len(cur) - 2
    if denominator <= 0:
        return 0.0
    pooled_variance = ((len(ref) - 1) * ref_var + (len(cur) - 1) * cur_var) / denominator
    return math.sqrt(pooled_variance)


def mean_shift_in_pooled_std(
    reference: Sequence[float], current: Sequence[float]
) -> float:
    """Mean difference expressed in pooled-standard-deviation units.

    This is Cohen's-d-style scaling: a shift of 1.0 means the current mean
    moved by one pooled standard deviation.  When both windows are constant
    the shift is 0.0 if the constants agree and signed infinity otherwise,
    since any move away from a constant is unbounded relative to the
    (zero) observed spread.
    """
    ref = validate_numeric(reference, "reference")
    cur = validate_numeric(current, "current")
    difference = (math.fsum(cur) / len(cur)) - (math.fsum(ref) / len(ref))
    pooled = pooled_std(ref, cur)
    if pooled == 0.0:
        if difference == 0.0:
            return 0.0
        return math.copysign(math.inf, difference)
    return difference / pooled


def psi_from_proportions(
    expected: Sequence[float],
    actual: Sequence[float],
    epsilon: float = DEFAULT_EPSILON,
) -> float:
    """Population Stability Index from two aligned proportion vectors.

    PSI = sum over bins of ``(actual - expected) * ln(actual / expected)``.
    Each proportion is clipped at ``epsilon`` before use (see module
    docstring).  Identical distributions give exactly 0.0.

    Raises:
        ValueError: on length mismatch, empty input, negative proportions,
            proportions that do not sum to approximately 1, or a
            non-positive epsilon.
    """
    if epsilon <= 0 or not math.isfinite(epsilon):
        raise ValueError("epsilon must be a positive finite number")
    if len(expected) != len(actual):
        raise ValueError("expected and actual must have the same number of bins")
    if not expected:
        raise ValueError("proportion vectors must not be empty")
    for label, vector in (("expected", expected), ("actual", actual)):
        for value in vector:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{label} proportions must be numbers")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{label} proportions must be finite and >= 0")
        if abs(math.fsum(vector) - 1.0) > 1e-6:
            raise ValueError(f"{label} proportions must sum to 1")
    total = 0.0
    for exp_p, act_p in zip(expected, actual):
        exp_clipped = max(float(exp_p), epsilon)
        act_clipped = max(float(act_p), epsilon)
        total += (act_clipped - exp_clipped) * math.log(act_clipped / exp_clipped)
    return total


def _quantile(sorted_values: list[float], q: float) -> float:
    """Linear-interpolation quantile of an already-sorted list."""
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = q * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[int(position)]
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def _bin_proportions(values: list[float], edges: list[float]) -> list[float]:
    counts = [0] * (len(edges) + 1)
    for value in values:
        counts[bisect_right(edges, value)] += 1
    return [count / len(values) for count in counts]


def psi_numeric(
    reference: Sequence[float],
    current: Sequence[float],
    bins: int = 10,
    epsilon: float = DEFAULT_EPSILON,
) -> float:
    """PSI for a numeric feature using reference-quantile bins.

    Bin edges are the ``bins - 1`` interior quantiles of the reference
    window (duplicates removed, so heavily tied data yields fewer bins).
    Values outside the reference range fall into the outermost bins.

    Constant reference: PSI is 0.0 if the current window is the same
    constant, otherwise it is computed on a two-bin split
    (equal-to-the-constant vs. different), which produces a large value.
    """
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 2:
        raise ValueError("bins must be an integer >= 2")
    ref = validate_numeric(reference, "reference")
    cur = validate_numeric(current, "current")

    if min(ref) == max(ref):
        constant = ref[0]
        same = sum(1 for value in cur if value == constant) / len(cur)
        if same == 1.0:
            return 0.0
        return psi_from_proportions([1.0, 0.0], [same, 1.0 - same], epsilon)

    sorted_ref = sorted(ref)
    edges: list[float] = []
    for i in range(1, bins):
        edge = _quantile(sorted_ref, i / bins)
        if not edges or edge > edges[-1]:
            edges.append(edge)
    expected = _bin_proportions(ref, edges)
    actual = _bin_proportions(cur, edges)
    return psi_from_proportions(expected, actual, epsilon)


def ks_statistic(reference: Sequence[float], current: Sequence[float]) -> float:
    """Two-sample Kolmogorov-Smirnov statistic, implemented from scratch.

    Returns the maximum absolute difference between the two empirical
    cumulative distribution functions, in ``[0, 1]``.  Identical samples
    give 0.0; samples with disjoint, ordered ranges give 1.0.  This is the
    statistic only -- no p-value is computed (see README limitations).
    """
    ref = sorted(validate_numeric(reference, "reference"))
    cur = sorted(validate_numeric(current, "current"))
    i = j = 0
    largest = 0.0
    # Walk the distinct observed values in order, advancing each ECDF past
    # every observation equal to the current value before comparing.
    while i < len(ref) or j < len(cur):
        if j >= len(cur) or (i < len(ref) and ref[i] <= cur[j]):
            value = ref[i]
        else:
            value = cur[j]
        while i < len(ref) and ref[i] == value:
            i += 1
        while j < len(cur) and cur[j] == value:
            j += 1
        difference = abs(i / len(ref) - j / len(cur))
        if difference > largest:
            largest = difference
    return largest


def categorical_proportions(
    reference: Sequence[Hashable], current: Sequence[Hashable]
) -> dict[Hashable, tuple[float, float]]:
    """Map each category in either window to (reference, current) share."""
    ref = validate_categorical(reference, "reference")
    cur = validate_categorical(current, "current")
    ref_counts = Counter(ref)
    cur_counts = Counter(cur)
    categories = sorted(set(ref_counts) | set(cur_counts), key=repr)
    return {
        category: (
            ref_counts.get(category, 0) / len(ref),
            cur_counts.get(category, 0) / len(cur),
        )
        for category in categories
    }


def total_variation_distance(
    reference: Sequence[Hashable], current: Sequence[Hashable]
) -> float:
    """Total variation distance between two categorical distributions.

    Half the sum of absolute proportion differences over the union of
    categories, in ``[0, 1]``.  0.0 means identical shares; 1.0 means the
    windows share no category at all.
    """
    proportions = categorical_proportions(reference, current)
    return 0.5 * math.fsum(abs(cur_p - ref_p) for ref_p, cur_p in proportions.values())


def psi_categorical(
    reference: Sequence[Hashable],
    current: Sequence[Hashable],
    epsilon: float = DEFAULT_EPSILON,
) -> float:
    """PSI for a categorical feature over the union of categories.

    Categories unseen in one window get proportion 0 there, which the
    epsilon clipping in :func:`psi_from_proportions` turns into a large
    but finite contribution.
    """
    proportions = categorical_proportions(reference, current)
    expected = [ref_p for ref_p, _ in proportions.values()]
    actual = [cur_p for _, cur_p in proportions.values()]
    return psi_from_proportions(expected, actual, epsilon)


def unseen_categories(
    reference: Sequence[Hashable], current: Sequence[Hashable]
) -> tuple[list[Hashable], list[Hashable]]:
    """Return (new in current, missing from current), each sorted by repr."""
    ref = validate_categorical(reference, "reference")
    cur = validate_categorical(current, "current")
    ref_set, cur_set = set(ref), set(cur)
    return (
        sorted(cur_set - ref_set, key=repr),
        sorted(ref_set - cur_set, key=repr),
    )
