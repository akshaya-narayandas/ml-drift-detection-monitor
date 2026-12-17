"""Reference-vs-current drift comparison, severity levels, and reporting."""

from __future__ import annotations

import json
import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import IntEnum

from . import metrics


class Severity(IntEnum):
    """Alert severity for a metric or a whole feature. Ordered, so
    ``max()`` picks the worst severity across metrics."""

    STABLE = 0
    WARNING = 1
    CRITICAL = 2

    @property
    def label(self) -> str:
        return self.name.lower()


@dataclass(frozen=True)
class DriftThresholds:
    """Configurable warning/critical cut-offs for every metric.

    The defaults follow common monitoring practice (e.g. PSI below 0.1 is
    usually treated as stable, above 0.25 as a major shift).  They are
    starting points, not universal truths: the right values depend on the
    feature, window size, and cost of a false alarm, so every threshold
    can be overridden.  A metric at or above its critical threshold is
    critical; at or above warning (but below critical) it is a warning.
    """

    psi_warning: float = 0.1
    psi_critical: float = 0.25
    ks_warning: float = 0.1
    ks_critical: float = 0.2
    mean_shift_warning: float = 0.5
    mean_shift_critical: float = 1.0
    tvd_warning: float = 0.1
    tvd_critical: float = 0.25

    def __post_init__(self) -> None:
        pairs = (
            ("psi", self.psi_warning, self.psi_critical),
            ("ks", self.ks_warning, self.ks_critical),
            ("mean_shift", self.mean_shift_warning, self.mean_shift_critical),
            ("tvd", self.tvd_warning, self.tvd_critical),
        )
        for name, warning, critical in pairs:
            for label, value in (("warning", warning), ("critical", critical)):
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise TypeError(f"{name}_{label} threshold must be a number")
                if not math.isfinite(value) or value < 0:
                    raise ValueError(
                        f"{name}_{label} threshold must be finite and >= 0"
                    )
            if warning >= critical:
                raise ValueError(
                    f"{name}_warning ({warning}) must be < {name}_critical ({critical})"
                )


def classify(value: float, warning: float, critical: float) -> Severity:
    """Severity of a single non-negative metric value against thresholds."""
    if value >= critical:
        return Severity.CRITICAL
    if value >= warning:
        return Severity.WARNING
    return Severity.STABLE


def _json_number(value: float) -> float | str:
    """Keep JSON strictly valid: infinities become the strings inf/-inf."""
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return value


@dataclass(frozen=True)
class NumericFeatureDrift:
    """Drift measurements for one numeric feature."""

    name: str
    n_reference: int
    n_current: int
    reference_mean: float
    current_mean: float
    reference_std: float
    current_std: float
    mean_shift_pooled_std: float
    psi: float
    ks_statistic: float
    metric_severities: Mapping[str, Severity]
    kind: str = field(default="numeric", init=False)

    @property
    def mean_difference(self) -> float:
        return self.current_mean - self.reference_mean

    @property
    def std_ratio(self) -> float:
        """Current std / reference std; inf if spread appears from none."""
        if self.reference_std == 0.0:
            return 1.0 if self.current_std == 0.0 else math.inf
        return self.current_std / self.reference_std

    @property
    def severity(self) -> Severity:
        return max(self.metric_severities.values())

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "kind": self.kind,
            "severity": self.severity.label,
            "n_reference": self.n_reference,
            "n_current": self.n_current,
            "reference_mean": self.reference_mean,
            "current_mean": self.current_mean,
            "mean_difference": self.mean_difference,
            "reference_std": self.reference_std,
            "current_std": self.current_std,
            "std_ratio": _json_number(self.std_ratio),
            "mean_shift_pooled_std": _json_number(self.mean_shift_pooled_std),
            "psi": self.psi,
            "ks_statistic": self.ks_statistic,
            "metric_severities": {
                metric: severity.label
                for metric, severity in self.metric_severities.items()
            },
        }


@dataclass(frozen=True)
class CategoricalFeatureDrift:
    """Drift measurements for one categorical feature."""

    name: str
    n_reference: int
    n_current: int
    total_variation_distance: float
    psi: float
    proportions: Mapping[Hashable, tuple[float, float]]
    new_categories: tuple[Hashable, ...]
    missing_categories: tuple[Hashable, ...]
    metric_severities: Mapping[str, Severity]
    kind: str = field(default="categorical", init=False)

    @property
    def severity(self) -> Severity:
        return max(self.metric_severities.values())

    @property
    def largest_category_shift(self) -> tuple[Hashable, float]:
        """(category, signed proportion change) with the biggest move."""
        category, (ref_p, cur_p) = max(
            self.proportions.items(), key=lambda item: abs(item[1][1] - item[1][0])
        )
        return category, cur_p - ref_p

    def to_dict(self) -> dict:
        category, change = self.largest_category_shift
        return {
            "name": self.name,
            "kind": self.kind,
            "severity": self.severity.label,
            "n_reference": self.n_reference,
            "n_current": self.n_current,
            "total_variation_distance": self.total_variation_distance,
            "psi": self.psi,
            "proportions": {
                str(cat): {"reference": ref_p, "current": cur_p}
                for cat, (ref_p, cur_p) in self.proportions.items()
            },
            "new_categories": [str(cat) for cat in self.new_categories],
            "missing_categories": [str(cat) for cat in self.missing_categories],
            "largest_category_shift": {
                "category": str(category),
                "proportion_change": change,
            },
            "metric_severities": {
                metric: severity.label
                for metric, severity in self.metric_severities.items()
            },
        }


FeatureDrift = NumericFeatureDrift | CategoricalFeatureDrift


@dataclass(frozen=True)
class DriftReport:
    """Result of comparing every feature across two windows.

    ``data_label`` states where the data came from (for example
    ``"synthetic sample data (seeded)"`` for the demo) and is printed in
    every rendering so numbers are never separated from their provenance.
    Features are ordered worst-severity first, then by name.
    """

    features: tuple[FeatureDrift, ...]
    thresholds: DriftThresholds
    data_label: str = "user-supplied data"

    @property
    def overall_severity(self) -> Severity:
        return max(feature.severity for feature in self.features)

    def features_with_severity(self, severity: Severity) -> list[FeatureDrift]:
        return [f for f in self.features if f.severity == severity]

    @property
    def alerting_features(self) -> list[FeatureDrift]:
        """Features at warning or critical severity."""
        return [f for f in self.features if f.severity >= Severity.WARNING]

    def summary_counts(self) -> dict[str, int]:
        return {
            severity.label: len(self.features_with_severity(severity))
            for severity in Severity
        }

    def to_dict(self) -> dict:
        return {
            "data_label": self.data_label,
            "overall_severity": self.overall_severity.label,
            "summary_counts": self.summary_counts(),
            "thresholds": {
                "psi_warning": self.thresholds.psi_warning,
                "psi_critical": self.thresholds.psi_critical,
                "ks_warning": self.thresholds.ks_warning,
                "ks_critical": self.thresholds.ks_critical,
                "mean_shift_warning": self.thresholds.mean_shift_warning,
                "mean_shift_critical": self.thresholds.mean_shift_critical,
                "tvd_warning": self.thresholds.tvd_warning,
                "tvd_critical": self.thresholds.tvd_critical,
            },
            "features": [feature.to_dict() for feature in self.features],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)

    def _feature_lines(self, feature: FeatureDrift) -> list[str]:
        lines = [
            f"[{feature.severity.label.upper()}] {feature.name} ({feature.kind}, "
            f"n_reference={feature.n_reference}, n_current={feature.n_current})"
        ]
        if isinstance(feature, NumericFeatureDrift):
            lines.append(
                f"    mean {feature.reference_mean:.4f} -> {feature.current_mean:.4f} "
                f"(diff {feature.mean_difference:+.4f}, "
                f"shift {feature.mean_shift_pooled_std:+.4f} pooled std)"
            )
            lines.append(
                f"    std  {feature.reference_std:.4f} -> {feature.current_std:.4f} "
                f"(ratio {feature.std_ratio:.4f})"
            )
            lines.append(
                f"    PSI {feature.psi:.4f} ({feature.metric_severities['psi'].label}), "
                f"KS {feature.ks_statistic:.4f} "
                f"({feature.metric_severities['ks'].label}), "
                f"mean shift ({feature.metric_severities['mean_shift'].label})"
            )
        else:
            category, change = feature.largest_category_shift
            lines.append(
                f"    TVD {feature.total_variation_distance:.4f} "
                f"({feature.metric_severities['tvd'].label}), "
                f"PSI {feature.psi:.4f} ({feature.metric_severities['psi'].label})"
            )
            lines.append(
                f"    largest category shift: {category!r} {change:+.4f} share"
            )
            if feature.new_categories:
                lines.append(
                    "    new categories in current: "
                    + ", ".join(repr(c) for c in feature.new_categories)
                )
            if feature.missing_categories:
                lines.append(
                    "    categories missing from current: "
                    + ", ".join(repr(c) for c in feature.missing_categories)
                )
        return lines

    def to_text(self) -> str:
        counts = self.summary_counts()
        lines = [
            "ML drift report",
            f"Data: {self.data_label}",
            f"Overall severity: {self.overall_severity.label}",
            f"Features: {len(self.features)} "
            f"({counts['critical']} critical, {counts['warning']} warning, "
            f"{counts['stable']} stable)",
            "",
        ]
        for feature in self.features:
            lines.extend(self._feature_lines(feature))
        return "\n".join(lines)

    def to_markdown(self) -> str:
        counts = self.summary_counts()
        lines = [
            "# ML drift report",
            "",
            f"- Data: {self.data_label}",
            f"- Overall severity: **{self.overall_severity.label}**",
            f"- Features: {len(self.features)} "
            f"({counts['critical']} critical, {counts['warning']} warning, "
            f"{counts['stable']} stable)",
            "",
            "| Feature | Kind | Severity | Key metrics |",
            "|---|---|---|---|",
        ]
        for feature in self.features:
            if isinstance(feature, NumericFeatureDrift):
                key = (
                    f"PSI {feature.psi:.4f}, KS {feature.ks_statistic:.4f}, "
                    f"mean shift {feature.mean_shift_pooled_std:+.4f} pooled std"
                )
            else:
                key = (
                    f"TVD {feature.total_variation_distance:.4f}, "
                    f"PSI {feature.psi:.4f}"
                )
                if feature.new_categories:
                    key += ", new: " + ", ".join(
                        str(c) for c in feature.new_categories
                    )
            lines.append(
                f"| {feature.name} | {feature.kind} | "
                f"{feature.severity.label} | {key} |"
            )
        return "\n".join(lines)


def compare_numeric(
    name: str,
    reference: Sequence[float],
    current: Sequence[float],
    thresholds: DriftThresholds | None = None,
    bins: int = 10,
) -> NumericFeatureDrift:
    """Compute all numeric drift metrics for one feature."""
    limits = thresholds or DriftThresholds()
    ref = metrics.validate_numeric(reference, f"{name} reference")
    cur = metrics.validate_numeric(current, f"{name} current")
    psi = metrics.psi_numeric(ref, cur, bins=bins)
    ks = metrics.ks_statistic(ref, cur)
    shift = metrics.mean_shift_in_pooled_std(ref, cur)
    return NumericFeatureDrift(
        name=name,
        n_reference=len(ref),
        n_current=len(cur),
        reference_mean=metrics.mean(ref),
        current_mean=metrics.mean(cur),
        reference_std=metrics.std_dev(ref),
        current_std=metrics.std_dev(cur),
        mean_shift_pooled_std=shift,
        psi=psi,
        ks_statistic=ks,
        metric_severities={
            "psi": classify(psi, limits.psi_warning, limits.psi_critical),
            "ks": classify(ks, limits.ks_warning, limits.ks_critical),
            "mean_shift": classify(
                abs(shift), limits.mean_shift_warning, limits.mean_shift_critical
            ),
        },
    )


def compare_categorical(
    name: str,
    reference: Sequence[Hashable],
    current: Sequence[Hashable],
    thresholds: DriftThresholds | None = None,
) -> CategoricalFeatureDrift:
    """Compute all categorical drift metrics for one feature."""
    limits = thresholds or DriftThresholds()
    ref = metrics.validate_categorical(reference, f"{name} reference")
    cur = metrics.validate_categorical(current, f"{name} current")
    tvd = metrics.total_variation_distance(ref, cur)
    psi = metrics.psi_categorical(ref, cur)
    new_categories, missing_categories = metrics.unseen_categories(ref, cur)
    return CategoricalFeatureDrift(
        name=name,
        n_reference=len(ref),
        n_current=len(cur),
        total_variation_distance=tvd,
        psi=psi,
        proportions=metrics.categorical_proportions(ref, cur),
        new_categories=tuple(new_categories),
        missing_categories=tuple(missing_categories),
        metric_severities={
            "tvd": classify(tvd, limits.tvd_warning, limits.tvd_critical),
            "psi": classify(psi, limits.psi_warning, limits.psi_critical),
        },
    )


def _infer_kind(name: str, reference: Sequence, current: Sequence) -> str:
    values = list(reference) + list(current)
    if all(
        isinstance(v, (int, float)) and not isinstance(v, bool) for v in values
    ):
        return "numeric"
    if any(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
        raise TypeError(
            f"feature {name!r} mixes numeric and non-numeric values; "
            "pass feature_types to disambiguate"
        )
    return "categorical"


class DriftMonitor:
    """Compare a reference window against a current window, per feature.

    Args:
        thresholds: alert cut-offs; defaults to :class:`DriftThresholds`.
        bins: number of reference-quantile bins for numeric PSI.
        data_label: provenance string printed in every report.  Synthetic
            data must be labelled as such here.
    """

    def __init__(
        self,
        thresholds: DriftThresholds | None = None,
        bins: int = 10,
        data_label: str = "user-supplied data",
    ) -> None:
        if isinstance(bins, bool) or not isinstance(bins, int) or bins < 2:
            raise ValueError("bins must be an integer >= 2")
        if not data_label or not str(data_label).strip():
            raise ValueError("data_label must be a non-empty string")
        self.thresholds = thresholds or DriftThresholds()
        self.bins = bins
        self.data_label = data_label

    def compare(
        self,
        reference: Mapping[str, Sequence],
        current: Mapping[str, Sequence],
        feature_types: Mapping[str, str] | None = None,
    ) -> DriftReport:
        """Compare two ``{feature_name: values}`` windows.

        Both windows must contain exactly the same feature names.
        ``feature_types`` optionally pins a feature to ``"numeric"`` or
        ``"categorical"`` (useful for numeric-coded categories); otherwise
        the kind is inferred and mixed-type features are rejected.
        """
        if not reference:
            raise ValueError("reference window must contain at least one feature")
        missing = sorted(set(reference) - set(current))
        extra = sorted(set(current) - set(reference))
        if missing or extra:
            raise ValueError(
                f"feature mismatch: missing from current={missing}, "
                f"extra in current={extra}"
            )
        declared = dict(feature_types or {})
        unknown_declared = sorted(set(declared) - set(reference))
        if unknown_declared:
            raise ValueError(
                f"feature_types names unknown features: {unknown_declared}"
            )
        features: list[FeatureDrift] = []
        for name in reference:
            ref_values = reference[name]
            cur_values = current[name]
            kind = declared.get(name)
            if kind is None:
                kind = _infer_kind(name, ref_values, cur_values)
            elif kind not in ("numeric", "categorical"):
                raise ValueError(
                    f"feature {name!r} type must be 'numeric' or 'categorical', "
                    f"got {kind!r}"
                )
            if kind == "numeric":
                features.append(
                    compare_numeric(
                        name, ref_values, cur_values, self.thresholds, self.bins
                    )
                )
            else:
                features.append(
                    compare_categorical(name, ref_values, cur_values, self.thresholds)
                )
        features.sort(key=lambda f: (-int(f.severity), f.name))
        return DriftReport(
            features=tuple(features),
            thresholds=self.thresholds,
            data_label=self.data_label,
        )
