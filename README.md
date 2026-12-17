# ML Drift Detection Monitor

A small, dependency-free Python library that compares a **reference window**
against a **current window** of ML features and reports how much each feature
has drifted, with configurable alert thresholds and severity levels
(`stable` / `warning` / `critical`). Everything is implemented from scratch
using only the Python standard library — no numpy, no scipy.

> **Synthetic-data note:** the demo and every number quoted in this README
> come from seeded **synthetic sample data** generated in
> `drift_monitor/demo.py`. They describe only that synthetic sample, not any
> real system, dataset, or production traffic.

## What it computes

For each **numeric** feature:

- **Population Stability Index (PSI)** — reference-quantile bins (10 by
  default, duplicates removed), `sum((actual - expected) * ln(actual / expected))`,
  with proportions clipped at `1e-4` so empty bins stay finite.
- **Two-sample Kolmogorov–Smirnov statistic** — maximum gap between the two
  empirical CDFs, implemented from scratch (statistic only, no p-value).
- **Mean shift in pooled-standard-deviation units** (Cohen's-d-style scaling),
  plus mean difference, population standard deviations, and std ratio.

For each **categorical** feature:

- **Total variation distance (TVD)** between the category shares.
- **Categorical PSI** over the union of categories.
- **New categories** appearing in the current window and **missing
  categories** that disappeared, plus the largest single-category share change.

Each metric is classified against configurable warning/critical thresholds;
a feature's severity is the worst of its metrics, and the report's overall
severity is the worst feature. Reports render as plain text, Markdown, or
JSON, and always carry a `data_label` stating where the data came from.

Default thresholds (common monitoring starting points, fully overridable —
the right values depend on the feature and window size):

| Metric | Warning ≥ | Critical ≥ |
|---|---:|---:|
| PSI | 0.10 | 0.25 |
| KS statistic | 0.10 | 0.20 |
| Mean shift (pooled std) | 0.50 | 1.00 |
| TVD | 0.10 | 0.25 |

## Architecture

```mermaid
flowchart LR
    REF[Reference window<br/>feature -> values] --> MON[DriftMonitor.compare]
    CUR[Current window<br/>feature -> values] --> MON
    THR[DriftThresholds<br/>warning / critical] --> MON
    MON -->|numeric feature| NUM[PSI quantile bins<br/>KS statistic<br/>mean shift / pooled std]
    MON -->|categorical feature| CAT[TVD + categorical PSI<br/>new / missing categories]
    NUM --> SEV[Severity classification<br/>stable / warning / critical]
    CAT --> SEV
    SEV --> REP[DriftReport]
    REP --> TXT[to_text]
    REP --> MD[to_markdown]
    REP --> JSON[to_json]
```

- `drift_monitor/metrics.py` — the statistics, from scratch, with strict
  input validation (empty windows, NaN/infinity, booleans, and unhashable
  categories are rejected rather than silently producing numbers).
- `drift_monitor/monitor.py` — thresholds, severity classification,
  per-feature comparison, and the `DriftReport` renderers.
- `drift_monitor/demo.py` — the seeded synthetic sample data and demo entry
  point. The synthetic scenario plants one stable numeric feature, one
  strongly shifted and one mildly shifted numeric feature, a categorical mix
  change, and a brand-new category, so every code path is exercised.

Edge cases handled deliberately: identical distributions give ~0 drift;
constant features (a moved constant yields an infinite pooled-std shift,
rendered as `"inf"` in JSON to keep it strictly valid); single-value windows;
unseen categories; heavily tied numeric data (duplicate quantile edges are
dropped, yielding fewer bins).

## How to run

Requires Python 3.11+. No dependencies to install.

```bash
# Demo on the included seeded synthetic sample data
python -m drift_monitor.demo

# Test suite (57 tests)
python -m unittest discover -s tests -v
```

## Example usage

```python
from drift_monitor import DriftMonitor, DriftThresholds

monitor = DriftMonitor(
    thresholds=DriftThresholds(psi_warning=0.1, psi_critical=0.25),
    data_label="user-supplied data",  # label synthetic data as synthetic
)
report = monitor.compare(
    reference={"age": [31, 42, 55, 38], "device": ["mobile", "desktop", "mobile", "tablet"]},
    current={"age": [33, 47, 61, 40], "device": ["mobile", "mobile", "tablet", "mobile"]},
)
print(report.to_text())       # or report.to_markdown() / report.to_json()
print(report.overall_severity, [f.name for f in report.alerting_features])
```

Numeric-coded categories can be pinned with
`feature_types={"tier": "categorical"}`; otherwise the kind is inferred and
mixed-type features are rejected.

## Demo output (synthetic sample data)

Real captured output of `python -m drift_monitor.demo` on the seeded
**synthetic sample data** (seed 42, 500 synthetic rows per window):

```text
Demo on synthetic sample data only -- not real measurements.
Seed 42, 500 synthetic rows per window.

ML drift report
Data: synthetic sample data (seeded, generated in drift_monitor/demo.py)
Overall severity: critical
Features: 5 (3 critical, 1 warning, 1 stable)

[CRITICAL] device_type (categorical, n_reference=500, n_current=500)
    TVD 0.2340 (warning), PSI 0.2554 (critical)
    largest category shift: 'mobile' +0.2340 share
[CRITICAL] signup_channel (categorical, n_reference=500, n_current=500)
    TVD 0.1440 (warning), PSI 1.0693 (critical)
    largest category shift: 'partner' +0.1440 share
    new categories in current: 'partner'
[CRITICAL] transaction_amount (numeric, n_reference=500, n_current=500)
    mean 117.6686 -> 165.2817 (diff +47.6131, shift +1.4902 pooled std)
    std  31.0952 -> 32.7206 (ratio 1.0523)
    PSI 1.9947 (critical), KS 0.5660 (critical), mean shift (critical)
[WARNING] session_minutes (numeric, n_reference=500, n_current=500)
    mean 17.8644 -> 19.6868 (diff +1.8224, shift +0.3764 pooled std)
    std  4.7197 -> 4.9513 (ratio 1.0491)
    PSI 0.1517 (warning), KS 0.1560 (warning), mean shift (stable)
[STABLE] account_age_days (numeric, n_reference=500, n_current=500)
    mean 737.4115 -> 739.3361 (diff +1.9245, shift +0.0107 pooled std)
    std  179.6119 -> 180.2665 (ratio 1.0036)
    PSI 0.0395 (stable), KS 0.0380 (stable), mean shift (stable)
```

**Honest headline result (synthetic sample data only):** on the seeded
synthetic demo set, the monitor flags 3 of 5 synthetic features critical and
1 warning, while the planted-stable synthetic feature stays stable
(PSI 0.0395, KS 0.0380); the planted strong shift in the synthetic
`transaction_amount` feature measures PSI 1.9947, KS 0.5660, and a mean shift
of +1.4902 pooled std. These numbers describe the synthetic sample only and
are not evidence about any real model or dataset.

## Tests

57 `unittest` tests cover hand-computed PSI/KS/TVD/mean-shift examples,
identical distributions (~0 drift), empty and single-value windows, constant
features, unseen/missing categories, invalid thresholds and inputs, severity
boundaries, report contents (text/Markdown/JSON), and the seeded synthetic
demo. CI (`.github/workflows/ci.yml`) runs the suite and the synthetic demo
on Python 3.11 and 3.12 on every push and pull request.

## Limitations

- Univariate only: each feature is compared independently; correlation or
  multivariate drift, and prediction/label drift, are out of scope.
- The KS output is the statistic, not a p-value — with small windows a
  "critical" KS can still be sampling noise. Thresholds are heuristics and
  should be tuned per feature and window size.
- PSI depends on binning; reference-quantile bins with epsilon clipping are
  a reasonable default, not the only defensible choice. Very small windows
  make PSI noisy.
- Input is in-memory `dict[str, list]` windows; there is no streaming,
  persistence, scheduling, or alerting integration.
- Drift detection says a distribution changed, not why, and not whether the
  change hurts model quality.

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Akshaya Narayandas.
