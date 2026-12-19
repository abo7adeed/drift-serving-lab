"""Drift detectors: PSI, a two-sample KS test and an error monitor.

Each one answers a different question. PSI asks whether a feature's distribution
moved. KS asks the same with a statistical test and a p-value. The error monitor
asks whether the predictions got worse, which needs labels and therefore lags.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from .config import ERROR_MULTIPLIER, KS_P_THRESHOLD, PSI_THRESHOLD, WINDOW


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population stability index over quantile bins of the reference."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    if reference.size == 0 or current.size == 0:
        return 0.0
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if edges.size < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)
    ref_share = np.clip(ref_counts / max(1, ref_counts.sum()), 1e-6, None)
    cur_share = np.clip(cur_counts / max(1, cur_counts.sum()), 1e-6, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def ks(reference: np.ndarray, current: np.ndarray) -> tuple[float, float]:
    result = stats.ks_2samp(reference, current)
    return float(result.statistic), float(result.pvalue)


@dataclass
class FeatureMonitor:
    """PSI and KS on a rolling window, per feature."""

    reference: dict[str, np.ndarray]
    window: int = WINDOW
    psi_threshold: float = PSI_THRESHOLD
    ks_p_threshold: float = KS_P_THRESHOLD
    ks_stat_threshold: float = 0.2
    buffers: dict[str, list[float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.buffers = {name: [] for name in self.reference}

    def observe(self, row: dict[str, float]) -> None:
        for name, buffer in self.buffers.items():
            buffer.append(float(row[name]))
            if len(buffer) > 2 * self.window:
                buffer.pop(0)
        self._cached = self._compute()

    def scores(self) -> dict[str, dict[str, float]]:
        cached = getattr(self, "_cached", None)
        if cached is not None:
            return cached
        self._cached = self._compute()
        return self._cached

    def _compute(self) -> dict[str, dict[str, float]]:
        """Compare the current window with the window before it.

        Comparing against a fixed reference from the start of the stream does
        not work on this data: the daily cycle moves every feature, so a static
        reference is permanently "drifted" and the monitor alarms on every
        request. Comparing consecutive windows asks the question an on-call
        engineer actually has: has the last stretch moved away from the one
        before it?
        """
        out: dict[str, dict[str, float]] = {}
        for name, buffer in self.buffers.items():
            if len(buffer) < 2 * self.window:
                out[name] = {"psi": 0.0, "ks_p": 1.0, "ks_stat": 0.0}
                continue
            previous = np.asarray(buffer[: self.window], dtype=float)
            current = np.asarray(buffer[self.window:], dtype=float)
            statistic, pvalue = ks(previous, current)
            out[name] = {"psi": psi(previous, current), "ks_p": pvalue, "ks_stat": statistic}
        return out

    def alarmed(self) -> tuple[bool, str]:
        for name, values in self.scores().items():
            if values["psi"] > self.psi_threshold:
                return True, f"psi:{name}"
            if values["ks_stat"] > self.ks_stat_threshold:
                return True, f"ks:{name}"
        return False, ""

    def psi_alarm(self) -> bool:
        return any(values["psi"] > self.psi_threshold for values in self.scores().values())

    def ks_alarm(self) -> bool:
        """Alarm on the KS statistic, not the p-value.

        With a reference sample of thousands of rows, a p-value threshold fires
        on differences too small to matter, which is what the first run of this
        experiment showed. The statistic is a distance between distributions and
        does not grow with the reference size.
        """
        return any(values["ks_stat"] > self.ks_stat_threshold for values in self.scores().values())


@dataclass
class ErrorMonitor:
    """Compares recent absolute error against the validation MAE."""

    baseline_mae: float
    multiplier: float = ERROR_MULTIPLIER
    window: int = WINDOW
    errors: list[float] = field(default_factory=list)

    def observe(self, error: float) -> None:
        self.errors.append(abs(float(error)))
        if len(self.errors) > self.window:
            self.errors.pop(0)

    def alarm(self) -> bool:
        if len(self.errors) < self.window:
            return False
        return float(np.mean(self.errors)) > self.multiplier * self.baseline_mae
