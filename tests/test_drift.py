import numpy as np

from drift_serving_lab.drift import ErrorMonitor, FeatureMonitor, ks, psi


def test_psi_identical_distributions_is_near_zero():
    rng = np.random.default_rng(0)
    sample = rng.normal(size=500)
    assert psi(sample, sample.copy()) < 0.01


def test_psi_detects_a_shift():
    rng = np.random.default_rng(0)
    assert psi(rng.normal(size=500), rng.normal(loc=2.0, size=500)) > 0.2


def test_psi_handles_empty_input():
    assert psi(np.array([]), np.array([1.0])) == 0.0


def test_ks_identical_samples_has_large_p():
    rng = np.random.default_rng(1)
    sample = rng.normal(size=300)
    statistic, pvalue = ks(sample, sample.copy())
    assert statistic == 0.0 and pvalue == 1.0


def test_ks_detects_a_shift():
    rng = np.random.default_rng(1)
    statistic, _ = ks(rng.normal(size=300), rng.normal(loc=3.0, size=300))
    assert statistic > 0.5


def test_monitor_does_not_alarm_before_the_window_is_full():
    rng = np.random.default_rng(2)
    monitor = FeatureMonitor(reference={"x": rng.normal(size=100)}, window=50)
    for value in rng.normal(size=60):
        monitor.observe({"x": float(value)})
    assert not monitor.alarmed()[0]


def test_monitor_alarms_after_a_shift():
    rng = np.random.default_rng(3)
    monitor = FeatureMonitor(reference={"x": rng.normal(size=100)}, window=50)
    for value in rng.normal(size=100):
        monitor.observe({"x": float(value)})
    for value in rng.normal(loc=5.0, size=60):
        monitor.observe({"x": float(value)})
    assert monitor.alarmed()[0]


def test_error_monitor_waits_for_a_full_window():
    monitor = ErrorMonitor(baseline_mae=1.0, window=10)
    for _ in range(9):
        monitor.observe(5.0)
    assert not monitor.alarm()


def test_error_monitor_alarms_on_large_errors():
    monitor = ErrorMonitor(baseline_mae=1.0, window=10)
    for _ in range(10):
        monitor.observe(5.0)
    assert monitor.alarm()


def test_error_monitor_quiet_on_small_errors():
    monitor = ErrorMonitor(baseline_mae=1.0, window=10)
    for _ in range(10):
        monitor.observe(0.5)
    assert not monitor.alarm()
