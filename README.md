# drift-serving-lab

A prediction service with drift monitoring, and an experiment that asks the uncomfortable question:
when the data shifts, which monitor notices, how fast, and how often does it cry wolf?

Real data (Air Quality UCI, 7,674 hourly sensor records), a real model, a FastAPI service with a
prediction log, and an injected sensor drift. No API keys, about 10 seconds to run.

## What is in here

- `service.py`: FastAPI app with `POST /predict`, `POST /feedback`, `GET /health` and `GET /drift`,
  backed by a `Pipeline` class that logs every prediction to SQLite and keeps rolling monitors.
- `model.py`: a gradient-boosted regressor over 14 features, trained on a chronological split
  (4,604 train / 1,535 validation / 1,535 held-out stream) with a versioned model store so a retrain
  is a promotion, not a silent overwrite.
- `drift.py`: three monitors. PSI and a two-sample KS test on feature distributions, and an error
  monitor that compares recent absolute error against the validation MAE. All three watch a rolling
  window of 200 requests.
- `experiment.py`: replays the held-out stream in time order. The first 600 requests are stationary
  and measure false alarms. Then one sensor is scaled by 2.5x, the way a degrading sensor scales its
  reading, and the harness records how many requests pass before each monitor fires.

## Measured results

| what | result |
| --- | --- |
| baseline validation MAE | 0.544 |
| stationary stream MAE | 0.474 |
| drifted stream MAE, before retrain | 0.752 (+59% against stationary) |
| drifted stream MAE, after retrain | 0.755 |
| error monitor: detection delay | 200 requests (one full window) |
| error monitor: false alarms on stationary traffic | 0 per 1,000 |
| PSI monitor: false alarms on stationary traffic | 1,000 per 1,000 |
| KS monitor: false alarms on stationary traffic | 1,000 per 1,000 |
| retrains triggered | 1 |

### What the numbers say

1. **The two distribution monitors are unusable on this data without a seasonal baseline.** They fire
   on every stationary request, because the daily cycle moves every feature: the window at 3 a.m. and
   the window at 3 p.m. are different distributions. A PSI or KS alarm here says "time passed", not
   "the model is in trouble". Their detection delay is reported as not measurable rather than as a
   flattering number.
2. **The label-based error monitor is the one that works.** Zero false alarms across the stationary
   period and an alarm 200 requests after the drift starts, which is the window length: the earliest
   moment a 200-request window can show a shifted error distribution.
3. **Retraining on drifted data did not recover accuracy.** MAE went from 0.752 to 0.755. Retraining
   on a stream where the sensor's scaling changed teaches the model the sensor's error, because the
   labels still reflect the true value. The fix is upstream, at the sensor or the feature pipeline,
   not at the model.
4. The drift is visible in accuracy at all: the model's error rose 59% on the drifted segment, so the
   damage is real and the label monitor catches it, one window late.

## Limits

- One dataset, one injected drift (a 2.5x scale on one sensor). A different drift shape, such as a
  slow creep, a label shift or a covariate change in a feature the model barely uses, could behave
  differently, and a single experiment does not establish a ranking of monitors.
- The label monitor needs labels, and the experiment supplies them immediately. In production they
  arrive hours or days later, which is the real cost of that monitor and is not modelled here.
- The 200-request window is a choice, not a finding. Detection delay is bounded below by the window
  length by construction.
- No seasonal baseline was built, so the finding about PSI and KS is a finding about this naive
  implementation, not about those statistics in general. The obvious next step is a per-hour reference.
- The service is single-process with SQLite logging; it is a lab, not a deployment. No auth, no rate
  limits, no model registry.
- Retraining validates on the last fifth of the recent window, which is itself drifted. That is
  deliberate, to show what naive retraining does, but it is not a recommended policy.

## Reproduce

```bash
python -m pip install -e .
python -m drift_serving_lab.cli    # downloads the data, runs the stream, writes results/drift_report.json
python -m pytest -q                # 22 tests, offline
```

Serve it:

```bash
uvicorn "drift_serving_lab.service:create_app" --factory
```

The service needs a pipeline instance, so the CLI and the experiment construct it directly; the app
factory above is for wiring it to a trained model of your own.

## Layout

```
src/drift_serving_lab/
  data.py        download and parse Air Quality UCI, chronological split
  model.py       training, versioned model store
  drift.py       PSI, KS, feature monitor, error monitor
  service.py     FastAPI app, pipeline, SQLite prediction log
  experiment.py  stationary segment, injected drift, detection delay, false alarms, retrain
  cli.py         entry point
tests/           22 pytest tests
results/         drift_report.json
```

## Licence

MIT. The Air Quality UCI dataset belongs to its authors (Vito et al.) and is downloaded at run time.
