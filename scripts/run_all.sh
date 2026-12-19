#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m drift_serving_lab.cli
python -m pytest -q
