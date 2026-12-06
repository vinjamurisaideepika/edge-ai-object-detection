#!/usr/bin/env bash
# Runs the same lint and tests as CI, locally. Stops at the first failure.
#   ./check.sh
set -euo pipefail
cd "$(dirname "$0")"

echo ">> ruff"
ruff check .

echo ">> pytest (synthetic ONNX model, no download needed)"
python3 -m pytest -q

echo ">> all checks passed"
