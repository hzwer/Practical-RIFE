#!/usr/bin/env bash
set -euo pipefail
benchmark_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
benchmark_python="${BENCHMARK_PYTHON:-python3}"
if [[ "${BENCHMARK_SKIP_INSTALL:-0}" != "1" ]]; then
  "$benchmark_python" -c 'import sys; assert (3,10) <= sys.version_info[:2] <= (3,11), "Use Python3.10 or3.11 for the pinned benchmark environment"'
  benchmark_venv="${BENCHMARK_WORKDIR:-$benchmark_root/.benchmark426}/venv"
  if [[ ! -x "$benchmark_venv/bin/python" ]]; then
    "$benchmark_python" -m venv "$benchmark_venv"
  fi
  benchmark_python="$benchmark_venv/bin/python"
  if [[ "$(uname -s)" == "Darwin" ]]; then
    "$benchmark_python" -m pip install --quiet torch==2.1.0 torchvision==0.16.0
  else
    "$benchmark_python" -m pip install --quiet torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cpu
  fi
  "$benchmark_python" -m pip install --quiet -r "$benchmark_root/benchmarks/requirements426.txt"
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export PYTHONPATH="$benchmark_root${PYTHONPATH:+:$PYTHONPATH}"
exec "$benchmark_python" "$benchmark_root/benchmarks/benchmark_426.py" "$@"
