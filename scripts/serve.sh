#!/usr/bin/env bash
# Run the API and compiled dashboard from the repository, using the active Python environment.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -z "${VIRTUAL_ENV:-}" && -x .venv/bin/python ]]; then
  source .venv/bin/activate
fi
if [[ "$(uname -s)" == Darwin ]]; then
  torch_lib=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/torch/lib")')
  export DYLD_FALLBACK_LIBRARY_PATH="$torch_lib${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}"
fi
export OMP_NUM_THREADS=1
exec python -m uvicorn urbanpulse.api:app --host 127.0.0.1 --port "${URBANPULSE_PORT:-8000}" --workers 1
