#!/usr/bin/env bash
# Run on the Linux server after reviewing its software / allocation policy.
# No sudo, driver installation, CUDA toolkit installation, or job submission.
set -euo pipefail

kit_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
python_bin="${PYTHON_BIN:-python3.11}"
if [[ "${1:-}" == "--help" ]]; then
  echo "Usage: bash toolkit/setup_server.sh [existing-python-executable]"
  echo "Default: PYTHON_BIN or python3.11. Supported: Python 3.10 through 3.12."
  exit 0
fi
if [[ $# -gt 1 ]]; then
  echo "Expected at most one existing Python executable." >&2
  exit 2
fi
if [[ $# -eq 1 ]]; then python_bin="$1"; fi
if [[ "$(uname -s)" != "Linux" ]]; then
  echo "This training environment is for Linux with an allocated NVIDIA GPU." >&2
  exit 2
fi
export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
if [[ -n "${PYTHON_BUILD_HEADERS:-}" ]]; then
  if [[ ! -f "$PYTHON_BUILD_HEADERS/python3.10/Python.h" ]]; then
    echo "Private CPython 3.10 headers were not found." >&2
    exit 2
  fi
  export CPPFLAGS="-I$PYTHON_BUILD_HEADERS -I$PYTHON_BUILD_HEADERS/python3.10 ${CPPFLAGS:-}"
fi
"$python_bin" -I -c 'import platform, sys; assert platform.python_implementation() == "CPython" and (3, 10) <= sys.version_info[:2] <= (3, 12), "Use existing CPython 3.10-3.12 (3.11 recommended)."'

venv_path="$kit_root/.venv-training"
if [[ -L "$venv_path" ]]; then
  echo "Refusing a symlink at $venv_path." >&2
  exit 2
fi
if [[ -e "$venv_path" && ! -f "$venv_path/pyvenv.cfg" ]]; then
  echo "$venv_path already exists without pyvenv.cfg; choose a clean kit directory." >&2
  exit 2
fi
"$python_bin" -I -m venv --without-pip "$venv_path"
venv_python="$venv_path/bin/python"
export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
# Some university Ubuntu installations omit ensurepip. Bootstrap pip only in
# this private venv, using PyPA's documented installer and the same pinned tools.
if ! "$venv_python" -I -m pip --version >/dev/null 2>&1; then
  "$venv_python" -I - "$kit_root" <<'PY'
import hashlib, json, pathlib, sys, urllib.request
root = pathlib.Path(sys.argv[1]).resolve()
reports = root / 'reports'
reports.mkdir(exist_ok=True)
url = 'https://bootstrap.pypa.io/get-pip.py'
with urllib.request.urlopen(url, timeout=60) as response:
    payload = response.read(8 * 1024 * 1024 + 1)
if len(payload) > 8 * 1024 * 1024:
    raise ValueError('Unexpectedly large pip bootstrap')
target = reports / 'get-pip.py'
target.write_bytes(payload)
(reports / 'pip-bootstrap-source.json').write_text(json.dumps({
    'url': url, 'sha256': hashlib.sha256(payload).hexdigest(),
    'bytes': len(payload), 'scope': '.venv-training only',
}, indent=2) + '\n')
PY
  "$venv_python" -I "$kit_root/reports/get-pip.py" --isolated --no-cache-dir \
    --index-url https://pypi.org/simple \
    'pip==25.1.1' 'setuptools==80.9.0' 'wheel==0.45.1'
fi
# CUDA runtime libraries are provided by these wheels. The server must already
# have a compatible NVIDIA driver. Do not change the university's driver.
"$venv_python" -I -m pip --isolated install --no-cache-dir --upgrade 'pip==25.1.1' 'setuptools==80.9.0' 'wheel==0.45.1'
"$venv_python" -I -m pip --isolated install --no-cache-dir --index-url https://download.pytorch.org/whl/cu118 \
  'torch==2.5.1+cu118' 'torchaudio==2.5.1+cu118'
"$venv_python" -I -m pip --isolated install --no-cache-dir -r "$kit_root/toolkit/requirements-train.txt"
"$venv_python" -I -m pip --isolated check
echo "Isolated environment ready: $venv_path"
echo "No training was started. Use your site's approved allocation method."
echo "First review: .venv-training/bin/python toolkit/run_training.py --smoke --check-only"
