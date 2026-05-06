set -euo pipefail
canNdir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
binpython="${PYTHON_BIN:-python3}"
v_soc="${NPUBENCH_SOC_VERSION:-${SOC_VERSION:-}}"
if [[ -z "$v_soc" ]]; then
  echo "[build] missing SOC version;plesed set soc-v" >&2
  exit 1
fi
cd "$canNdir"
NPUBENCH_SOC_VERSION="$SOC_VERSION_VALUE" "$binpython" setup.py bdist_wheel
