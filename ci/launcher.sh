#!/usr/bin/env bash
set -euo pipefail
root=$PWD
wheel=$1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
(cd npm && npm pack --pack-destination ../dist)
cd "$tmp"
uv venv --python 3.12 env
export XGBLOOD_PYTHON="$tmp/env/bin/python"
uv pip install --python "$XGBLOOD_PYTHON" "$root/$wheel[verify]"
npm install --ignore-scripts --no-audit --no-fund "$root"/dist/*.tgz
npx --offline xgblood --help
"$XGBLOOD_PYTHON" "$root/ci/example.py"
mv test.npy 'rows $(touch injected).npy'
npx --offline xgblood verify model.json --data 'rows $(touch injected).npy'
test ! -e injected
if npx --offline xgblood verify absent.json --data missing.npy; then exit 1; fi
if XGBLOOD_PYTHON=/missing npx --offline xgblood --help; then exit 1; fi
if [[ ${BENCH:-false} == true ]]; then
  npx --offline xgblood bench model.json --data 'rows $(touch injected).npy'
fi
