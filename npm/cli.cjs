#!/usr/bin/env node
const { spawnSync } = require('node:child_process')
const { version } = require('./package.json')
const args = process.argv.slice(2)
const requirement = `xgblood[verify]==${version}`
const install = `Install "${requirement}" in a CPython 3.12 virtual environment and set XGBLOOD_PYTHON to its executable.`

if (!args.length || (args.length === 1 && ['--help', '-h'].includes(args[0]))) {
  console.log(`XGBlood ${version} — compare predictions and raw margins with XGBoost
Usage: xgblood {verify,bench} MODEL --data ROWS [--threads N] [--all-trees] [--missing VALUE]
Use trusted JSON or UBJSON and NumPy .npy or SciPy CSR .npz in training order.
bench verifies first, then times warm predictions.
Linux x64 glibc 2.34+ or macOS 15+ arm64 with libomp.
Without a matching installation, uv may download Python 3.12 and ${requirement}.
Set XGBLOOD_PYTHON to select an installed environment and disable fallback.`)
  process.exit(0)
}

if (!(process.platform === 'linux' && process.arch === 'x64' ||
      process.platform === 'darwin' && process.arch === 'arm64')) {
  console.error('Requires Linux x64 (glibc 2.34+) or Apple silicon (macOS 15+).')
  process.exit(1)
}

const python = process.env.XGBLOOD_PYTHON ?? 'python3.12'
if (!python) {
  console.error(install)
  process.exit(1)
}
// Isolated imports ignore modules in the current directory and PYTHONPATH.
const check = spawnSync(python, ['-I', '-c', `
import sys
from importlib.metadata import version
if sys.version_info[:2] != (3, 12) or version("xgblood") != sys.argv[1]:
    sys.exit(1)
import xgblood, xgboost, scipy
`, version], { encoding: 'utf8' })

let result
if (check.status === 0) {
  result = spawnSync(python, ['-I', '-m', 'xgblood.cli', ...args], { stdio: 'inherit' })
} else if (process.env.XGBLOOD_PYTHON !== undefined) {
  console.error(check.error?.message || check.stderr.trim() || 'Wrong Python or XGBlood version.')
  console.error(install)
  process.exit(1)
} else {
  result = spawnSync('uv', ['tool', 'run', '--isolated', '--no-config', '--no-build',
    '--python', '3.12', '--from', requirement, 'xgblood', ...args], {
    stdio: 'inherit', env: { ...process.env, PYTHONPATH: '', PYTHONNOUSERSITE: '1' }
  })
  if (result.error) console.error('Install uv for automatic setup.', install)
}
if (result.error) console.error(result.error.message)
process.exitCode = result.status ?? 1
