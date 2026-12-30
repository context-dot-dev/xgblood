#!/usr/bin/env node
const { spawnSync } = require('node:child_process')
const { version } = require('./package.json')
const python = process.env.XGBLOOD_PYTHON || 'python3.12'
const install = `Install "xgblood[verify]==${version}" in CPython 3.12 and set XGBLOOD_PYTHON to its executable.`

if (!(process.platform === 'linux' && process.arch === 'x64' ||
      process.platform === 'darwin' && process.arch === 'arm64')) {
  console.error('Requires Linux x64 (glibc 2.34+) or Apple silicon (macOS 15+).')
  process.exit(1)
}

// Isolated mode keeps local modules and PYTHONPATH out of the import path.
const check = spawnSync(python, ['-I', '-c', `
import sys
from importlib.metadata import version
if sys.version_info[:2] != (3, 12) or version("xgblood") != sys.argv[1]:
    sys.exit(1)
import xgblood
`, version], { encoding: 'utf8' })
if (check.status !== 0) {
  console.error(check.error?.message || check.stderr.trim() || 'Wrong Python or XGBlood version.')
  console.error(install)
  process.exit(1)
}
const result = spawnSync(python, ['-I', '-m', 'xgblood.cli', ...process.argv.slice(2)], { stdio: 'inherit' })
if (result.error) console.error(result.error.message)
process.exitCode = result.status ?? 1
