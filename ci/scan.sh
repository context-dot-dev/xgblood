#!/usr/bin/env bash
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
curl -fsSL --retry 3 https://github.com/gitleaks/gitleaks/releases/download/v8.30.1/gitleaks_8.30.1_linux_x64.tar.gz -o "$tmp/tools.tar.gz"
echo "551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb  $tmp/tools.tar.gz" | sha256sum -c -
tar xzf "$tmp/tools.tar.gz" -C "$tmp" gitleaks
"$tmp/gitleaks" dir --redact=100 --no-banner .
