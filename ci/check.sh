#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 BLOOD=blood BLOOD_CC=clang
tools=$(mktemp -d)
trap 'rm -rf "$tools"' EXIT
python3 -m venv "$tools/bootstrap"
"$tools/bootstrap/bin/python" -m pip install uv==0.12.0
export PATH="$tools:$tools/bootstrap/bin:$PATH"
case "$(uname -sm)" in
  'Linux x86_64')
    platform=linux-x86_64
    digest=f2189452575967f00d754e8a9c67dc6a915f9d8e8110b65514dcf52547e20b7b
    tag=manylinux_2_34_x86_64
    ;;
  'Darwin arm64')
    platform=macos-arm64
    digest=c25990eff1787df0a1be04a66173f5f46c32d0c9c90766ec3b28a70d6f17d5c4
    tag=macosx_15_0_arm64
    export MACOSX_DEPLOYMENT_TARGET=15.0
    brew list libomp >/dev/null || brew install libomp
    ;;
  *) exit 1 ;;
esac
curl -fsSL --retry 3 "https://github.com/anomalyco/blood/releases/download/v0.0.22/blood-0.0.22-$platform.tar.gz" -o "$tools/compiler"
echo "$digest  $tools/compiler" | shasum -a 256 -c -
tar xzf "$tools/compiler" -C "$tools"
uv venv --python 3.12
uv pip install -r requirements-inference.txt build==1.6.1 twine==7.0.0 bandit==1.9.4
source .venv/bin/activate
version=$(python -c 'import tomllib; print(tomllib.load(open("pyproject.toml","rb"))["project"]["version"])')
[[ $(node -p "require('./npm/package.json').version") == "$version" ]]
[[ -z ${RELEASE_TAG:-} || $RELEASE_TAG == "v$version" ]]
make verify verify-unseen
bandit -q -ll -r xgblood setup.py
clang --analyze -Xanalyzer -analyzer-output=text -Ibuild \
  -I"$(python -c 'import sysconfig; print(sysconfig.get_path("include"))')" \
  inference/arrays.c 2>"$tools/analysis" || { cat "$tools/analysis"; exit 1; }
cat "$tools/analysis"
! grep -q 'warning:' "$tools/analysis" || exit 1
if [[ $platform == linux* ]]; then
  export BLOOD_CPU=generic BLOOD_NO_RELR=1 BLOOD_DIRECT_LD=0
  uv pip install auditwheel==6.8.2 patchelf==0.19.3.0
  python -m build --wheel
  auditwheel repair --plat "$tag" -w dist dist/*-linux_x86_64.whl
else
  python -m build --wheel
fi
wheel="dist/xgblood-$version-cp312-cp312-$tag.whl"
twine check --strict "$wheel"
python inference/install_check.py "$wheel"
bash ci/launcher.sh "$wheel"
mkdir packages
cp "$wheel" packages/
if [[ $platform == linux* ]]; then
  mkdir tarball
  cp "dist/xgblood-$version.tgz" tarball/
fi
