#!/usr/bin/env bash
# kuresampler2 の test 環境を .venv (Python 3.14, CPU torch) に作って pytest を実行する。
# onnxruntime の wheel が cp311-cp314 のみのため、root の Python 3.15 環境では使えない。
# 前提: ../nnsvs ../pyllsm2 ../PyWavTool が隣にある。nnsvs は変更しない。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
root=$(cd .. && pwd)
tmp="$root/.temp"
mkdir -p "$tmp"
export TMPDIR="$tmp"
echo 'setuptools<81' > "$tmp/constraints.txt"  # pyworld / pysptk が pkg_resources を使う

[ -d .venv ] || uv venv -p 3.14 .venv
# C 拡張 (pyllsm2) の build 用。並列度は控えめに。
[ -f "$root/tools/env.sh" ] && . "$root/tools/env.sh"
export MAX_JOBS=4 CMAKE_BUILD_PARALLEL_LEVEL=4

uv pip install -p .venv/bin/python -c "$tmp/constraints.txt" \
  --index-url https://pypi.org/simple \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match \
  aiohttp filelock numpy onnxruntime pyloudnorm pyyaml resampy ruamel-yaml scipy soundfile \
  torch h5py pyworld pytest pytest-asyncio \
  -e "$root/nnsvs" -e "$root/pyllsm2" -e "$root/PyWavTool"

# hnsep モデルは git 管理外。無ければ release (models.7z) から取得する必要がある。
if [ ! -f models/hnsep/vr/model.pt ]; then
  echo "models/hnsep/vr/model.pt がありません。https://github.com/openhachimi/hifisampler/releases (v0.1.2 の models.7z) から展開してください。" >&2
  exit 1
fi

PYTHONPATH="$PWD" .venv/bin/python -m pytest -q tests -p no:cacheprovider "$@"
