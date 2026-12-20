#!/usr/bin/env bash
# kuresampler2 の test 環境を uv sync で作って pytest を実行する (Python 3.14, .python-version)。
# 前提: ../nnsvs ../pyllsm2 ../PyWavTool が隣にある。nnsvs は変更しない。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
root=$(cd .. && pwd)
export TMPDIR="$root/.temp"
mkdir -p "$TMPDIR"
# C 拡張 (pyllsm2) の build 用。並列度は控えめに。
[ -f "$root/tools/env.sh" ] && . "$root/tools/env.sh"
export MAX_JOBS=4 CMAKE_BUILD_PARALLEL_LEVEL=4

uv sync

# hnsep モデルは git 管理外。無ければ release (models.7z) から取得する必要がある。
if [ ! -f models/hnsep/vr/model.pt ]; then
  echo "models/hnsep/vr/model.pt がありません。https://github.com/openhachimi/hifisampler/releases (v0.1.2 の models.7z) から展開してください。" >&2
  exit 1
fi

PYTHONPATH="$PWD" uv run pytest -q tests -p no:cacheprovider "$@"
