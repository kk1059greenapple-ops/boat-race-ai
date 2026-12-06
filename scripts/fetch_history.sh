#!/bin/bash
# 過去データ（Boatrace Open API の results / programs / previews と turnmark のオッズ）を
# data/raw/ に sparse checkout で取得・更新する。GitHub からの取得なので boaters には負担をかけない。
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw
cd data/raw

fetch() {  # $1=owner/repo  $2...=sparse パターン
  local repo=$1; shift
  local dir=${repo//\//__}
  if [ ! -d "$dir" ]; then
    git clone --depth 1 --filter=blob:none --no-checkout --branch gh-pages "https://github.com/$repo.git" "$dir"
    git -C "$dir" sparse-checkout set --no-cone "$@"
    git -C "$dir" checkout gh-pages
  else
    git -C "$dir" sparse-checkout set --no-cone "$@"
    git -C "$dir" pull --depth 1 --ff-only || git -C "$dir" fetch --depth 1 origin gh-pages && git -C "$dir" reset --hard origin/gh-pages
  fi
}

for r in results programs previews; do
  fetch "boatraceopenapi/$r" 'docs/v2/2024/202412*.json' 'docs/v2/2025/*.json' 'docs/v2/2026/*.json'
done
fetch "turnmark/api" 'docs/v1/2026/*.json'
