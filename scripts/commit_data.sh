#!/bin/bash
# GitHub Actions から、指定したファイルだけをコミットして push する（他の処理と重なったら取り込み直して再試行）
set -uo pipefail
msg=$1; shift
id=(-c "user.name=github-actions[bot]" -c "user.email=41898282+github-actions[bot]@users.noreply.github.com")
git add -A -- "$@"
if git diff --cached --quiet; then echo "変更なし"; exit 0; fi
git "${id[@]}" commit -q -m "$msg"
for i in 1 2 3 4 5; do
  git "${id[@]}" pull -q --rebase origin "${GITHUB_REF_NAME:-main}" && git push -q origin "HEAD:${GITHUB_REF_NAME:-main}" && exit 0
  sleep $((i * 10))
done
echo "push できませんでした" >&2
exit 1
