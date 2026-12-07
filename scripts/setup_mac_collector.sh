#!/bin/bash
# Mac で「オリジナル展示を自動で取る係」を設定する（boatrace_ai/original.py）。
# - 作業用のフォルダとは別に、~/Library/Application Support/boat-race-ai-collector にリポジトリを用意して動かす
# - 30分ごとに起動し、まだ取っていない日があれば取って GitHub に送る（その日のレースは 23:00 以降）
# - 取得している間だけ、Mac が自動でスリープしないようにする（caffeinate -i。ふたを閉じた時はスリープする）
# - ログ：~/Library/Logs/boat-race-ai/original.log
# 止める時：bash scripts/setup_mac_collector.sh uninstall
set -euo pipefail
APP="$HOME/Library/Application Support/boat-race-ai-collector"
LABEL="com.boat-race-ai.original"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
LOGDIR="$HOME/Library/Logs/boat-race-ai"
REPO_URL="https://github.com/kk1059greenapple-ops/boat-race-ai.git"

if [ "${1:-}" = "uninstall" ]; then
  launchctl bootout "gui/$(id -u)" "$PLIST" 2>/dev/null || true
  rm -f "$PLIST"
  echo "止めました（データとリポジトリは $APP に残っています）"
  exit 0
fi

mkdir -p "$APP" "$LOGDIR" "$HOME/Library/LaunchAgents"
if [ ! -d "$APP/repo/.git" ]; then
  git clone -q "$REPO_URL" "$APP/repo"
fi
SRC="$(cd "$(dirname "$0")/.." && pwd)"
git -C "$APP/repo" config user.name "$(git -C "$SRC" config user.name)"
git -C "$APP/repo" config user.email "$(git -C "$SRC" config user.email)"
git -C "$APP/repo" pull -q --rebase origin main

PY=/opt/homebrew/opt/python@3.11/bin/python3.11
[ -x "$PY" ] || PY=$(command -v python3.11)
if [ ! -x "$APP/venv/bin/python" ]; then
  "$PY" -m venv "$APP/venv"
fi
"$APP/venv/bin/pip" install -q --upgrade pip
"$APP/venv/bin/pip" install -q "requests==2.34.2" "pandas==3.1.2" "pyarrow==26.0.1"

cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key>
  <array>
    <string>/usr/bin/caffeinate</string>
    <string>-i</string>
    <string>$APP/venv/bin/python</string>
    <string>-m</string>
    <string>boatrace_ai.original</string>
  </array>
  <key>WorkingDirectory</key><string>$APP/repo</string>
  <key>EnvironmentVariables</key>
  <dict><key>PATH</key><string>/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin</string></dict>
  <key>StartInterval</key><integer>1800</integer>
  <key>RunAtLoad</key><true/>
  <key>StandardOutPath</key><string>$LOGDIR/original.log</string>
  <key>StandardErrorPath</key><string>$LOGDIR/original.log</string>
</dict>
</plist>
EOF
launchctl bootout "gui/$(id -u)" "$PLIST" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$PLIST"
echo "設定しました：30分ごとに起動し、まだ取っていない日のオリジナル展示を取ります"
echo "ログ：$LOGDIR/original.log"
