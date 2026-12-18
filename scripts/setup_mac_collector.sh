#!/bin/bash
# Mac で「1日中動く係」（boatrace_ai/runner.py）を設定する（2026-12-08：boaters が GitHub Actions を断るため）。
# - 7:00〜21:40 の20分ごとに通知の見回り／23:00〜7:00 にその日の分を取って成績を出す／残りの時間は過去1年分のオリジナル展示
#   boaters へは1本ずつ。過去分は5秒・その日の分は3秒あける（負担をかけない程度に）
# - 作業用のフォルダとは別に、~/Library/Application Support/boat-race-ai-collector にリポジトリを用意して動かす
# - 通知は GitHub の discord.yml に Discord へ送ってもらう（Mac に URL を置かない。gh コマンドのログインを使う）
# - 動いている間は Mac が自動でスリープしないようにする（caffeinate -i。ふたを閉じた時はスリープする）
# - 止まっても launchd が起こし直す（KeepAlive）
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
"$APP/venv/bin/pip" install -q -r "$APP/repo/requirements.txt"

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
    <string>boatrace_ai.runner</string>
    <string>--minutes</string>
    <string>1440</string>
  </array>
  <key>WorkingDirectory</key><string>$APP/repo</string>
  <key>EnvironmentVariables</key>
  <dict>
    <key>PATH</key><string>$HOME/.local/bin:/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin</string>
    <key>NOTIFY_VIA_GITHUB</key><string>1</string>
  </dict>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>300</integer>
  <key>RunAtLoad</key><true/>
  <key>StandardOutPath</key><string>$LOGDIR/original.log</string>
  <key>StandardErrorPath</key><string>$LOGDIR/original.log</string>
</dict>
</plist>
EOF
launchctl bootout "gui/$(id -u)" "$PLIST" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$PLIST"
echo "設定しました：1日中動く係（通知の見回り・その日の成績・過去1年分のオリジナル展示）を動かします"
echo "ログ：$LOGDIR/original.log"
