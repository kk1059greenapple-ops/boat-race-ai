"""Discord のウェブフックへ直接送る（アプリの代わりの見回り notify_backup.py 用）。Mac からは今までどおり discord.yml が送る。

URL は Streamlit の Secrets にだけ置く。公開リポジトリなので、URL をログ・エラーの文に出さない。
"""
from __future__ import annotations

import re
import time

import requests

LIMIT = 2000      # 1通の上限（文字）
TRIES = 3


def valid(url: str | None) -> bool:
    return bool(re.fullmatch(r"https://(\w+\.)?discord(app)?\.com/api/(v\d+/)?webhooks/\d+/[\w-]+/?", (url or "").strip()))


def split(text: str) -> list[str]:
    """行の区切りで LIMIT 文字以内に分ける。"""
    parts, cur = [], ""
    for line in text.split("\n"):
        for piece in [line[i:i + LIMIT] for i in range(0, len(line), LIMIT)] or [""]:
            joined = f"{cur}\n{piece}" if cur else piece
            if len(joined) > LIMIT:
                parts.append(cur)
                joined = piece
            cur = joined
    return [p for p in parts + [cur] if p.strip()]


def send(url: str, text: str) -> bool:
    """全部送れたら True。200 でもメッセージの番号が返らなければ失敗とみなす。"""
    if not valid(url):
        return False
    parts = split(text)
    return bool(parts) and all(_post(url.strip(), p) for p in parts)


def _post(url: str, content: str) -> bool:
    for _ in range(TRIES):
        try:
            r = requests.post(url, params={"wait": "true"}, json={"content": content, "allowed_mentions": {"parse": []}},
                              headers={"User-Agent": "boat-race-ai-notify/1.0"}, timeout=20)
            if r.status_code == 429:
                time.sleep(min(30.0, float(r.json().get("retry_after", 5))))
                continue
            return r.status_code < 300 and bool(r.json().get("id"))
        except (requests.RequestException, ValueError, AttributeError, TypeError):   # 文に URL が入るので出さない
            return False
    return False
