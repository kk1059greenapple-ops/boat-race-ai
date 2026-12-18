"""Firebase Realtime Database への保存（新アプリ専用の場所 v2/ の下だけ）。

既存アプリが使う場所（users など）には読み書きしない：パスが v2/ で始まらない時はエラーにする。
URL とシークレットは st.secrets["firebase"]["url"] / ["secret"]（GitHub Actions では環境変数）から渡す。
"""
from __future__ import annotations

import json
import os

import requests

ROOT_PREFIX = "v2/"


class StoreError(RuntimeError):
    """保存・読み込みの失敗（URL やシークレットは文に入れない）。"""


class FirebaseStore:
    def __init__(self, url: str, secret: str, timeout: float = 15):
        self.url = url.rstrip("/")
        self.secret = secret
        self.timeout = timeout

    @classmethod
    def from_env(cls) -> "FirebaseStore | None":
        url, secret = os.environ.get("FIREBASE_URL"), os.environ.get("FIREBASE_SECRET")
        return cls(url, secret) if url and secret else None

    def _u(self, path: str) -> str:
        path = path.strip("/") + "/"
        if not path.startswith(ROOT_PREFIX) or ".." in path:
            raise ValueError(f"v2/ の外には書けません: {path}")
        return f"{self.url}/{path.rstrip('/')}.json"

    def _send(self, method: str, path: str, **kw):
        """requests のエラー文には URL（?auth=シークレット）が入るので、そのまま外に出さない。"""
        url, err = self._u(path), None
        try:
            r = requests.request(method, url, params={"auth": self.secret}, timeout=self.timeout, **kw)
            if r.status_code < 400:
                return r
            err = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            err = type(e).__name__
        raise StoreError(f"Firebase とのやりとりに失敗しました（{err}）")

    def get(self, path: str):
        return self._send("GET", path).json()

    def put(self, path: str, value) -> None:
        self._send("PUT", path, data=json.dumps(value, ensure_ascii=False).encode())

    def delete(self, path: str) -> None:
        self._send("DELETE", path)


def exhibition_path(date: str, stadium: int, race_number: int) -> str:
    return f"v2/confirmed_exhibitions/{date}/{stadium:02d}/{race_number:02d}"
