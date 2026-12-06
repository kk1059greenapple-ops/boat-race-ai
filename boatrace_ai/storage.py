"""Firebase Realtime Database への保存（新アプリ専用の場所 v2/ の下だけ）。

既存アプリが使う場所（users など）には読み書きしない：パスが v2/ で始まらない時はエラーにする。
URL とシークレットは st.secrets["firebase"]["url"] / ["secret"]（GitHub Actions では環境変数）から渡す。
"""
from __future__ import annotations

import json
import os

import requests

ROOT_PREFIX = "v2/"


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

    def get(self, path: str):
        r = requests.get(self._u(path), params={"auth": self.secret}, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def put(self, path: str, value) -> None:
        r = requests.put(self._u(path), params={"auth": self.secret}, data=json.dumps(value, ensure_ascii=False).encode(),
                         timeout=self.timeout)
        r.raise_for_status()

    def delete(self, path: str) -> None:
        r = requests.delete(self._u(path), params={"auth": self.secret}, timeout=self.timeout)
        r.raise_for_status()


def exhibition_path(date: str, stadium: int, race_number: int) -> str:
    return f"v2/confirmed_exhibitions/{date}/{stadium:02d}/{race_number:02d}"
