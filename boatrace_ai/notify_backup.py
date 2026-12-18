"""Mac が止まっている時だけ、アプリ（Streamlit）が代わりに通知の見回りをする（2026-12-18 持ち主の指示。試し）。

- Mac の見回り（notify.py）は、毎回「生きている合図」と、その日の記録（知らせたレース・判定したレース）を GitHub の heartbeat ブランチに置く。
  合図が STALE_MIN 分より古くなったら Mac は止まっているとみなし、アプリが EVERY_MIN 分ごとに見回る。合図が戻ったらやめる。
  合図が読めない時は、Mac と2本同時にならないよう見回らない。
- 通知の条件・文は notify.run と同じ。ただし見るのは締切まで WINDOW_MIN 分以内のレースだけ（boaters を読む回数を減らす）。
- boaters に一度でも断られたら（403・429・503）、取り直さずにその日はやめて、Discord に1回だけ知らせる。
- アプリの記録は Firebase の v2/notify_backup/days/{日付}。Mac は Firebase を読めないので、Mac が戻った直後の1回だけ、
  アプリが知らせたばかりのレースを Mac がもう一度知らせることがある。
- アプリが起きている間だけ動く（しばらく誰も開かないと Streamlit がアプリを眠らせる）。
"""
from __future__ import annotations

import datetime as dt
import logging
import threading
import time

import requests

from . import discord, fetch
from . import notify as NT

JST = dt.timezone(dt.timedelta(hours=9))
HEARTBEAT_URL = f"https://raw.githubusercontent.com/{NT.GITHUB_REPO}/{NT.HEARTBEAT_BRANCH}/{NT.HEARTBEAT_FILE}"
PATH = "v2/notify_backup"
FIRST, LAST = dt.time(7, 0), dt.time(21, 40)     # Mac の見回りの時間と同じ
EVERY_MIN = 10
STALE_MIN = 15           # Mac は5分ごと。GitHub の表示が最大5分遅れるので、それより長く
WINDOW_MIN = 15          # 展示は締切15分前くらいに出る
THREAD = "notify-backup"

CONFIG: dict = {"store": None, "url": None}      # 画面を開くたびに Secrets の今の値を入れる
STATUS: dict = {"text": None, "at": None}        # 画面に出す今の様子
_MEM: dict[str, dict] = {}                       # 日付 → 記録（Firebase に書けなかった時も、2回知らせないため）
_LOCK = threading.Lock()
log = logging.getLogger("boatrace_ai.notify_backup")


def read_heartbeat() -> dict | None:
    """Mac の合図。読めない時は None。"""
    try:
        r = requests.get(HEARTBEAT_URL, timeout=15)
        return r.json() if r.status_code == 200 else None
    except (requests.RequestException, ValueError):
        return None


def mac_stopped(beat: dict, now: dt.datetime) -> bool:
    """朝は前の晩の合図しか無いので、7:00 から数える。"""
    start = now.replace(hour=FIRST.hour, minute=FIRST.minute, second=0, microsecond=0)
    return now - max(dt.datetime.fromisoformat(beat["at"]), start) > dt.timedelta(minutes=STALE_MIN)


class _Io:
    """notify.run に渡す、記録の読み書きと送り方。"""
    window = WINDOW_MIN

    def __init__(self, store, url: str, beat: dict):
        self.store, self.url, self.beat = store, url, beat

    def load(self, date: str) -> dict:
        st = _MEM.setdefault(date, {})
        mac = self.beat.get("state") if self.beat.get("date") == date else None
        for src in (self.store.get(f"{PATH}/days/{date}"), mac):
            for k in ("sent", "sent_manshu", "judged"):
                st.setdefault(k, {}).update({r: v for r, v in ((src or {}).get(k) or {}).items() if r not in st[k]})
            if src is not mac and (src or {}).get("stopped"):
                st["stopped"] = src["stopped"]
        return st

    def save(self, date: str, st: dict) -> None:
        self.store.put(f"{PATH}/days/{date}", st)

    def send(self, text: str) -> bool:
        return discord.send(self.url, text)


def patrol(store, url: str, now: dt.datetime) -> str:
    """1回分。画面に出す様子を返す。"""
    if not FIRST <= now.time() <= LAST:
        return "見回りの時間外です（7:00〜21:40）"
    beat = read_heartbeat()
    if not beat or not beat.get("at"):
        return "Mac の様子が分からないので、アプリは見回りをしていません"
    if not mac_stopped(beat, now):
        return "Mac が見回っています"
    io, date = _Io(store, url, beat), now.date().isoformat()
    if io.load(date).get("stopped"):
        return "ボーターズに断られたので、今日のアプリの見回りは止めています"
    with fetch.one_try():
        r = NT.run(now, io=io)
    if io.load(date).get("stopped"):
        return "ボーターズに断られたので、今日のアプリの見回りは止めました"
    return f"Mac が止まっているので、アプリが見回っています（判定 {r['checked']}レース・通知 {r['sent']}件）"


def _say_ready(store, url: str) -> None:
    """ウェブフックを登録した時に1回だけ、届くことを確かめる。"""
    if not store.get(f"{PATH}/ready") and discord.send(url, "【お知らせ】アプリから Discord に送る準備ができました。"
                                                            "Mac が止まっている時だけ、アプリが代わりに通知します。"):
        store.put(f"{PATH}/ready", dt.datetime.now(JST).isoformat(timespec="seconds"))


def _loop() -> None:
    slot, ready = None, False
    while True:
        store, url = CONFIG["store"], CONFIG["url"]
        now = dt.datetime.now(JST)
        this = int(now.timestamp() // (EVERY_MIN * 60))
        if store is not None and discord.valid(url) and this != slot:
            slot = this
            try:
                if not ready:
                    _say_ready(store, url)
                    ready = True
                STATUS.update(text=patrol(store, url, now), at=now)
            except Exception as e:  # noqa: BLE001  次の回でやり直す。文に URL が入ることがあるので種類だけ
                log.error("見回りに失敗：%s", type(e).__name__)
                STATUS.update(text=f"見回りでエラーが起きました。10分後にやり直します（{type(e).__name__}）", at=now)
        time.sleep(20)


def start(store, url: str | None) -> None:
    """画面を開くたびに呼ぶ。見回り役は、アプリ全体で1つだけ。"""
    CONFIG.update(store=store, url=url)
    if store is None or not discord.valid(url):
        return
    with _LOCK:
        if not any(t.name == THREAD for t in threading.enumerate()):
            threading.Thread(target=_loop, name=THREAD, daemon=True).start()


def status_text() -> str:
    if not CONFIG["url"]:
        return "Mac が止まった時の代わりの見回り：まだ使えません（Secrets に Discord のウェブフックがありません）"
    if not discord.valid(CONFIG["url"]):
        return "Mac が止まった時の代わりの見回り：使えません（Secrets のウェブフックの URL の形が違います）"
    if not STATUS["text"]:
        return "通知の見回り：準備中です"
    return f"通知の見回り：{STATUS['text']}（{STATUS['at']:%H:%M} 時点）"
