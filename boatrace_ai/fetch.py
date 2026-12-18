"""boaters-boatrace.com から1レース分のデータを取る（画面・毎晩の処理で共通）。

取得方法（2026-12-07 了承）：既存アプリと同じページの URL を開き、ページに埋め込まれた
<script id="__NEXT_DATA__"> の JSON（props.pageProps.initialApolloState）を読む。ブラウザは使わない。

  出走表        : /race/{場}/{日付}/{R}R/race-detail
  直前情報＋オリ展: /race/{場}/{日付}/{R}R/last-minute?last-minute-content=original-tenji
  3連単オッズ    : /race/{場}/{日付}/{R}R/odds?odds-content=3rentan

サイトに負担をかけないルール（指示書 3.5）：
- 同時に1本だけ。前のリクエストから最低2秒あける（同じプロセス内の全リクエストで共通）。
- 429 / 503 は 30秒→60秒→120秒… と待って取り直す。連続5回エラーで止めて、ログに残す。
- User-Agent に個人の研究用であることを書く。

空の値は 0 や 9.99 で埋めない（None のまま）。1周タイムと半周タイムは別の項目として持つ（第13章）。
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

import requests

from .codes import STADIUMS, WEATHER

BASE = "https://boaters-boatrace.com/race"
USER_AGENT = "boat-race-ai/0.1 (personal non-commercial research; max 1 request per 2 seconds)"
# 2秒は最低限。BOATRACE_MIN_INTERVAL でもっと長くできる（短くはできない）。
# 過去分のまとめ取りは 5秒・その日の分は 3秒あける（2026-12-08 持ち主の指示「負担をかけない程度に」。runner が指定）
MIN_INTERVAL = max(2.0, float(os.environ.get("BOATRACE_MIN_INTERVAL") or 2.0))
MAX_CONSECUTIVE_ERRORS = 5

log = logging.getLogger("boatrace_ai.fetch")


class FetchStopped(RuntimeError):
    """連続エラーで取得を止めた。"""


class Refused(FetchStopped):
    """サイトに断られた（403・429・503）。one_try の中だけで出る。"""


_mode = threading.local()


@contextmanager
def one_try():
    """この中（このスレッドだけ）では取り直さない。断られたらすぐ Refused。
    画面のボタンと共通の「連続エラー」にも数えない（見回りが断られても、画面の検索まで止めないため）。"""
    _mode.one_try = True
    try:
        yield
    finally:
        _mode.one_try = False


class PoliteClient:
    """1本ずつ・2秒以上あけて取りに行くクライアント（プロセス内で1つだけ使う）。"""

    _lock = threading.Lock()
    _last = 0.0
    _errors = 0

    def __init__(self, min_interval: float = MIN_INTERVAL):
        self.min_interval = min_interval
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self.requests_made = 0

    def get(self, url: str, timeout: float = 30) -> str:
        with PoliteClient._lock:
            wait = 30
            while True:
                if PoliteClient._errors >= MAX_CONSECUTIVE_ERRORS:
                    raise FetchStopped(f"連続{MAX_CONSECUTIVE_ERRORS}回エラーのため取得を止めました: {url}")
                gap = time.time() - PoliteClient._last
                if gap < self.min_interval:
                    time.sleep(self.min_interval - gap)
                status = None
                try:
                    r = self.session.get(url, timeout=timeout)
                    status = r.status_code
                except requests.RequestException as e:
                    log.warning("request error %s: %s", url, e)
                finally:
                    PoliteClient._last = time.time()
                    self.requests_made += 1
                if status == 200:
                    PoliteClient._errors = 0
                    return r.text
                if getattr(_mode, "one_try", False):
                    log.warning("HTTP %s %s（取り直さない）", status, url)
                    if status == 404:
                        raise FileNotFoundError(url)
                    if status in (403, 429, 503):
                        raise Refused(f"HTTP {status}")
                    raise requests.RequestException(f"HTTP {status}")
                PoliteClient._errors += 1
                log.warning("HTTP %s %s (連続エラー %d)", status, url, PoliteClient._errors)
                if status in (429, 503):
                    time.sleep(wait)
                    wait *= 2
                    continue
                if status == 404:
                    raise FileNotFoundError(url)
                if PoliteClient._errors >= MAX_CONSECUTIVE_ERRORS:
                    raise FetchStopped(f"連続{MAX_CONSECUTIVE_ERRORS}回エラーのため取得を止めました: {url}")
                time.sleep(5)


_client: PoliteClient | None = None


def client() -> PoliteClient:
    global _client
    if _client is None:
        _client = PoliteClient()
    return _client


# ------------------------------------------------------------------ JSON の取り出し
def apollo_state(html: str) -> dict:
    m = re.search(r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>', html, re.S)
    if not m:
        raise ValueError("__NEXT_DATA__ が見つかりません")
    return json.loads(m.group(1))["props"]["pageProps"].get("initialApolloState") or {}


def _deref(state: dict, obj):
    if isinstance(obj, dict) and "__ref" in obj:
        return state.get(obj["__ref"])
    return obj


def _race(state: dict) -> dict | None:
    for k, v in state.get("ROOT_QUERY", {}).items():
        if k.startswith("raceRoundDetail") and v:
            return _deref(state, v)
    return None


def race_url(date: str, stadium: int, race_number: int) -> str:
    return f"{BASE}/{STADIUMS[stadium][1]}/{date}/{race_number}R"


def _num(v):
    return None if v is None or v == "" else v


def _fl_count(v) -> int | None:
    m = re.search(r"(\d+)", str(v or ""))
    return int(m.group(1)) if m else None


CLASS_NUM = {"A1": 1, "A2": 2, "B1": 3, "B2": 4}
WEATHER_NUM = {v: k for k, v in WEATHER.items()}
WEATHER_NUM["曇"] = 2


def grade_number(g: str | None) -> int:
    g = (g or "").upper()
    for key, n in (("SG", 1), ("G1", 2), ("G2", 3), ("G3", 4)):
        if key in g:
            return n
    return 5


# ------------------------------------------------------------------ 各ページ
@dataclass
class Program:
    """出走表（レース当日に変わらない）。"""
    date: str
    stadium: int
    race_number: int
    closed_at: str | None
    grade: int
    grade_raw: str | None
    title: str | None          # シリーズ名（例：ステラアートカップ）
    subtitle: str | None       # レース名（例：予選・一般戦）
    distance: int | None
    entry_method: str | None   # sinnyuMethod（free / fixed など）
    day_number: int | None
    racers: list[dict] = field(default_factory=list)
    fetched_at: float = 0.0


def parse_program(state: dict, date: str, stadium: int, race_number: int) -> Program | None:
    race = _race(state)
    if not race:
        return None
    day = _deref(state, race.get("raceDay")) or {}
    setsu = _deref(state, day.get("setsu")) or {}
    info = _deref(state, race.get("beforeInfo")) or {}
    racers = []
    for ref in race.get("racers") or []:
        r = _deref(state, ref) or {}
        racers.append({
            "boat": r.get("boatNumber"), "racer_number": r.get("regN"), "racer_name": r.get("name"),
            "absent": bool(r.get("isAbsent")),
            "racer_class": CLASS_NUM.get(r.get("rank")), "class_raw": r.get("rank"),
            "branch_raw": r.get("shibu"), "age": _num(r.get("age")), "weight": _num(r.get("weight")),
            "f_count": _fl_count(r.get("F")), "l_count": _fl_count(r.get("L")),
            "avg_st": _num(r.get("startAvg")),
            "nat_win_rate": _num(r.get("winAll")), "nat_top2": _num(r.get("win2renAll")), "nat_top3": _num(r.get("win3renAll")),
            "loc_win_rate": _num(r.get("winLocal")), "loc_top2": _num(r.get("win2renLocal")), "loc_top3": _num(r.get("win3renLocal")),
            "motor_no": r.get("motorRegN"), "motor_top2": _num(r.get("motorWin2ren")), "motor_top3": _num(r.get("motorWin3ren")),
            "boat_no": r.get("boatRegN"), "boat_top2": _num(r.get("boatWin2ren")), "boat_top3": _num(r.get("boatWin3ren")),
        })
    racers.sort(key=lambda x: x["boat"] or 0)
    return Program(
        date=date, stadium=stadium, race_number=race_number,
        closed_at=race.get("deadlineTime"), grade=grade_number(race.get("raceGrade")), grade_raw=race.get("raceGrade"),
        title=setsu.get("title"), subtitle=race.get("title"), distance=info.get("shukaiLength"),
        entry_method=race.get("sinnyuMethod"), day_number=day.get("dayNumber"),
        racers=racers, fetched_at=time.time(),
    )


@dataclass
class Exhibition:
    """直前情報・オリジナル展示・気象・展示進入。"""
    date: str
    stadium: int
    race_number: int
    weather: dict
    boats: list[dict]
    original_status: str        # 4項目そろい / 半周 / 直線なし / 一部欠け / なし など（第13章）
    original_items: list[str]   # この場・このレースで値がある項目
    fetched_at: float = 0.0

    @property
    def has_exhibition(self) -> bool:
        return any(b.get("ex_time") is not None for b in self.boats)


ORIGINAL_ITEMS = [("isshu", "1周"), ("hanshu", "半周"), ("mawariashi", "回り足"), ("chokusen", "直線")]


def parse_exhibition(state: dict, date: str, stadium: int, race_number: int) -> Exhibition | None:
    race = _race(state)
    if not race:
        return None
    info = _deref(state, race.get("beforeInfo")) or {}
    wx = {
        "pv_wind": _num(info.get("windSpeed")), "pv_wind_dir": _num(info.get("windDirection")),
        "pv_wave": _num(info.get("waveHeight")), "pv_weather": WEATHER_NUM.get(info.get("weather")),
        "weather_raw": info.get("weather"), "pv_temp": _num(info.get("weatherDegree")),
        "pv_water_temp": _num(info.get("waterDegree")), "anteiban": info.get("isAnteiban"),
        "distance": info.get("shukaiLength"),
    }
    by_boat: dict[int, dict] = {}
    for ref in info.get("racers") or []:
        r = _deref(state, ref) or {}
        n = r.get("boatNumber")
        by_boat[n] = {
            "boat": n, "ex_course": _num(r.get("startSinnyu")), "ex_st": _num(r.get("startTenjiTime")),
            "ex_st_rank_site": r.get("startTenjiRank"), "ex_time": _num(r.get("tenjiTime")) or None,
            "ex_time_rank_site": r.get("tenjiRank"), "tilt": _num(r.get("tilt")),
            "ex_weight": _num(r.get("weight")) or None, "weight_adj": _num(r.get("weightAdjust")),
            "parts": r.get("partsExchange"), "propeller": r.get("pera"),
        }
    for ref in race.get("originalTenjis") or []:
        t = _deref(state, ref) or {}
        n = t.get("boatNumber")
        d = by_boat.setdefault(n, {"boat": n})
        # 空は None のまま。1周と半周は別の項目
        d["ot_isshu"] = _num(t.get("isshuTime")) or None
        d["ot_hanshu"] = _num(t.get("hanshuTime")) or None
        d["ot_mawariashi"] = _num(t.get("mawariashiTime")) or None
        d["ot_chokusen"] = _num(t.get("chokusenTime")) or None
    boats = [by_boat[k] for k in sorted(k for k in by_boat if k is not None)]
    status, items = original_status(boats)
    return Exhibition(date, stadium, race_number, wx, boats, status, items, time.time())


def original_status(boats: list[dict]) -> tuple[str, list[str]]:
    """レースごとに、オリジナル展示のどの項目がそろっているかを記録する（第13章）。

    - 全艇で値が無い項目は「その場・そのレースでは出ていない項目」（例：徳山の直線）として「〜なし」と書く。
    - 一部の艇だけ値が無い項目があれば「一部欠け」。
    - 1周が無く半周がある時は「半周」。1周と半周は混ぜない。
    戻り値：(状態, 値がある項目の一覧)
    """
    boats = [b for b in boats if not b.get("absent")]
    have = {k: [b.get(f"ot_{k}") is not None for b in boats] for k, _ in ORIGINAL_ITEMS}
    items = [label for k, label in ORIGINAL_ITEMS if any(have[k])]
    if not items:
        return "なし", items
    lap_key = "hanshu" if any(have["hanshu"]) and not any(have["isshu"]) else "isshu"
    parts = []
    if lap_key == "hanshu":
        parts.append("半周")
    core = [lap_key, "mawariashi", "chokusen"]
    labels = dict(ORIGINAL_ITEMS)
    missing_all = [labels[k] for k in core if not any(have[k])]
    partial = [k for k in core if any(have[k]) and not all(have[k])]
    if missing_all:
        parts.append("・".join(missing_all) + "なし")
    if partial:
        parts.append("一部欠け")
    if not parts:
        return "4項目そろい", items
    return "・".join(parts), items


def parse_odds(state: dict) -> dict[str, float]:
    """3連単オッズ {"1-2-3": 8.6, ...}。空・0 は入れない。"""
    for k, v in state.items():
        if k.startswith("CrawledOdds") and isinstance(v, dict):
            out = {}
            for kk, vv in v.items():
                m = re.fullmatch(r"_3t([1-6])([1-6])([1-6])", kk)
                if m and isinstance(vv, (int, float)) and vv > 0:
                    out[f"{m.group(1)}-{m.group(2)}-{m.group(3)}"] = float(vv)
            return out
    return {}


# ------------------------------------------------------------------ 取得（ボタンごとに必要なページだけ）
def fetch_program(date: str, stadium: int, race_number: int) -> Program | None:
    html = client().get(race_url(date, stadium, race_number) + "/race-detail")
    return parse_program(apollo_state(html), date, stadium, race_number)


def fetch_exhibition(date: str, stadium: int, race_number: int) -> Exhibition | None:
    html = client().get(race_url(date, stadium, race_number) + "/last-minute?last-minute-content=original-tenji")
    return parse_exhibition(apollo_state(html), date, stadium, race_number)


def fetch_odds(date: str, stadium: int, race_number: int) -> tuple[dict[str, float], float]:
    html = client().get(race_url(date, stadium, race_number) + "/odds?odds-content=3rentan")
    return parse_odds(apollo_state(html)), time.time()
