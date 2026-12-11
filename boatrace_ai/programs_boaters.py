"""出走表を boaters から取って、Open API の出走表の代わりにする（2026-12-11 持ち主の指示）。

Open API（GitHub 上の無料データ）の出走表が出ない日がある（2026-12-11、向こうの更新が止まった）。
その日は通知の見回りも、毎晩の成績も動けないので、boaters から取った出走表を Open API と同じ形にして使う。
  その日のレース一覧: /race/{日付}  今日の分だけ（CrawledRace の raceId = 日付 + 場2桁 + R2桁）。
                      ほかの日は Open API の直前情報・結果に載っているレース
  出走表            : /race/{場}/{日付}/{R}R/race-detail （fetch.fetch_program と同じ）
取り方のルールは fetch.py と同じ（1本ずつ・2秒以上あける）。Open API が出ていれば boaters には行かない。

保存先：data/nightly/{年}/{日付}/programs_boaters.json.gz
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
import logging
import os
import re
import unicodedata
from typing import Callable

from . import fetch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NIGHTLY = os.environ.get("BOATRACE_NIGHTLY_DIR", os.path.join(ROOT, "data", "nightly"))
JST = dt.timezone(dt.timedelta(hours=9))
FINAL = ("ok", "no_data")

log = logging.getLogger("boatrace_ai.programs_boaters")


def path(date: str) -> str:
    d = date.replace("-", "")
    return os.path.join(NIGHTLY, d[:4], d, "programs_boaters.json.gz")


def load(date: str) -> dict:
    if os.path.exists(path(date)):
        with gzip.open(path(date), "rt", encoding="utf-8") as f:
            return json.load(f)
    return {"date": date, "complete": False, "races": {}}


def save(date: str, raw: dict) -> None:
    os.makedirs(os.path.dirname(path(date)), exist_ok=True)
    with gzip.open(path(date) + ".tmp", "wt", encoding="utf-8") as f:
        json.dump(raw, f, ensure_ascii=False)
    os.replace(path(date) + ".tmp", path(date))


# ------------------------------------------------------------------ 読み取り
def parse_race_list(state: dict, date: str) -> list[tuple[int, int]]:
    """日付のページ → その日の (場, R)。前後の日のレースも載っているので、raceId の日付で選ぶ。"""
    out = set()
    for k, v in state.items():
        if not (k.startswith("CrawledRace:") and isinstance(v, dict)):
            continue
        m = re.fullmatch(r"(\d{4}-\d{2}-\d{2})(\d{2})(\d{2})", str(v.get("raceId") or ""))
        if m and m.group(1) == date:
            out.add((int(m.group(2)), int(m.group(3))))
    return sorted(out)


def _closed(s: str | None) -> str | None:
    """boaters の締切（2026-12-11T15:22:00+09:00）→ Open API の形（2026-12-11 15:22:00）。"""
    if not s:
        return None
    try:
        return dt.datetime.fromisoformat(s).astimezone(JST).strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        return s


def _nfkc(s: str | None) -> str | None:
    """Open API のレース名は半角（第24戦・7・B）。boaters は全角なのでそろえる。"""
    return unicodedata.normalize("NFKC", s) if s else s


def to_open_program(pg: fetch.Program) -> dict:
    """fetch.Program → Open API の programs の1レース（nightly.records_from_open が読む形）。"""
    return {
        "race_date": pg.date, "race_stadium_number": pg.stadium, "race_number": pg.race_number,
        "race_closed_at": _closed(pg.closed_at), "race_grade_number": pg.grade, "race_title": _nfkc(pg.title),
        "race_subtitle": _nfkc(pg.subtitle), "race_distance": pg.distance,
        "boats": [{
            "racer_boat_number": r["boat"], "racer_name": r.get("racer_name"), "racer_number": r.get("racer_number"),
            "racer_class_number": r.get("racer_class"), "racer_branch_number": None, "racer_age": r.get("age"),
            "racer_weight": r.get("weight"), "racer_flying_count": r.get("f_count"), "racer_late_count": r.get("l_count"),
            "racer_average_start_timing": r.get("avg_st"),
            "racer_national_top_1_percent": r.get("nat_win_rate"), "racer_national_top_2_percent": r.get("nat_top2"),
            "racer_national_top_3_percent": r.get("nat_top3"), "racer_local_top_1_percent": r.get("loc_win_rate"),
            "racer_local_top_2_percent": r.get("loc_top2"), "racer_local_top_3_percent": r.get("loc_top3"),
            "racer_assigned_motor_number": r.get("motor_no"), "racer_assigned_motor_top_2_percent": r.get("motor_top2"),
            "racer_assigned_motor_top_3_percent": r.get("motor_top3"), "racer_assigned_boat_number": r.get("boat_no"),
            "racer_assigned_boat_top_2_percent": r.get("boat_top2"), "racer_assigned_boat_top_3_percent": r.get("boat_top3"),
        } for r in pg.racers if r.get("boat")],
    }


def to_open_programs(raw: dict) -> dict:
    return {"programs": [rec["program"] for _, rec in sorted(raw["races"].items()) if rec.get("program")]}


# ------------------------------------------------------------------ 取得
def race_list(date: str) -> list[tuple[int, int]]:
    """その日のレース一覧。boaters の日付のページは、どの日付を付けても「今日」の一覧しか返さない（2026-12-11 確認）。
    今日なら boaters から、それ以外の日は Open API の直前情報・結果に載っているレースから。"""
    if date == dt.datetime.now(JST).date().isoformat():
        return parse_race_list(fetch.apollo_state(fetch.client().get(f"{fetch.BASE}/{date}")), date)
    from .nightly import open_api_json          # nightly が programs_boaters を読むので、ここで読む
    out = set()
    for kind in ("previews", "results"):
        out |= {(int(x["race_stadium_number"]), int(x["race_number"])) for x in (open_api_json(kind, date) or {}).get(kind, [])}
    return sorted(out)


def collect_day(date: str, keep_going: Callable[[], bool] = lambda: True,
                races: list[tuple[int, int]] | None = None) -> dict:
    """その日の全レースの出走表を取る。keep_going() が False になったら、取れた分を保存して止める。"""
    raw = load(date)
    if races is not None:
        raw["race_list"] = [list(x) for x in races]
    elif not raw.get("race_list"):
        raw["race_list"] = [list(x) for x in race_list(date)]
        save(date, raw)
    races = [tuple(x) for x in raw["race_list"]]
    for st, rn in races:
        k = f"{st:02d}-{rn:02d}"
        if raw["races"].get(k, {}).get("status") in FINAL:
            continue
        if not keep_going():
            break
        rec = {"fetched_at": dt.datetime.now(JST).isoformat(timespec="seconds")}
        try:
            pg = fetch.fetch_program(date, st, rn)
            if pg is None or not pg.racers:
                rec["status"] = "no_data"
            else:
                rec.update(status="ok", program=to_open_program(pg))
        except FileNotFoundError:
            rec["status"] = "no_data"
        except fetch.FetchStopped:
            save(date, raw)
            raise
        except Exception as e:  # noqa: BLE001  取れなかったレースは次回やり直す
            log.warning("%s %s: %s", date, k, e)
            rec.update(status="error", error=str(e)[:200])
        raw["races"][k] = rec
        if len(raw["races"]) % 10 == 0:
            save(date, raw)
    raw["complete"] = bool(races) and all(raw["races"].get(f"{s:02d}-{r:02d}", {}).get("status") in FINAL for s, r in races)
    save(date, raw)
    log.info("%s：boaters の出走表 %d/%d レース", date,
             sum(1 for r in raw["races"].values() if r.get("status") == "ok"), len(races))
    return raw


def load_programs(date: str) -> dict | None:
    """保存済みで、全レースそろっている boaters の出走表（Open API の形）。無ければ None。"""
    raw = load(date)
    return to_open_programs(raw) if raw.get("complete") else None
