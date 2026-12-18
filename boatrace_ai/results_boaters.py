"""その日の結果・払戻・3連単の確定オッズを boaters から取る（2026-12-08 持ち主の指示：成績は毎晩 23 時台に出す）。

Open API の結果は 23:25 ごろ、turnmark の確定オッズは翌朝にしか出ないため、当日の夜に成績を出すには boaters を使う。
  結果・払戻 : /race/{場}/{日付}/{R}R/race-result
  3連単オッズ: /race/{場}/{日付}/{R}R/odds?odds-content=3rentan（締切後は確定オッズ。当たりの目×100＝払戻を確かめた）
取り方のルールは fetch.py と同じ（1本ずつ・2秒以上あける）。オリジナル展示と同じ夜の流れ（original.py）の中で取る。

保存先：data/nightly/{年}/{日付}/results_boaters.json.gz
nightly.py はこれがそろっていれば、Open API の結果・turnmark のオッズの代わりに使う（形は Open API にそろえる）。
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
import logging
import os
import unicodedata
from typing import Callable

from . import fetch
from .codes import PLACE_STATUS, TECHNIQUE

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NIGHTLY = os.environ.get("BOATRACE_NIGHTLY_DIR", os.path.join(ROOT, "data", "nightly"))
JST = dt.timezone(dt.timedelta(hours=9))
FINAL = ("ok", "suspended", "no_data")       # これ以上取り直さない状態
PLACE_NUM = {v: k for k, v in PLACE_STATUS.items()}
TECH_NUM = {v: k for k, v in TECHNIQUE.items()}

log = logging.getLogger("boatrace_ai.results_boaters")


def path(date: str) -> str:
    d = date.replace("-", "")
    return os.path.join(NIGHTLY, d[:4], d, "results_boaters.json.gz")


def load(date: str) -> dict:
    if os.path.exists(path(date)):
        with gzip.open(path(date), "rt", encoding="utf-8") as f:
            return json.load(f)
    return {"date": date, "complete": False, "races": {}}


def load_complete(date: str) -> dict | None:
    raw = load(date)
    return raw if raw.get("complete") else None


def save(date: str, raw: dict) -> None:
    os.makedirs(os.path.dirname(path(date)), exist_ok=True)
    with gzip.open(path(date) + ".tmp", "wt", encoding="utf-8") as f:
        json.dump(raw, f, ensure_ascii=False)
    os.replace(path(date) + ".tmp", path(date))


# ------------------------------------------------------------------ 読み取り
def place_number(s) -> int | None:
    """着順欄 → Open API と同じ番号（1〜6 は着順、F=14・L=15・欠=16 など）。全角の Ｆ・Ｌ もそろえる。"""
    if s is None or s == "":
        return None
    s = unicodedata.normalize("NFKC", str(s)).strip()
    if s.isdigit():
        return int(s)
    return PLACE_NUM.get(s)


def _combo(n: str | None) -> str | None:
    return "-".join(n) if n else None


def parse_result(state: dict) -> dict | None:
    """結果のページ → {"suspended", "technique", 天候, "trifecta": [{"combination", "payout"}], "boats": [...]}。
    まだ結果が無ければ None。"""
    res = next((v for k, v in state.items() if k.startswith("CrawledRaceResult:") and isinstance(v, dict)), None)
    if not res:
        return None
    boats = []
    for ref in res.get("racers") or []:
        r = fetch._deref(state, ref) or {}
        if r.get("boatNumber") is None:
            continue
        boats.append({"boat": r["boatNumber"], "course": r.get("startSinnyu"), "st": r.get("startTime"),
                      "place": place_number(r.get("chakuPosition"))})
    boats.sort(key=lambda b: b["boat"])
    suspended = bool(res.get("isSuspended"))
    if not suspended and not any(b["place"] for b in boats):
        return None                                   # まだ走っていない
    tri = [{"combination": _combo(res.get(f"winningNumber3t{i}")), "payout": res.get(f"resultPayout3t{i}")}
           for i in (1, 2)]
    tri = [t for t in tri if t["combination"] and t["payout"]]
    return {"suspended": suspended, "technique": TECH_NUM.get(res.get("winMethod")),
            "wind": res.get("windSpeed"), "wind_dir": res.get("windDirection"), "wave": res.get("waveHeight"),
            "weather": fetch.WEATHER_NUM.get(res.get("weather")), "temp": res.get("weatherDegree"),
            "water_temp": res.get("waterDegree"), "trifecta": tri, "boats": boats}


# 買い方（Open API の名前）→ boaters の項目名の終わり
PAYOUT_KEYS = {"trifecta": "3t", "trio": "3f", "exacta": "2t", "quinella": "2f", "quinella_place": "W", "win": "1t", "place": "1f"}


def live_race(state: dict, stadium: int, race_number: int) -> tuple[dict, bool] | None:
    """結果のページ → (Open API の結果1レース分の形, 確定したか)。まだ払戻が無ければ None。収支・シミュレーションの当日の答え合わせ用。
    boaters は払戻を先に出し（締切の約10分後）、着順は後から入る（約25分後）。着順がそろうまでは F・L・欠場の返還が
    分からないので「確定」にしない。中止は boats・payouts が空で、確定。"""
    res = next((v for k, v in state.items() if k.startswith("CrawledRaceResult:") and isinstance(v, dict)), None)
    if not res:
        return None
    out = {"race_stadium_number": stadium, "race_number": race_number, "boats": [], "payouts": {}}
    if res.get("isSuspended"):
        return out, True
    for api, k in PAYOUT_KEYS.items():
        out["payouts"][api] = [{"combination": _combo(str(res[f"winningNumber{k}{i}"])), "payout": res[f"resultPayout{k}{i}"]}
                               for i in range(1, 6) if res.get(f"winningNumber{k}{i}") and res.get(f"resultPayout{k}{i}")]
    if not out["payouts"]["trifecta"]:
        return None
    racers = [fetch._deref(state, r) or {} for r in res.get("racers") or []]
    out["boats"] = [{"racer_boat_number": r["boatNumber"], "racer_place_number": place_number(r.get("chakuPosition"))}
                    for r in racers if r.get("boatNumber") is not None]
    return out, len(out["boats"]) == 6 and all(b["racer_place_number"] for b in out["boats"])


def fetch_live(date: str, stadium: int, race_number: int) -> tuple[dict, bool] | None:
    html = fetch.client().get(fetch.race_url(date, stadium, race_number) + "/race-result")
    return live_race(fetch.apollo_state(html), stadium, race_number)


# ------------------------------------------------------------------ 取得
def collect_day(date: str, races: list[tuple[int, int]], keep_going: Callable[[], bool] = lambda: True) -> dict:
    """その日の全レースの結果とオッズを取る。keep_going() が False になったら、取れた分を保存して止める。"""
    raw = load(date)
    for st, rn in races:
        k = f"{st:02d}-{rn:02d}"
        if raw["races"].get(k, {}).get("status") in FINAL:
            continue
        if not keep_going():
            break
        rec = {"stadium": st, "race_number": rn, "fetched_at": dt.datetime.now(JST).isoformat(timespec="seconds")}
        url = fetch.race_url(date, st, rn)
        try:
            r = parse_result(fetch.apollo_state(fetch.client().get(url + "/race-result")))
            if r is None:
                rec["status"] = "notyet"
            elif r["suspended"]:
                rec.update(status="suspended", result=r)
            else:
                odds = fetch.parse_odds(fetch.apollo_state(fetch.client().get(url + "/odds?odds-content=3rentan")))
                rec.update(status="ok", result=r, odds=odds)
        except FileNotFoundError:
            rec["status"] = "no_data"                 # boaters にそのレースが無い
        except fetch.FetchStopped:
            save(date, raw)
            raise
        except Exception as e:  # noqa: BLE001  取れなかったレースは次回やり直す
            log.warning("%s %s: %s", date, k, e)
            rec.update(status="error", error=str(e)[:200])
        raw["races"][k] = rec
        if len(raw["races"]) % 10 == 0:
            save(date, raw)
    raw["complete"] = all(raw["races"].get(f"{s:02d}-{r:02d}", {}).get("status") in FINAL for s, r in races)
    save(date, raw)
    return raw


# ------------------------------------------------------------------ Open API の形にそろえる（nightly.py が使う）
def to_open_results(raw: dict, date: str) -> dict:
    out = []
    for rec in raw["races"].values():
        r = rec.get("result")
        if not r:
            continue
        out.append({
            "race_date": date, "race_stadium_number": rec["stadium"], "race_number": rec["race_number"],
            "race_wind": r["wind"], "race_wind_direction_number": r["wind_dir"], "race_wave": r["wave"],
            "race_weather_number": r["weather"], "race_temperature": r["temp"], "race_water_temperature": r["water_temp"],
            "race_technique_number": r["technique"],
            "boats": [] if r["suspended"] else
            [{"racer_boat_number": b["boat"], "racer_course_number": b["course"], "racer_start_timing": b["st"],
              "racer_place_number": b["place"]} for b in r["boats"]],
            "payouts": {"trifecta": r["trifecta"]},
        })
    return {"results": out}


def odds_map(raw: dict) -> dict[tuple[int, int], dict[str, float]]:
    return {(rec["stadium"], rec["race_number"]): rec["odds"] for rec in raw["races"].values() if rec.get("odds")}


def previews_from_original(original_raw: dict, date: str) -> dict:
    """オリジナル展示と一緒に取った直前情報（展示タイム・進入・ST・チルト・天候）を、Open API の previews の形に。"""
    out = []
    for rec in original_raw["races"].values():
        ex = rec.get("exhibition")
        if not ex:
            continue
        w = ex.get("weather") or {}
        out.append({
            "race_date": date, "race_stadium_number": ex["stadium"], "race_number": ex["race_number"],
            "race_wind": w.get("pv_wind"), "race_wind_direction_number": w.get("pv_wind_dir"), "race_wave": w.get("pv_wave"),
            "race_weather_number": w.get("pv_weather"), "race_temperature": w.get("pv_temp"),
            "race_water_temperature": w.get("pv_water_temp"),
            "boats": [{"racer_boat_number": b["boat"], "racer_course_number": b.get("ex_course"),
                       "racer_start_timing": b.get("ex_st"), "racer_exhibition_time": b.get("ex_time"),
                       "racer_tilt_adjustment": b.get("tilt"), "racer_weight_adjustment": b.get("weight_adj"),
                       "racer_weight": b.get("ex_weight")} for b in ex.get("boats", [])],
        })
    return {"previews": out}
