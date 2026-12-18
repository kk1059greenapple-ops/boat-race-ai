"""毎晩の自動処理（指示書 第8章）。毎晩 23 時台に GitHub Actions（original の流れの中）で動かす。

その日の分は、boaters から取ったデータで答え合わせする（2026-12-08 持ち主の指示：成績は毎晩 23 時台に）：
  - 結果・払戻・3連単の確定オッズ：boatrace_ai.results_boaters（results_boaters.json.gz）
  - オリジナル展示と直前情報：boatrace_ai.original（original.json.gz）
  - 出走表：Boatrace Open API（朝には出ている）
boaters の分がそろわなかった日は、前と同じく GitHub 上の公開データで答え合わせする：
  - Boatrace Open API：出走表・直前情報・結果（着順・本番の進入・決まり手・払戻）
  - turnmark：3連単の確定オッズ（当たりの目のオッズ×100 が払戻と 98.3% のレースで一致＝締切時点のオッズ）

  run：まだ答え合わせしていない日を古い順に、
       1. AIの予想（展示の進入・その日より前の過去成績で）と、第9章の6パターンの買い目（1レース1万円の振り分け）を記録
       2. 結果で答え合わせ
       3. 過去成績のスナップショット（画面の予想に使う）にその日の結果を足す
       予想を必ず答え合わせより先にするので、予想に答えが混ざらない。

使い方:  python -m boatrace_ai.nightly run

保存先：data/nightly/YYYY/YYYYMMDD/
  races.parquet          1行＝1レース（気象・予想の要約・おすすめマーク）
  boats.parquet          1行＝1艇（出走表・直前情報・展示進入）
  combos.parquet         1行＝1つの目（AIの確率・確定オッズ）
  bets.parquet           1行＝1レース×1パターン（買い目・振り分け・合成オッズ・払戻・返還・的中）
  results.parquet        1行＝1艇（着順・本番の進入・ST）
  results_races.parquet  1行＝1レース（決まり手・3連単の払戻・結果時の気象）
  status.json            件数とうまくいかなかったこと
  original.json.gz / original.parquet  オリジナル展示（boatrace_ai.original）
  results_boaters.json.gz  boaters の結果・払戻・確定オッズ（boatrace_ai.results_boaters）
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import logging
import os
import pickle

import numpy as np
import pandas as pd
import requests

from . import fetch
from . import manshu_odds as MO
from . import predict as P
from . import recommend as RC
from . import programs_boaters as PB
from . import results_boaters as RBS
from .betting import allocate_equal_payout, synthetic_odds
from .dataset import KEY
from .features import history_tables

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NIGHTLY = os.environ.get("BOATRACE_NIGHTLY_DIR", os.path.join(ROOT, "data", "nightly"))
SNAPSHOT = os.path.join(ROOT, "models", "history_snapshot.pkl")
EX_DAILY = os.path.join(ROOT, "models", "stadium_ex_daily.json")
EX_MEAN = os.path.join(ROOT, "models", "stadium_ex_mean.json")
OPEN_API = "https://raw.githubusercontent.com/boatraceopenapi/{repo}/gh-pages/docs/v2/{y}/{ymd}.json"
TURNMARK = "https://raw.githubusercontent.com/turnmark/api/gh-pages/docs/v1/{y}/{ymd}.json"
JST = dt.timezone(dt.timedelta(hours=9))
GIVE_UP_DAYS = 3      # 結果・オッズがそろわなくても、この日数たったら進める
EX_MEAN_DAYS = 30

# (名前, セット, 決め方, 値, 万舟確率の下限)。決め方 count＝点数、line＝合成オッズのライン。
# 2026-12-07 持ち主の指示：合成オッズ2倍・3倍を追加。万舟モードは万舟確率15%以上のレースだけ、10・20・30・40点
MANSHU_MIN = 0.15
PATTERNS = [("AIのおすすめ 10点", "ai", "count", 10, None), ("AIのおすすめ 20点", "ai", "count", 20, None),
            ("AIのおすすめ 30点", "ai", "count", 30, None), ("本命モード 6点", "honmei", "count", 6, None),
            ("中穴モード 20点", "chuana", "count", 20, None),
            ("万舟モード 10点", "manshu", "count", 10, MANSHU_MIN), ("万舟モード 20点", "manshu", "count", 20, MANSHU_MIN),
            ("万舟モード 30点", "manshu", "count", 30, MANSHU_MIN), ("万舟モード 40点", "manshu", "count", 40, MANSHU_MIN),
            ("AIのおすすめ 合成2倍", "ai", "line", 2, None), ("AIのおすすめ 合成3倍", "ai", "line", 3, None),
            ("万舟モード 条件A 10点", "manshu", "count", 10, "A"), ("万舟モード 条件A 20点", "manshu", "count", 20, "A"),
            ("万舟モード 条件A 30点", "manshu", "count", 30, "A"),
            ("万舟モード 条件B 10点", "manshu", "count", 10, "B"), ("万舟モード 条件B 20点", "manshu", "count", 20, "B"),
            ("万舟モード 条件B 30点", "manshu", "count", 30, "B")]


# 2026-12-07 持ち主の指示：万舟確率特化（オッズ込み）で絞った万舟モード。条件の中身は manshu_odds.CONDITIONS

MARK_BASES = [10, 20, 30]     # 第14章：おすすめマークを「AIのおすすめ 10・20・30点」のどれで付けるか（全部記録）
REFUND_PLACES = {14, 15, 16}  # F・L・欠場 → その艇を含む目は返還

log = logging.getLogger("boatrace_ai.nightly")


# ---------------------------------------------------------------- 場所・取得（GitHub 上の公開データ）
def day_dir(date: str) -> str:
    d = date.replace("-", "")
    return os.path.join(NIGHTLY, d[:4], d)


def today_jst() -> dt.date:
    return dt.datetime.now(JST).date()


def _get_json(url: str) -> dict | None:
    r = requests.get(url, timeout=120, headers={"User-Agent": fetch.USER_AGENT})
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return r.json()


def open_api_json(repo: str, date: str) -> dict | None:
    """Boatrace Open API（GitHub 上の JSON）を1ファイル取る。無ければ None。"""
    ymd = date.replace("-", "")
    return _get_json(OPEN_API.format(repo=repo, y=ymd[:4], ymd=ymd))


def turnmark_odds(date: str) -> dict[tuple[int, int], dict[str, float]] | None:
    """turnmark の3連単オッズ {(場, R): {"1-2-3": 8.6, ...}}。まだ無ければ None。"""
    ymd = date.replace("-", "")
    t = _get_json(TURNMARK.format(y=ymd[:4], ymd=ymd))
    if not t:
        return None
    out = {}
    for s, sv in t["programs"]["stadiums"].items():
        for rn, r in sv["races"].items():
            tri = (r.get("odds") or {}).get("trifecta") or {}
            out[(int(s), int(rn))] = {f"{a}-{b}-{c}": float(v) for a, d1 in tri.items() for b, d2 in d1.items()
                                      for c, v in d2.items() if v and float(v) > 0}
    return out


def results_final(date: str) -> bool:
    """その日の results のファイルが、翌日 3:00（日本時間）より後に更新されているか（＝その日の最終版）。
    Open API は、中止のレースも「まだ入っていないレース」も同じく空で出すため、更新の時刻で見分ける。"""
    ymd = date.replace("-", "")
    h = {"User-Agent": fetch.USER_AGENT, "Accept": "application/vnd.github+json"}
    if os.environ.get("GITHUB_TOKEN"):
        h["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"
    r = requests.get("https://api.github.com/repos/boatraceopenapi/results/commits",
                     params={"sha": "gh-pages", "path": f"docs/v2/{ymd[:4]}/{ymd}.json", "per_page": 1}, headers=h, timeout=60)
    if r.status_code != 200 or not r.json():
        return False
    t = pd.Timestamp(r.json()[0]["commit"]["committer"]["date"]).tz_convert("Asia/Tokyo")
    return t >= pd.Timestamp(date, tz="Asia/Tokyo") + pd.Timedelta(hours=27)


def programs(date: str) -> dict | None:
    """その日の出走表（Open API の形）。Open API に無い日は、boaters から取って保存した分（programs_boaters.py）。"""
    return open_api_json("programs", date) or PB.load_programs(date)


def race_list(date: str) -> list[tuple[int, int]]:
    """その日のレース（場番号, R）。Open API の出走表から（無い日は boaters から取った出走表）。"""
    j = programs(date)
    if not j:
        return []
    return sorted({(int(x["race_stadium_number"]), int(x["race_number"])) for x in j["programs"]})


# ---------------------------------------------------------------- Open API → 予想の入力（画面と同じ形）
def _z(v):
    """Open API は展示タイム・体重の「データなし」を 0 で出す。"""
    return None if v in (None, 0, 0.0) else v


def records_from_open(programs: dict, previews: dict | None) -> list[tuple]:
    """(Program, Exhibition or None) のリスト。boaters から取った時と同じ形にして predict に渡す。
    展示の時点で欠場の艇（展示の進入も展示タイムも無い艇。他の艇には有る時）は absent にする。"""
    pv = {(int(x["race_stadium_number"]), int(x["race_number"])): x for x in (previews or {}).get("previews", [])}
    out = []
    for x in programs["programs"]:
        k = (int(x["race_stadium_number"]), int(x["race_number"]))
        v = pv.get(k)
        vb = {b["racer_boat_number"]: b for b in (v or {}).get("boats", [])}
        has_ex = any(_z(b.get("racer_exhibition_time")) for b in vb.values())
        racers = []
        for b in x["boats"]:
            e = vb.get(b["racer_boat_number"], {})
            absent = has_ex and e.get("racer_course_number") is None and not _z(e.get("racer_exhibition_time"))
            racers.append({
                "boat": b["racer_boat_number"], "racer_number": b.get("racer_number"), "racer_name": b.get("racer_name"),
                "absent": bool(absent), "racer_class": b.get("racer_class_number"), "branch": b.get("racer_branch_number"),
                "age": b.get("racer_age"), "weight": _z(b.get("racer_weight")),
                "f_count": b.get("racer_flying_count"), "l_count": b.get("racer_late_count"),
                "avg_st": b.get("racer_average_start_timing"),
                "nat_win_rate": b.get("racer_national_top_1_percent"), "nat_top2": b.get("racer_national_top_2_percent"),
                "nat_top3": b.get("racer_national_top_3_percent"), "loc_win_rate": b.get("racer_local_top_1_percent"),
                "loc_top2": b.get("racer_local_top_2_percent"), "loc_top3": b.get("racer_local_top_3_percent"),
                "motor_no": b.get("racer_assigned_motor_number"), "motor_top2": b.get("racer_assigned_motor_top_2_percent"),
                "motor_top3": b.get("racer_assigned_motor_top_3_percent"), "boat_no": b.get("racer_assigned_boat_number"),
                "boat_top2": b.get("racer_assigned_boat_top_2_percent"), "boat_top3": b.get("racer_assigned_boat_top_3_percent"),
            })
        racers.sort(key=lambda r: r["boat"])
        pg = fetch.Program(date=x["race_date"], stadium=k[0], race_number=k[1], closed_at=x.get("race_closed_at"),
                           grade=x.get("race_grade_number"), grade_raw=None, title=x.get("race_title"),
                           subtitle=x.get("race_subtitle"), distance=x.get("race_distance"), entry_method=None,
                           day_number=None, racers=racers)
        ex = None
        if v is not None:
            boats = [{"boat": n, "ex_course": e.get("racer_course_number"), "ex_st": e.get("racer_start_timing"),
                      "ex_time": _z(e.get("racer_exhibition_time")), "tilt": e.get("racer_tilt_adjustment"),
                      "weight_adj": e.get("racer_weight_adjustment"), "ex_weight": _z(e.get("racer_weight"))}
                     for n, e in sorted(vb.items())]
            w = {"pv_wind": v.get("race_wind"), "pv_wind_dir": v.get("race_wind_direction_number"), "pv_wave": v.get("race_wave"),
                 "pv_weather": v.get("race_weather_number"), "pv_temp": v.get("race_temperature"),
                 "pv_water_temp": v.get("race_water_temperature")}
            ex = fetch.Exhibition(date=x["race_date"], stadium=k[0], race_number=k[1], weather=w, boats=boats,
                                  original_status="", original_items=[])
        out.append((pg, ex))
    return out


def _original_raw(date: str) -> dict:
    with gzip.open(os.path.join(day_dir(date), "original.json.gz"), "rt", encoding="utf-8") as f:
        return json.load(f)


def original_for_day(date: str) -> dict | None:
    """Mac が取って GitHub に送ったその日のオリジナル展示（original.json.gz）。全レース取り終わっていなければ None。
    戻り値：(場, レース) → 艇ごとの値の辞書のリスト。"""
    path = os.path.join(day_dir(date), "original.json.gz")
    if not os.path.exists(path):
        return None
    with gzip.open(path, "rt", encoding="utf-8") as f:
        raw = json.load(f)
    if not raw.get("complete"):
        return None
    out = {}
    for rec in raw["races"].values():
        ex = rec.get("exhibition")
        if ex:
            out[(int(ex["stadium"]), int(ex["race_number"]))] = (ex.get("original_status", ""), ex["boats"])
    return out


def add_original(records: list[tuple], original: dict | None) -> list[tuple]:
    """Open API の展示に、オリジナル展示（1周・半周・回り足・直線）を足す。"""
    if not original:
        return records
    items = ("ot_isshu", "ot_hanshu", "ot_mawariashi", "ot_chokusen")
    for pg, ex in records:
        o = original.get((pg.stadium, pg.race_number))
        if ex is None or o is None:
            continue
        status, boats = o
        ob = {b.get("boat"): b for b in boats}
        for b in ex.boats:
            b.update({k: ob.get(b["boat"], {}).get(k) for k in items})
        ex.original_status = status
    return records


# ---------------------------------------------------------------- 予想と買い目
def make_bets(d: pd.DataFrame, key: dict, manshu: float | None = None, feats: dict | None = None) -> tuple[dict, list[dict]]:
    """1レース分（combo, p, odds）から、おすすめマーク（10・20・30点の基準）と、PATTERNS の買い目・振り分け。
    万舟モードは万舟確率 MANSHU_MIN 以上のレースだけ。条件A・B は feats（MO.race_features ＋ "mo"＝特化）が条件に合うレースだけ。
    締切時点（確定）のオッズがある目だけから、確率の高い順に選ぶ。"""
    dd = d[d.odds.notna() & (d.odds > 0)].sort_values("p", ascending=False)
    marks = {f"mark{n}": RC.recommend_mark(RC.make_sets(dd, "count", n)[0]) for n in MARK_BASES}
    rows = []
    for name, band, mode, n, man_min in PATTERNS:
        s = next(x for x in RC.make_sets(dd, mode, n) if x.key == band).rows   # ラインで「見送り」なら空（買わない）
        if isinstance(man_min, str):
            if not _cond_ok(man_min, feats):
                s = s.iloc[0:0]                                                # 条件に合わないレースは買わない
        elif man_min is not None and (manshu is None or manshu < man_min):
            s = s.iloc[0:0]                                                    # 万舟確率が下限未満のレースは買わない
        stake = allocate_equal_payout(s.odds.values) if len(s) else np.zeros(0, dtype=int)
        rows.append(dict(key, pattern=name, n=len(s), combos=",".join(s.combo), stakes=",".join(map(str, stake)),
                         odds=",".join(f"{o:g}" for o in s.odds), p_total=float(s.p.sum()),
                         syn_odds=synthetic_odds(s.odds) if len(s) else np.nan, stake_total=int(stake.sum())))
    return marks, rows


def _cond_ok(name: str, feats: dict | None) -> bool:
    return MO.cond_ok(name, feats)


def _history_ok(assets: P.Assets, date: str) -> bool:
    """その日の結果がまだスナップショットに入っていない（＝予想に答えが混ざらない）こと。"""
    return pd.Timestamp(assets.snapshot["last_date"]) < pd.Timestamp(date)


def predict_day(date: str, records: list[tuple], odds: dict | None, assets: P.Assets) -> dict:
    """予想・買い目を作り、Parquet に書く。"""
    if not _history_ok(assets, date):
        raise RuntimeError(f"{date} の結果がすでに過去成績に入っています（{assets.snapshot['last_date']}まで）。予想をかけません。")
    odds = odds or {}
    R_rows, B_rows, C_rows, S_rows = [], [], [], []
    for pg, ex in records:
        key = {"race_date": pd.Timestamp(date), "stadium": pg.stadium, "race_number": pg.race_number}
        exb = {b["boat"]: b for b in (ex.boats if ex else [])}
        for r in pg.racers:
            row = dict(key, **r)
            row.update({c: v for c, v in exb.get(r["boat"], {}).items() if c != "boat"})
            B_rows.append(row)
        w = ex.weather if ex else {}
        race = dict(key, title=pg.title, subtitle=pg.subtitle, grade=pg.grade, distance=pg.distance, closed_at=pg.closed_at,
                    **{c: w.get(c) for c in ("pv_weather", "pv_temp", "pv_wind", "pv_wind_dir", "pv_water_temp", "pv_wave")})
        o = odds.get((pg.stadium, pg.race_number)) or {}
        n_run = sum(not r["absent"] for r in pg.racers)
        if ex is None or not ex.has_exhibition or n_run < 3:
            race.update(predicted=False, reason="展示なし" if (ex is None or not ex.has_exhibition) else "出走3艇未満")
            R_rows.append(race)
            continue
        # 予想は展示の進入コースで（第8章）。オッズは予想の後で使う
        entry = P.default_entry(pg, ex)
        pr = P.predict(assets, pg, ex, entry)
        d = RC.with_odds(pr.combos, o)
        race.update(predicted=True, has_odds=bool(o), entry=json.dumps({str(b): int(c) for b, c in entry.items()}),
                    manshu=pr.manshu, manshu_tier=pr.manshu_tier, favorite=pr.favorite,
                    favorite_win=float(pr.win.max()), popular_favorite=RC.popular_favorite(o),
                    history_date=assets.snapshot["last_date"], original_used=pr.original_used, stadium_adjust=pr.stadium_adjust,
                    original_status=ex.original_status)
        for b in range(1, 7):
            race[f"win{b}"] = float(pr.win.get(b, 0.0))
        feats = None
        if o:   # 万舟確率特化（オッズ込み・確定オッズ）。記録と、万舟モード条件A・B の絞り込みに使う
            mo_model = getattr(assets, "_manshu_odds", None)
            if mo_model is None:
                mo_model = assets._manshu_odds = MO.load() or False
            feats = MO.race_features(d.b1.values, d.p.values, d.odds.astype(float).values, pr.manshu, pg.stadium,
                                     pg.race_number, pg.grade, w.get("pv_wind"), w.get("pv_wave"))
            race["manshu_odds"] = MO.predict(mo_model, feats) if mo_model else None
            if feats is not None:
                feats["mo"] = race["manshu_odds"]
        C_rows.append(d.assign(**key)[KEY + ["combo", "p", "odds"]])
        if o:
            marks, rows = make_bets(d, key, pr.manshu, feats)
            race.update(marks)
            S_rows += rows
        R_rows.append(race)
    out = day_dir(date)
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(R_rows).to_parquet(os.path.join(out, "races.parquet"), index=False)
    B = pd.DataFrame(B_rows)
    for c in B.columns:
        if B[c].dtype == object and c != "racer_name":
            conv = pd.to_numeric(B[c], errors="coerce")
            if conv.notna().sum() == B[c].notna().sum():
                B[c] = conv
    B.to_parquet(os.path.join(out, "boats.parquet"), index=False)
    if C_rows:
        C = pd.concat(C_rows)
        C["p"] = C.p.astype("float32")
        C["odds"] = C.odds.astype("float32")
        C.to_parquet(os.path.join(out, "combos.parquet"), index=False)
    pd.DataFrame(S_rows).to_parquet(os.path.join(out, "bets.parquet"), index=False)
    R = pd.DataFrame(R_rows)
    return {"races": len(R), "predicted": int(R.predicted.sum()) if len(R) else 0,
            "with_odds": int(R.get("has_odds", pd.Series(dtype=bool)).fillna(False).sum()),
            "not_predicted": R[~R.predicted.astype(bool)].get("reason", pd.Series(dtype=str)).value_counts().to_dict() if len(R) else {},
            "history_date": assets.snapshot["last_date"]}


# ---------------------------------------------------------------- 答え合わせ
def results_frame(j: dict, date: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Open API の results を、1行＝1レース と 1行＝1艇 に。"""
    races, boats = [], []
    for x in j["results"]:
        k = {"race_date": pd.Timestamp(date), "stadium": int(x["race_stadium_number"]), "race_number": int(x["race_number"])}
        p = x.get("payouts") or {}
        tri = [t for t in (p.get("trifecta") or []) if t.get("combination")]
        races.append(dict(k, technique=x.get("race_technique_number"), trifecta=json.dumps(tri),
                          trifecta_combo=tri[0]["combination"] if tri else None,
                          trifecta_payout=tri[0]["payout"] if tri else None,
                          wind=x.get("race_wind"), wind_dir=x.get("race_wind_direction_number"), wave=x.get("race_wave"),
                          weather=x.get("race_weather_number")))
        for b in x["boats"]:
            boats.append(dict(k, boat=b["racer_boat_number"], racer_number=b.get("racer_number"),
                              course=b.get("racer_course_number"), st=b.get("racer_start_timing"),
                              place_raw=b.get("racer_place_number")))
    return pd.DataFrame(races), pd.DataFrame(boats)


def settle_bets(bets: pd.DataFrame, RR: pd.DataFrame, RB: pd.DataFrame) -> pd.DataFrame:
    """払戻・返還・的中を付ける。
    - 当たった目：賭け金 ÷ 100 × 払戻（同着で当たりが2つある時は両方）
    - 返還：F・L・欠場の艇を含む目、3連単が不成立（払戻なし）のレースは全部。返還分は投資額から引く（2026-12-07 決定）
    """
    rr = RR.set_index(KEY)
    refund_boats = RB[RB.place_raw.isin(REFUND_PLACES)].groupby(KEY).boat.apply(set).to_dict() if len(RB) else {}
    out = []
    for _, b in bets.iterrows():
        k = (b.race_date, b.stadium, b.race_number)
        rec = b.to_dict()
        if k not in rr.index:
            rec.update(settled=False)
            out.append(rec)
            continue
        tri = {t["combination"]: t["payout"] for t in json.loads(rr.loc[k, "trifecta"])}
        combos = b.combos.split(",") if b.combos else []
        stakes = [int(x) for x in b.stakes.split(",")] if b.stakes else []
        rb = refund_boats.get(k, set())
        payout = refund = 0
        hit = False
        for c, s in zip(combos, stakes):
            if not tri or any(int(x) in rb for x in c.split("-")):
                refund += s
            elif c in tri:
                payout += s // 100 * tri[c]
                hit = True
        rec.update(settled=True, payout=int(payout), refund=int(refund), investment=int(sum(stakes) - refund),
                   hit=bool(hit), result_combo=",".join(tri) if tri else None)
        out.append(rec)
    return pd.DataFrame(out)


def _snapshot_add_day(snap: dict, RR: pd.DataFrame, RB: pd.DataFrame, date: str) -> dict:
    """その日の結果を、選手×コースなどの合計に足す（フェーズ1の除外ルールと同じ：中止・1着同着のレース、欠場の艇は入れない）。
    コース別の全国の率（nat）は、月1回の作り直しまで固定。"""
    snap["last_date"] = date
    if RB.empty:
        return snap
    B = RB.merge(RR[KEY + ["technique"]], on=KEY)
    B["place"] = B.place_raw.where(B.place_raw.between(1, 6))
    g = B.groupby(KEY)
    ok = (g.place.apply(lambda s: s.notna().sum()) > 0) & (g.place.apply(lambda s: (s == 1).sum()) <= 1)
    B = B.merge(ok.rename("ok").reset_index(), on=KEY)
    B = B[B.ok & (B.place_raw != 16)]
    if B.empty:
        return snap
    tabs = history_tables(B, nat=snap["nat"])
    last = pd.Timestamp(date)
    for name, keys in [("rc", ["racer_number", "course"]), ("rr", ["racer_number"])]:
        add = tabs[name].drop(columns="race_date")
        t = pd.concat([snap[name].drop(columns="race_date"), add]).groupby(keys).sum().reset_index()
        t["race_date"] = last
        snap[name] = t
    return snap


def _ex_mean_add_day(date: str, previews: dict | None) -> None:
    """場ごとの最近30日の平均展示タイム（Open API の直前情報から）。"""
    daily = json.load(open(EX_DAILY)) if os.path.exists(EX_DAILY) else {}
    if previews:
        acc: dict[str, list[float]] = {}
        for x in previews["previews"]:
            for b in x["boats"]:
                t = _z(b.get("racer_exhibition_time"))
                if t:
                    a = acc.setdefault(str(int(x["race_stadium_number"])), [0.0, 0])
                    a[0] += t
                    a[1] += 1
        daily[date] = acc
    cut = (pd.Timestamp(date) - pd.Timedelta(days=EX_MEAN_DAYS)).date().isoformat()
    daily = {d: v for d, v in daily.items() if d > cut}
    tot: dict[str, list[float]] = {}
    for v in daily.values():
        for s, (sm, n) in v.items():
            a = tot.setdefault(s, [0.0, 0])
            a[0] += sm
            a[1] += n
    json.dump(daily, open(EX_DAILY, "w"), indent=0)
    json.dump({"last_date": date, "mean": {s: round(sm / n, 4) for s, (sm, n) in sorted(tot.items(), key=lambda x: int(x[0]))}},
              open(EX_MEAN, "w"), indent=1)


# ---------------------------------------------------------------- 1日ずつ：予想 → 答え合わせ → 過去成績を進める
def process_day(date: str, today: dt.date, assets: P.Assets) -> bool:
    """その日を処理できたら True。データがまだそろっていなければ False（次回にやり直す）。"""
    age = (pd.Timestamp(today) - pd.Timestamp(date)).days
    prog, prev, res = programs(date), open_api_json("previews", date), open_api_json("results", date)
    if not prog:
        if age < GIVE_UP_DAYS:
            log.info("%s: 出走表がまだありません", date)
            return False
        prog = {"programs": []}
    n_prog = len({(x["race_stadium_number"], x["race_number"]) for x in prog["programs"]})
    n_res = len({(x["race_stadium_number"], x["race_number"]) for x in (res or {}).get("results", [])
                 if any(b.get("racer_place_number") for b in x["boats"])})
    # boaters から取った結果・確定オッズ（毎晩 23 時台。2026-12-08 持ち主の指示）がそろっていれば、そちらを使う
    bo = RBS.load_complete(date)
    if bo is not None:
        res = RBS.to_open_results(bo, date)
        n_res = len({(x["race_stadium_number"], x["race_number"]) for x in res["results"]
                     if any(b.get("racer_place_number") for b in x["boats"])})
        final, odds = True, RBS.odds_map(bo)
    else:
        final = n_res >= n_prog or results_final(date)
        odds = turnmark_odds(date)
    if (not final or odds is None) and age < GIVE_UP_DAYS:
        log.info("%s: まだそろっていません（結果 %d/%d、最終版=%s、オッズ=%s）。次回にやり直します",
                 date, n_res, n_prog, final, odds is not None)
        return False
    original = original_for_day(date)
    if original is None and assets.original_adjust and age < GIVE_UP_DAYS:
        log.info("%s: オリジナル展示がまだそろっていません。次回にやり直します", date)
        return False
    # 当日の夜は Open API の直前情報がまだ全部そろっていないので、オリジナル展示と一緒に取った直前情報を使う
    # （レースが並んでいても、展示タイムがまだ入っていないことがある。2026-12-08 は 132 レース中 64 レースが空だった）
    n_prev = len({(x["race_stadium_number"], x["race_number"]) for x in (prev or {}).get("previews", [])
                  if any(_z(b.get("racer_exhibition_time")) for b in x.get("boats", []))})
    if n_prev < n_prog and original is not None:
        prev = RBS.previews_from_original(_original_raw(date), date)
    status = {"date": date, "processed_at": dt.datetime.now(JST).isoformat(timespec="seconds"),
              "races_in_program": n_prog, "races_with_result": n_res, "results_final": bool(final),
              "odds_races": len(odds or {}), "original": original is not None,
              "source": "boaters" if bo is not None else "open_api+turnmark"}
    status.update(predict_day(date, add_original(records_from_open(prog, prev), original), odds, assets))
    RR, RB = results_frame(res, date) if res else (pd.DataFrame(columns=KEY + ["technique", "trifecta"]),
                                                  pd.DataFrame(columns=KEY + ["boat", "place_raw"]))
    out = day_dir(date)
    RB.to_parquet(os.path.join(out, "results.parquet"), index=False)
    RR.to_parquet(os.path.join(out, "results_races.parquet"), index=False)
    bets = pd.read_parquet(os.path.join(out, "bets.parquet"))
    if len(bets):
        sb = settle_bets(bets, RR, RB)
        sb.to_parquet(os.path.join(out, "bets.parquet"), index=False)
        status["settled_races"] = int(sb[sb.settled].drop_duplicates(KEY).shape[0])
    assets.snapshot = _snapshot_add_day(assets.snapshot, RR, RB, date)
    _ex_mean_add_day(date, prev)
    pickle.dump(assets.snapshot, open(SNAPSHOT, "wb"))
    json.dump(status, open(os.path.join(out, "status.json"), "w"), ensure_ascii=False, indent=1)
    log.info("%s: %s", date, status)
    return True


TODAY_FROM_HOUR = 23    # この時刻を過ぎたら、その日の分も処理する（毎晩 23 時台に成績を出す。2026-12-08 持ち主の指示）


def last_day(now: dt.datetime) -> dt.date:
    return now.date() if now.hour >= TODAY_FROM_HOUR else now.date() - dt.timedelta(days=1)


def run(today: dt.date | None = None) -> list[str]:
    if today is None:
        now = dt.datetime.now(JST)
        today, last = now.date(), last_day(now)
    else:
        last = today - dt.timedelta(days=1)
    assets = P.load_assets()
    done = []
    d = pd.Timestamp(assets.snapshot["last_date"]) + pd.Timedelta(days=1)
    while d.date() <= last:
        date = d.date().isoformat()
        if not process_day(date, today, assets):
            break
        assets.stadium_ex_mean = {int(k): v for k, v in json.load(open(EX_MEAN))["mean"].items()}
        done.append(date)
        d += pd.Timedelta(days=1)
    return done


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--today", help="試し用：この日を「今日」とみなす（YYYY-MM-DD）")
    a = ap.parse_args(argv)
    print("processed:", run(dt.date.fromisoformat(a.today) if a.today else None))


if __name__ == "__main__":
    main()
