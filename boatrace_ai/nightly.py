"""毎晩の自動処理（指示書 第8章）。

  collect：前の日の全レースを boaters から取って保存し（出走表・直前情報・オリジナル展示・展示進入・確定オッズ）、
           AIの予想と第9章の6パターンの買い目（1レース1万円の振り分け）を記録する。
  settle ：Boatrace Open API の結果（着順・本番の進入・決まり手・払戻）で答え合わせをし、
           過去成績のスナップショット（画面の予想に使う）をその日の分だけ進める。

使い方:
  python -m boatrace_ai.nightly collect [--date YYYY-MM-DD] [--limit N]
  python -m boatrace_ai.nightly settle

保存先：data/nightly/YYYY/YYYYMMDD/
  raw.json.gz     取ったデータそのもの（出走表・展示・オッズ。後から予想をやり直せる）
  races.parquet   1行＝1レース（気象・オリジナル展示の状態・予想の要約・おすすめマーク）
  boats.parquet   1行＝1艇（出走表・展示・展示進入・オリジナル展示）
  combos.parquet  1行＝1つの目（AIの確率・確定オッズ）
  bets.parquet    1行＝1レース×1パターン（買い目・振り分け・合成オッズ。settle 後に払戻・的中）
  results.parquet 1行＝1艇（着順・本番の進入・ST）＋ レースの決まり手・払戻（settle で作る）
  status.json     取れなかったレースとその理由
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import gzip
import json
import logging
import os
import pickle
import tempfile

import numpy as np
import pandas as pd
import requests

from . import fetch
from . import predict as P
from . import recommend as RC
from .betting import allocate_equal_payout, synthetic_odds
from .dataset import KEY
from .features import history_tables

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NIGHTLY = os.environ.get("BOATRACE_NIGHTLY_DIR", os.path.join(ROOT, "data", "nightly"))
SNAPSHOT = os.path.join(ROOT, "models", "history_snapshot.pkl")
EX_DAILY = os.path.join(ROOT, "models", "stadium_ex_daily.json")
EX_MEAN = os.path.join(ROOT, "models", "stadium_ex_mean.json")
OPEN_API = "https://raw.githubusercontent.com/boatraceopenapi/{repo}/gh-pages/docs/v2/{y}/{ymd}.json"
JST = dt.timezone(dt.timedelta(hours=9))
SETTLE_GIVE_UP_DAYS = 3      # 結果がそろわなくても、この日数たったら答え合わせを進める
EX_MEAN_DAYS = 30

PATTERNS = [("AIのおすすめ 10点", "ai", 10), ("AIのおすすめ 20点", "ai", 20), ("AIのおすすめ 30点", "ai", 30),
            ("本命モード 6点", "honmei", 6), ("中穴モード 20点", "chuana", 20), ("万舟モード 30点", "manshu", 30)]
MARK_BASES = [10, 20, 30]     # 第14章：おすすめマークを「AIのおすすめ 10・20・30点」のどれで付けるか（全部記録）
REFUND_PLACES = {14, 15, 16}  # F・L・欠場 → その艇を含む目は返還

log = logging.getLogger("boatrace_ai.nightly")


# ---------------------------------------------------------------- 場所・読み書き
def day_dir(date: str) -> str:
    d = date.replace("-", "")
    return os.path.join(NIGHTLY, d[:4], d)


def yesterday_jst() -> str:
    return (dt.datetime.now(JST).date() - dt.timedelta(days=1)).isoformat()


def _read_raw(date: str) -> dict:
    f = os.path.join(day_dir(date), "raw.json.gz")
    if os.path.exists(f):
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return {"date": date, "races": {}}


def _write_raw(date: str, raw: dict) -> None:
    os.makedirs(day_dir(date), exist_ok=True)
    f = os.path.join(day_dir(date), "raw.json.gz")
    with gzip.open(f + ".tmp", "wt", encoding="utf-8") as fh:
        json.dump(raw, fh, ensure_ascii=False)
    os.replace(f + ".tmp", f)


def open_api_json(repo: str, date: str) -> dict | None:
    """Boatrace Open API（GitHub 上の JSON）を1ファイル取る。boaters には行かない。無ければ None。"""
    ymd = date.replace("-", "")
    r = requests.get(OPEN_API.format(repo=repo, y=ymd[:4], ymd=ymd), timeout=60,
                     headers={"User-Agent": fetch.USER_AGENT})
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return r.json()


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


def race_list(date: str) -> list[tuple[int, int]]:
    """その日のレース（場番号, R）。Open API の出走表から。"""
    j = open_api_json("programs", date)
    if not j:
        return []
    return sorted({(int(x["race_stadium_number"]), int(x["race_number"])) for x in j["programs"]})


# ---------------------------------------------------------------- collect
def collect(date: str, limit: int | None = None) -> dict:
    """前の日の全レースを取る。取れたレースは二度と取りに行かない（途中から再開できる）。"""
    raw = _read_raw(date)
    races = race_list(date)
    if limit:
        races = races[:limit]
    log.info("%s: %d races (already %d)", date, len(races), sum(v.get("status") == "ok" for v in raw["races"].values()))
    n_new = 0
    try:
        for st, rn in races:
            k = f"{st:02d}-{rn:02d}"
            if raw["races"].get(k, {}).get("status") == "ok":
                continue
            rec = {"stadium": st, "race_number": rn}
            try:
                pg = fetch.fetch_program(date, st, rn)
                if pg is None:
                    rec["status"] = "no_program"
                else:
                    ex = fetch.fetch_exhibition(date, st, rn)
                    odds, t = fetch.fetch_odds(date, st, rn)
                    rec.update(program=dataclasses.asdict(pg), exhibition=dataclasses.asdict(ex) if ex else None,
                               odds=odds, odds_fetched_at=t,
                               status="ok" if (ex is not None and ex.has_exhibition and len(odds) > 0) else "partial")
            except FileNotFoundError:
                rec["status"] = "not_found"
            raw["races"][k] = rec
            n_new += 1
            if n_new % 10 == 0:
                _write_raw(date, raw)
    except fetch.FetchStopped as e:
        log.error("取得を止めました（連続エラー）: %s", e)
        raw["stopped"] = str(e)
    finally:
        _write_raw(date, raw)
    return raw


# ---------------------------------------------------------------- 予想と買い目
def _history_ok(assets: P.Assets, date: str) -> bool:
    """その日の結果がまだスナップショットに入っていない（＝予想に答えが混ざらない）こと。"""
    return pd.Timestamp(assets.snapshot["last_date"]) < pd.Timestamp(date)


def make_bets(d: pd.DataFrame, key: dict) -> tuple[dict, list[dict]]:
    """1レース分（combo, p, odds）から、おすすめマーク（10・20・30点の基準）と第9章の6パターンの買い目・振り分け。
    締切時点（確定）のオッズがある目だけから、確率の高い順に選ぶ。"""
    dd = d[d.odds.notna() & (d.odds > 0)].sort_values("p", ascending=False)
    marks = {f"mark{n}": RC.recommend_mark(RC.make_sets(dd, "count", n)[0]) for n in MARK_BASES}
    rows = []
    for name, band, n in PATTERNS:
        s = next(x for x in RC.make_sets(dd, "count", n) if x.key == band).rows
        stake = allocate_equal_payout(s.odds.values) if len(s) else np.zeros(0, dtype=int)
        rows.append(dict(key, pattern=name, n=len(s), combos=",".join(s.combo), stakes=",".join(map(str, stake)),
                         odds=",".join(f"{o:g}" for o in s.odds), p_total=float(s.p.sum()),
                         syn_odds=synthetic_odds(s.odds) if len(s) else np.nan, stake_total=int(stake.sum())))
    return marks, rows


def predict_day(date: str, assets: P.Assets | None = None) -> None:
    """raw.json.gz から予想・買い目を作り、Parquet に書く（取り直しなしで何度でもやり直せる）。"""
    assets = assets or P.load_assets()
    raw = _read_raw(date)
    if not _history_ok(assets, date):
        raise RuntimeError(f"{date} の結果がすでに過去成績に入っています（{assets.snapshot['last_date']}まで）。予想をかけません。")
    R_rows, B_rows, C_rows, S_rows = [], [], [], []
    for k, rec in sorted(raw["races"].items()):
        if rec.get("status") not in ("ok", "partial") or not rec.get("program"):
            continue
        pg = fetch.Program(**rec["program"])
        ex = fetch.Exhibition(**rec["exhibition"]) if rec.get("exhibition") else None
        key = {"race_date": pd.Timestamp(date), "stadium": pg.stadium, "race_number": pg.race_number}
        # 1艇ずつ（出走表＋展示）
        exb = {b["boat"]: b for b in (ex.boats if ex else [])}
        for r in pg.racers:
            row = dict(key, **{c: v for c, v in r.items()})
            row.update({c: v for c, v in exb.get(r["boat"], {}).items() if c != "boat"})
            B_rows.append(row)
        w = ex.weather if ex else {}
        race = dict(key, title=pg.title, subtitle=pg.subtitle, grade=pg.grade, grade_raw=pg.grade_raw,
                    distance=pg.distance, entry_method=pg.entry_method, day_number=pg.day_number, closed_at=pg.closed_at,
                    **{c: w.get(c) for c in ("pv_weather", "pv_temp", "pv_wind", "pv_wind_dir", "pv_water_temp", "pv_wave")},
                    original_status=ex.original_status if ex else "なし",
                    original_items=",".join(ex.original_items) if ex else "",
                    collect_status=rec["status"])
        odds = rec.get("odds") or {}
        if ex is None or not ex.has_exhibition or not odds:
            race["predicted"] = False
            R_rows.append(race)
            continue
        # 予想は展示の進入コースで（第8章）。オッズは予想の後で使う
        entry = P.default_entry(pg, ex)
        pr = P.predict(assets, pg, ex, entry)
        d = RC.with_odds(pr.combos, odds)
        race.update(predicted=True, entry=json.dumps({str(b): int(c) for b, c in entry.items()}),
                    manshu=pr.manshu, manshu_tier=pr.manshu_tier, favorite=pr.favorite,
                    favorite_win=float(pr.win.max()), popular_favorite=RC.popular_favorite(odds),
                    history_date=assets.snapshot["last_date"])
        for b in range(1, 7):
            race[f"win{b}"] = float(pr.win.get(b, 0.0))
        C_rows.append(d.assign(**key)[KEY + ["combo", "p", "odds"]])
        marks, rows = make_bets(d, key)
        race.update(marks)
        S_rows += rows
        R_rows.append(race)
    out = day_dir(date)
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(R_rows).to_parquet(os.path.join(out, "races.parquet"), index=False)
    B = pd.DataFrame(B_rows)
    for c in B.columns:      # 混ざった型（None と数字など）を Parquet に書けるように
        if B[c].dtype == object and c not in ("racer_name", "racer_class_raw", "parts", "propeller", "branch"):
            conv = pd.to_numeric(B[c], errors="coerce")
            if conv.notna().sum() == B[c].notna().sum():
                B[c] = conv
    B.astype({c: str for c in B.columns if B[c].dtype == object}).to_parquet(os.path.join(out, "boats.parquet"), index=False)
    if C_rows:
        C = pd.concat(C_rows)
        C["p"] = C.p.astype("float32")
        C["odds"] = C.odds.astype("float32")
        C.to_parquet(os.path.join(out, "combos.parquet"), index=False)
    pd.DataFrame(S_rows).to_parquet(os.path.join(out, "bets.parquet"), index=False)
    status = {"date": date, "races_listed": len(raw["races"]),
              "by_status": pd.Series([v.get("status") for v in raw["races"].values()]).value_counts().to_dict(),
              "predicted": int(sum(r.get("predicted", False) for r in R_rows)),
              "stopped": raw.get("stopped"), "history_date": assets.snapshot["last_date"],
              "problems": {k: v.get("status") for k, v in raw["races"].items() if v.get("status") != "ok"}}
    json.dump(status, open(os.path.join(out, "status.json"), "w"), ensure_ascii=False, indent=1)
    log.info("%s: predicted %d races", date, status["predicted"])


# ---------------------------------------------------------------- settle（答え合わせ）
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
    - 返還：F・L・欠場の艇を含む目、3連単が不成立（払戻なし）のレースは全部。返還分は投資額から引く
    """
    rr = RR.set_index(KEY)
    refund_boats = RB[RB.place_raw.isin(REFUND_PLACES)].groupby(KEY).boat.apply(set).to_dict()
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
    """その日の結果を、選手×コースなどの合計に足す（フェーズ1の除外ルールと同じ：中止・1着同着のレース、欠場の艇は入れない）。"""
    B = RB.merge(RR[KEY + ["technique"]], on=KEY)
    B["place"] = B.place_raw.where(B.place_raw.between(1, 6))
    g = B.groupby(KEY)
    ok = (g.place.apply(lambda s: s.notna().sum()) > 0) & (g.place.apply(lambda s: (s == 1).sum()) <= 1)
    B = B.merge(ok.rename("ok").reset_index(), on=KEY)
    B = B[B.ok & (B.place_raw != 16)]
    if B.empty:
        snap["last_date"] = date
        return snap
    tabs = history_tables(B, nat=snap["nat"])
    last = pd.Timestamp(date)
    for name, keys in [("rc", ["racer_number", "course"]), ("rr", ["racer_number"])]:
        add = tabs[name].drop(columns="race_date")
        t = pd.concat([snap[name].drop(columns="race_date"), add]).groupby(keys).sum().reset_index()
        t["race_date"] = last
        snap[name] = t
    snap["last_date"] = date
    return snap


def _ex_mean_add_day(date: str, previews: dict | None) -> None:
    """場ごとの最近30日の平均展示タイム（Open API の直前情報から）。"""
    daily = json.load(open(EX_DAILY)) if os.path.exists(EX_DAILY) else {}
    if previews:
        acc: dict[str, list[float]] = {}
        for x in previews["previews"]:
            for b in x["boats"]:
                t = b.get("racer_exhibition_time")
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


def settle(today: str | None = None) -> list[str]:
    """スナップショットの最終日の翌日から昨日まで、順番に答え合わせ。結果がそろっていない日で止まる（次の日にやり直す）。"""
    today = today or dt.datetime.now(JST).date().isoformat()
    snap = pickle.load(open(SNAPSHOT, "rb"))
    done = []
    d = pd.Timestamp(snap["last_date"]) + pd.Timedelta(days=1)
    while d < pd.Timestamp(today):
        date = d.date().isoformat()
        prog, res = open_api_json("programs", date), open_api_json("results", date)
        n_prog = len({(x["race_stadium_number"], x["race_number"]) for x in prog["programs"]}) if prog else 0
        n_res = len({(x["race_stadium_number"], x["race_number"]) for x in res["results"]
                     if any(b.get("racer_place_number") for b in x["boats"])}) if res else 0
        age = (pd.Timestamp(today) - d).days
        if n_res < n_prog and age < SETTLE_GIVE_UP_DAYS and not results_final(date):
            log.info("%s: 結果がまだそろっていません（%d / %d）。次回にやり直します", date, n_res, n_prog)
            break
        RR, RB = results_frame(res, date) if res else (pd.DataFrame(columns=KEY + ["technique", "trifecta"]),
                                                      pd.DataFrame(columns=KEY + ["boat", "place_raw"]))
        out = day_dir(date)
        if os.path.exists(os.path.join(out, "bets.parquet")):
            if not RR.empty:
                RB.to_parquet(os.path.join(out, "results.parquet"), index=False)
                RR.to_parquet(os.path.join(out, "results_races.parquet"), index=False)
            bets = pd.read_parquet(os.path.join(out, "bets.parquet"))
            if len(bets):
                settle_bets(bets, RR, RB).to_parquet(os.path.join(out, "bets.parquet"), index=False)
        snap = _snapshot_add_day(snap, RR, RB, date)
        _ex_mean_add_day(date, open_api_json("previews", date))
        pickle.dump(snap, open(SNAPSHOT, "wb"))
        log.info("%s: 答え合わせ済み（結果 %d / %d レース。結果の無いレースは中止として扱う）", date, n_res, n_prog)
        done.append(date)
        d += pd.Timedelta(days=1)
    return done


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect", "predict", "settle"])
    ap.add_argument("--date", help="YYYY-MM-DD（collect / predict。省略で昨日）")
    ap.add_argument("--limit", type=int, help="collect で取るレース数の上限（試し用）")
    ap.add_argument("--retry-days", type=int, default=2, help="collect で、取れていないレースを何日前までやり直すか")
    a = ap.parse_args(argv)
    if a.cmd == "settle":
        print("settled:", settle())
        return
    date = a.date or yesterday_jst()
    if a.cmd == "collect":
        # 前の日までに取れなかったレースを取り直す。データは保存するが、予想は答え合わせ前の日にだけかける
        # （答え合わせ済みの日は、その日の結果が過去成績に入っているため）
        assets = P.load_assets()
        for back in range(a.retry_days, 0, -1):
            d0 = (pd.Timestamp(date) - pd.Timedelta(days=back)).date().isoformat()
            raw0 = _read_raw(d0)
            if raw0["races"] and any(v.get("status") not in ("ok", "no_program") for v in raw0["races"].values()):
                collect(d0)
                if _history_ok(assets, d0):
                    predict_day(d0, assets)
        raw = collect(date, a.limit)
        # 一時的なエラーで取れなかったレースは、その場でもう一度だけ取り直す
        if not raw.get("stopped") and any(v.get("status") not in ("ok", "no_program") for v in raw["races"].values()):
            collect(date, a.limit)
        if _history_ok(assets, date):
            predict_day(date, assets)
        else:
            log.warning("%s の結果はすでに過去成績に入っているため、予想はかけません（データだけ保存）", date)
    else:
        predict_day(date)


if __name__ == "__main__":
    main()
