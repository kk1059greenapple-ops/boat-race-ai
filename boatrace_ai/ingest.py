"""過去データ（data/raw/）を 1行＝1艇 / 1行＝1レース / 3連単オッズ の Parquet に整える。

使い方:  python -m boatrace_ai.ingest
出力:    data/processed/races.parquet, boats.parquet, odds_trifecta.parquet
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "processed")
START_DATE = "2024-12-01"


def _files(repo: str) -> list[str]:
    fs = sorted(glob.glob(os.path.join(RAW, f"boatraceopenapi__{repo}", "docs", "v2", "*", "*.json")))
    return [f for f in fs if os.path.basename(f)[:8] >= START_DATE.replace("-", "")]


def _key(x: dict) -> tuple:
    return (x["race_date"], x["race_stadium_number"], x["race_number"])


def load_open_api(files: dict[str, list[str]] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """files を渡すとそのファイルだけ読む（例：毎晩の処理で1日分の results だけ）。"""
    files = files or {r: _files(r) for r in ("programs", "previews", "results")}
    races: dict[tuple, dict] = {}
    boats: dict[tuple, dict] = {}

    def race(k):
        return races.setdefault(k, {"race_date": k[0], "stadium": k[1], "race_number": k[2]})

    def boat(k, n):
        return boats.setdefault(k + (n,), {"race_date": k[0], "stadium": k[1], "race_number": k[2], "boat": n})

    for f in files.get("programs", []):
        for x in json.load(open(f))["programs"]:
            k = _key(x)
            r = race(k)
            r.update(closed_at=x.get("race_closed_at"), grade=x.get("race_grade_number"),
                     title=x.get("race_title"), subtitle=x.get("race_subtitle"), distance=x.get("race_distance"))
            r["has_program"] = True
            for b in x["boats"]:
                d = boat(k, b["racer_boat_number"])
                d.update(
                    racer_number=b.get("racer_number"), racer_name=b.get("racer_name"),
                    racer_class=b.get("racer_class_number"), branch=b.get("racer_branch_number"),
                    birthplace=b.get("racer_birthplace_number"), age=b.get("racer_age"),
                    weight=b.get("racer_weight"), f_count=b.get("racer_flying_count"),
                    l_count=b.get("racer_late_count"), avg_st=b.get("racer_average_start_timing"),
                    # national_top_1_percent は名前と違い「勝率」
                    nat_win_rate=b.get("racer_national_top_1_percent"),
                    nat_top2=b.get("racer_national_top_2_percent"), nat_top3=b.get("racer_national_top_3_percent"),
                    loc_win_rate=b.get("racer_local_top_1_percent"),
                    loc_top2=b.get("racer_local_top_2_percent"), loc_top3=b.get("racer_local_top_3_percent"),
                    motor_no=b.get("racer_assigned_motor_number"),
                    motor_top2=b.get("racer_assigned_motor_top_2_percent"),
                    motor_top3=b.get("racer_assigned_motor_top_3_percent"),
                    boat_no=b.get("racer_assigned_boat_number"),
                    boat_top2=b.get("racer_assigned_boat_top_2_percent"),
                    boat_top3=b.get("racer_assigned_boat_top_3_percent"),
                )

    for f in files.get("previews", []):
        for x in json.load(open(f))["previews"]:
            k = _key(x)
            r = race(k)
            r.update(pv_wind=x.get("race_wind"), pv_wind_dir=x.get("race_wind_direction_number"),
                     pv_wave=x.get("race_wave"), pv_weather=x.get("race_weather_number"),
                     pv_temp=x.get("race_temperature"), pv_water_temp=x.get("race_water_temperature"))
            r["has_preview"] = True
            for b in x["boats"]:
                d = boat(k, b["racer_boat_number"])
                d.update(
                    ex_course=b.get("racer_course_number"),      # 展示の進入コース
                    ex_st=b.get("racer_start_timing"),           # スタート展示（マイナス＝フライング）
                    ex_weight=b.get("racer_weight"), weight_adj=b.get("racer_weight_adjustment"),
                    ex_time=b.get("racer_exhibition_time"), tilt=b.get("racer_tilt_adjustment"),
                )

    for f in files.get("results", []):
        for x in json.load(open(f))["results"]:
            k = _key(x)
            r = race(k)
            p = x.get("payouts") or {}
            tri = [t for t in (p.get("trifecta") or []) if t.get("combination")]
            r.update(wind=x.get("race_wind"), wind_dir=x.get("race_wind_direction_number"),
                     wave=x.get("race_wave"), weather=x.get("race_weather_number"),
                     temp=x.get("race_temperature"), water_temp=x.get("race_water_temperature"),
                     technique=x.get("race_technique_number"),
                     trifecta_combo=tri[0]["combination"] if tri else None,
                     trifecta_payout=tri[0]["payout"] if tri else None,
                     trifecta_n=len(tri),
                     payouts_json=json.dumps(p, ensure_ascii=False))
            r["has_result"] = True
            for b in x["boats"]:
                d = boat(k, b["racer_boat_number"])
                d.update(
                    course=b.get("racer_course_number"),          # 本番の進入コース
                    st=b.get("racer_start_timing"),
                    place_raw=b.get("racer_place_number"),
                    res_racer_number=b.get("racer_number"),
                )

    R = pd.DataFrame(list(races.values()))
    B = pd.DataFrame(list(boats.values()))
    for c in ["has_program", "has_preview", "has_result"]:
        if c not in R:
            R[c] = False
        R[c] = R[c].fillna(False).astype(bool)
    return R, B


def clean(R: pd.DataFrame, B: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    R["race_date"] = pd.to_datetime(R["race_date"])
    B["race_date"] = pd.to_datetime(B["race_date"])
    # 展示タイム・体重は 0 が「データなし」
    for c in ["ex_time", "ex_weight", "weight"]:
        B.loc[B[c] == 0, c] = np.nan
    B["ex_st_flying"] = B["ex_st"] < 0
    B["place"] = B["place_raw"].where(B["place_raw"].between(1, 6))
    B["finished"] = B["place"].notna()
    B = B.sort_values(["race_date", "stadium", "race_number", "boat"]).reset_index(drop=True)
    R = R.sort_values(["race_date", "stadium", "race_number"]).reset_index(drop=True)

    # レース単位のフラグ
    g = B.groupby(["race_date", "stadium", "race_number"])
    flags = pd.DataFrame({
        "n_boats": g.size(),
        "n_finished": g["finished"].sum(),
        "n_place1": g["place"].apply(lambda s: (s == 1).sum()),
        "any_absent": g["place_raw"].apply(lambda s: (s == 16).any()),
        "any_flying": g["place_raw"].apply(lambda s: s.isin([14, 15]).any()),
        "any_disq": g["place_raw"].apply(lambda s: s.isin([7, 8, 9, 10, 11, 12, 13, 99]).any()),
        "courses_ok": g["course"].apply(lambda s: sorted(s.dropna().astype(int).tolist()) == list(range(1, len(s.dropna()) + 1))),
        "ex_courses_ok": g["ex_course"].apply(lambda s: s.notna().all() and sorted(s.astype(int).tolist()) == list(range(1, 7))),
        "ex_time_ok": g["ex_time"].apply(lambda s: s.notna().all()),
    }).reset_index()
    R = R.merge(flags, on=["race_date", "stadium", "race_number"], how="left")
    return R, B


def load_turnmark_odds() -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(os.path.join(RAW, "turnmark__api", "docs", "v1", "*", "*.json"))):
        t = json.load(open(f))
        for s, sv in t["programs"]["stadiums"].items():
            for rn, r in sv["races"].items():
                tri = (r.get("odds") or {}).get("trifecta") or {}
                for a, d1 in tri.items():
                    for b, d2 in d1.items():
                        for c, v in d2.items():
                            rows.append((r["date"], int(s), int(rn), f"{a}-{b}-{c}", v))
    O = pd.DataFrame(rows, columns=["race_date", "stadium", "race_number", "combo", "odds"])
    O["race_date"] = pd.to_datetime(O["race_date"])
    O["odds"] = O["odds"].astype(float)
    return O


def main():
    os.makedirs(OUT, exist_ok=True)
    R, B = load_open_api()
    R, B = clean(R, B)
    R.to_parquet(os.path.join(OUT, "races.parquet"), index=False)
    B.to_parquet(os.path.join(OUT, "boats.parquet"), index=False)
    print("races", R.shape, "boats", B.shape)
    O = load_turnmark_odds()
    O.to_parquet(os.path.join(OUT, "odds_trifecta.parquet"), index=False)
    print("odds", O.shape)


if __name__ == "__main__":
    main()
