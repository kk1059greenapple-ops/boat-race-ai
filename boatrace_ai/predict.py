"""取ってきた1レース分のデータから、120通りの確率（補正後）・万舟確率などを出す。

オッズはここでは使わない（予想が出た後に recommend.py で使う）。
"""
from __future__ import annotations

import json
import os
import pickle
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import features as F
from . import original_adjust as OA
from . import stadium_adjust as SA
from .dataset import KEY

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")


@dataclass
class Assets:
    model: object
    snapshot: dict
    stadium_ex_mean: dict
    settings: dict
    original_adjust: dict | None = None   # オリジナル展示で直す係数（無ければ直さない）
    stadium_adjust: dict | None = None    # 場ごとの1号艇の1着率の補正（無ければ直さない）


def load_assets(model_file: str = "phase3_model.pkl") -> Assets:
    model = pickle.load(open(os.path.join(MODELS, model_file), "rb"))
    snap = pickle.load(open(os.path.join(MODELS, "history_snapshot.pkl"), "rb"))
    sem = json.load(open(os.path.join(MODELS, "stadium_ex_mean.json")))
    settings = json.load(open(os.path.join(ROOT, "config", "settings.json"), encoding="utf-8"))
    return Assets(model, snap, {int(k): v for k, v in sem["mean"].items()}, settings, OA.load(), SA.load())


PROGRAM_COLS = ["racer_number", "racer_name", "racer_class", "age", "weight", "f_count", "l_count", "avg_st",
                "nat_win_rate", "nat_top2", "nat_top3", "loc_win_rate", "loc_top2", "loc_top3",
                "motor_top2", "motor_top3", "boat_top2", "boat_top3"]
EX_COLS = ["ex_course", "ex_st", "ex_time", "tilt", "weight_adj", "ex_weight"]


def default_entry(program, exhibition) -> dict[int, int]:
    """進入コースの初期値：展示の進入。無ければ枠なり。"""
    boats = [r["boat"] for r in program.racers if not r.get("absent")]
    ex = {b["boat"]: b.get("ex_course") for b in (exhibition.boats if exhibition else [])}
    entry = {b: ex.get(b) or b for b in boats}
    if sorted(entry.values()) != list(range(1, len(boats) + 1)):
        entry = {b: i + 1 for i, b in enumerate(boats)}   # 枠なり（欠場がいれば内から詰める）
    return entry


def frames(program, exhibition, entry: dict[int, int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    date = pd.Timestamp(program.date)
    key = {"race_date": date, "stadium": program.stadium, "race_number": program.race_number}
    exb = {b["boat"]: b for b in (exhibition.boats if exhibition else [])}
    rows = []
    for r in program.racers:
        if r.get("absent"):
            continue
        b = r["boat"]
        row = dict(key, boat=b, **{c: r.get(c) for c in PROGRAM_COLS})
        e = exb.get(b, {})
        row.update({c: e.get(c) for c in EX_COLS})
        row["entry_course"] = int(entry[b])
        rows.append(row)
    B = pd.DataFrame(rows)
    for c in PROGRAM_COLS + EX_COLS:
        if c != "racer_name":
            B[c] = pd.to_numeric(B[c], errors="coerce")
    w = exhibition.weather if exhibition else {}
    R = pd.DataFrame([dict(key, pv_wind=w.get("pv_wind"), pv_wind_dir=w.get("pv_wind_dir"), pv_wave=w.get("pv_wave"),
                           pv_weather=w.get("pv_weather"), pv_temp=w.get("pv_temp"), pv_water_temp=w.get("pv_water_temp"),
                           grade=program.grade, subtitle=program.subtitle, title=program.title,
                           distance=program.distance or w.get("distance"))])
    for c in ["pv_wind", "pv_wind_dir", "pv_wave", "pv_weather", "pv_temp", "pv_water_temp", "distance", "grade"]:
        R[c] = pd.to_numeric(R[c], errors="coerce")
    return B, R


@dataclass
class Prediction:
    combos: pd.DataFrame        # b1, b2, b3, combo, p（補正後、合計1）
    win: pd.Series              # 艇番 → 1着確率（120通りから集計）
    tech: pd.DataFrame          # 艇ごとの「1着×決まり手」の確率（参考表示用）
    manshu: float               # 万舟確率（補正後）
    manshu_tier: str
    favorite: int               # 本命＝1着確率が一番高い艇
    entry: dict
    original_used: bool = False   # オリジナル展示で確率を直したか
    stadium_adjust: float = 0.0   # 場ごとの補正で1号艇の1着率の logit に足した量（0＝直していない）


def _logit(x):
    x = min(max(float(x), 1e-6), 1 - 1e-6)
    return np.log(x / (1 - x))


def predict(assets: Assets, program, exhibition, entry: dict[int, int]) -> Prediction:
    B, R = frames(program, exhibition, entry)
    # 過去成績はスナップショット（データ最終日まで）を使う。最終日以前のレースを見る時は、最終日の翌日として引く
    hist_day = pd.Timestamp(assets.snapshot["last_date"]) + pd.Timedelta(days=1)
    if B.race_date.iloc[0] < hist_day:
        B["race_date"] = hist_day
        R["race_date"] = hist_day
    X = F.build(B, R, tabs=assets.snapshot, stadium_ex_mean=assets.stadium_ex_mean)
    m = assets.model
    C = m.predict_combos(X)
    q = m.predict_q(X, C)
    a = assets.settings["combo_calibration"]["a"]
    p = C.prob.values ** a
    C["p"] = p / p.sum()
    used = False
    if assets.original_adjust and exhibition is not None:
        C, used = OA.adjust_race(C, exhibition.boats, program.stadium, assets.original_adjust)
    C, st_off = SA.adjust_race(C, program.stadium, assets.stadium_adjust)
    C["combo"] = C.b1.astype(str) + "-" + C.b2.astype(str) + "-" + C.b3.astype(str)
    mc = assets.settings["manshu_calibration"]
    raw = float((C.p * q).sum())
    man = 1 / (1 + np.exp(-(mc["coef"] * _logit(raw) + mc["intercept"])))
    tiers = assets.settings["manshu_tiers"]
    tier = tiers["labels"][int(np.searchsorted(tiers["upper_bounds"], man, side="left"))]
    win = C.groupby("b1").p.sum()
    tech = m.predict_tech_combo(X)
    C = C.sort_values("p", ascending=False).reset_index(drop=True)[["b1", "b2", "b3", "combo", "p"]]
    return Prediction(C, win, tech, man, tier, int(win.idxmax()), dict(entry), used, st_off)
