"""予想に使う特徴量を作る（オッズ・人気・払戻は一切使わない）。

- 選手×コースなどの過去成績は「予想するレースの前日まで」のデータだけで集計する。
- コースは「予想時の進入コース」= entry_course（展示の進入。無ければ枠なり。画面では選ばれたコース）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .dataset import KEY

# フェーズ2で決めた縮小推定の強さ
K_WIN = 100.0
K_TOP = 50.0
K_STRENGTH = 20.0
K_TECH = 10.0
K_MOVE = 30.0

TECHS = [1, 2, 3, 4, 5, 6]  # 逃げ 差し まくり まくり差し 抜き 恵まれ

# 学習・予想に使う列（オッズ由来のものが入っていないことを assert で確かめる）
BOAT_FEATURES = [
    "boat", "entry_course", "move", "race_any_front", "racer_class", "age", "weight", "f_count", "l_count",
    "avg_st", "nat_win_rate", "nat_top2", "nat_top3", "loc_win_rate", "loc_top2", "loc_top3",
    "motor_top2", "motor_top3", "boat_top2", "boat_top3",
    "ex_time_dev", "ex_time_rank", "ex_time_gap_best", "ex_time_lead", "ex_time_dev_stadium",
    "ex_st_abs", "ex_st_flying", "ex_st_rank", "ex_st_dev", "tilt", "weight_adj",
    "nat_win_rate_dev", "nat_win_rate_rank", "motor_top2_dev", "avg_st_dev",
    "rc_win", "rc_top2", "rc_top3", "rc_n", "rc_remain", "strength", "hist_n",
    "rc_tech_sashi", "rc_tech_makuri", "rc_tech_makurizashi", "rc_tech_nuki",
    "front_rate",
    "in_nat_win_rate", "in_ex_time_dev", "in_ex_st_abs", "in_rc_win",
    "out_nat_win_rate", "out_ex_time_dev", "out_ex_st_abs",
    "c1_nat_win_rate", "c1_ex_time_dev", "c1_ex_st_abs", "c1_rc_win", "c1_rc_remain",
]
RACE_FEATURES = [
    "stadium", "pv_wind", "pv_wind_dir", "stadium_wind_dir", "pv_wave", "pv_weather", "pv_temp", "pv_water_temp",
    "grade", "race_kind", "fixed_entry", "distance", "race_number", "n_boats",
]
CATEGORICAL = ["stadium", "pv_wind_dir", "stadium_wind_dir", "pv_weather", "race_kind", "grade"]
FEATURES = BOAT_FEATURES + RACE_FEATURES
FORBIDDEN_WORDS = ("odds", "payout", "popular", "ninki")
assert not any(w in f for f in FEATURES for w in FORBIDDEN_WORDS)


def race_kind(sub: str | None) -> int:
    s = sub or ""
    if "準優" in s:
        return 2
    if "優勝戦" in s:
        return 3
    if "予選" in s:
        return 1
    if any(x in s for x in ("選抜", "特選", "特賞", "ドリーム", "特別")):
        return 4
    if "一般" in s:
        return 0
    return 5


# ------------------------------------------------------------------ 過去成績（前日まで）
def _asof(table: pd.DataFrame, keys: list[str], value_cols: list[str], query: pd.DataFrame) -> pd.DataFrame:
    """table（keys+race_date ごとの当日分の合計）を累積し、query の各行に「前日まで」の累積を付ける。"""
    t = table.sort_values("race_date").copy()
    t[keys] = t[keys].astype("float64")
    t["race_date"] = t.race_date.astype("datetime64[ns]")
    t[value_cols] = t.groupby(keys)[value_cols].cumsum()
    q = query[keys + ["race_date"]].copy()
    q[keys] = q[keys].astype("float64")
    q["race_date"] = q.race_date.astype("datetime64[ns]")
    q["_i"] = np.arange(len(q))
    q = q.sort_values("race_date")
    m = pd.merge_asof(q, t, on="race_date", by=keys, allow_exact_matches=False)
    m = m.sort_values("_i")
    out = m[value_cols].fillna(0.0).reset_index(drop=True)
    out.index = query.index
    return out


def history_tables(H: pd.DataFrame, nat: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """過去の結果（1行＝1艇、本番の course と着順あり）から日ごとの集計表を作る。
    nat：コース別の全国の率（毎晩1日分を足す時は、スナップショットの値を使う）。"""
    h = H[H.course.notna()].copy()
    h["course"] = h.course.astype(int)
    h["win"] = (h.place == 1).astype(float)
    h["top2"] = (h.place <= 2).astype(float)
    h["top3"] = (h.place <= 3).astype(float)
    h["n"] = 1.0
    for t in TECHS:
        h[f"t{t}"] = ((h.win == 1) & (h.technique == t)).astype(float)
    if nat is None:
        nat = h.groupby("course")[["win", "top2", "top3"]].mean()
    h["exp_win"] = h.course.map(nat["win"])
    h["front"] = ((h.boat >= 3) & (h.course < h.boat)).astype(float)
    h["n_front_chance"] = (h.boat >= 3).astype(float)
    rc = h.groupby(["racer_number", "course", "race_date"])[["n", "win", "top2", "top3"] + [f"t{t}" for t in TECHS]].sum().reset_index()
    rr = h.groupby(["racer_number", "race_date"])[["n", "win", "exp_win", "front", "n_front_chance"]].sum().reset_index()
    tech_nat = h[h.win == 1].groupby("course").technique.value_counts(normalize=True).unstack(fill_value=0)
    return {"rc": rc, "rr": rr, "nat": nat, "tech_nat": tech_nat}


def add_history_features(B: pd.DataFrame, tabs: dict[str, pd.DataFrame], course_col: str = "entry_course") -> pd.DataFrame:
    B = B.copy()
    q = B[["racer_number", "race_date", course_col]].rename(columns={course_col: "course"})
    q["course"] = q.course.astype(int)
    rcv = ["n", "win", "top2", "top3"] + [f"t{t}" for t in TECHS]
    a = _asof(tabs["rc"], ["racer_number", "course"], rcv, q)
    b = _asof(tabs["rr"], ["racer_number"], ["n", "win", "exp_win", "front", "n_front_chance"], q)
    nat = tabs["nat"]
    strength = (b["win"] + K_STRENGTH) / (b["exp_win"] + K_STRENGTH)
    c = q.course
    prior_win = (c.map(nat["win"]) * strength).clip(0.001, 0.95)
    # 2・3連対率の事前値も、強さを効かせる（勝率の比をゆるく使う）
    prior_top2 = (c.map(nat["top2"]) * strength ** 0.6).clip(0.01, 0.98)
    prior_top3 = (c.map(nat["top3"]) * strength ** 0.45).clip(0.02, 0.99)
    B["rc_n"] = a["n"].values
    B["hist_n"] = b["n"].values
    B["strength"] = strength.values
    B["rc_win"] = ((a["win"] + K_WIN * prior_win) / (a["n"] + K_WIN)).values
    B["rc_top2"] = ((a["top2"] + K_TOP * prior_top2) / (a["n"] + K_TOP)).values
    B["rc_top3"] = ((a["top3"] + K_TOP * prior_top3) / (a["n"] + K_TOP)).values
    # 負けた時に3着内に残る力
    prior_remain = ((prior_top3 - prior_win) / (1 - prior_win)).clip(0.01, 0.99)
    B["rc_remain"] = ((a["top3"] - a["win"] + K_TOP * prior_remain) / (a["n"] - a["win"] + K_TOP)).values
    # そのコースで勝つ時の決まり手の傾向（全国のそのコースの内訳に寄せる）
    tn = tabs["tech_nat"].reindex(columns=TECHS, fill_value=0)
    wins = a[[f"t{t}" for t in TECHS]].sum(axis=1)
    for t, name in [(2, "sashi"), (3, "makuri"), (4, "makurizashi"), (5, "nuki")]:
        B[f"rc_tech_{name}"] = ((a[f"t{t}"] + K_TECH * c.map(tn[t]).fillna(0)) / (wins + K_TECH)).values
    allf = b["front"].sum() if False else None  # noqa: F841
    B["front_rate"] = ((b["front"] + K_MOVE * 0.05) / (b["n_front_chance"] + K_MOVE)).values
    return B


# ------------------------------------------------------------------ レース内の比較
def add_race_features(B: pd.DataFrame, R: pd.DataFrame, stadium_ex_mean: dict | None = None) -> pd.DataFrame:
    """stadium_ex_mean: {場番号: 最近の平均展示タイム}。画面で1レースだけ計算する時に使う（無ければ同じ場・同じ月の平均）。"""
    rcols = KEY + ["pv_wind", "pv_wind_dir", "pv_wave", "pv_weather", "pv_temp", "pv_water_temp",
                   "grade", "subtitle", "title", "distance"]
    B = B.drop(columns=[c for c in rcols if c not in KEY and c in B.columns]).merge(R[rcols], on=KEY, how="left")
    B["race_kind"] = B.subtitle.map(race_kind)
    B["fixed_entry"] = (B.subtitle.fillna("").str.contains("進入固定") | B.title.fillna("").str.contains("進入固定")).astype(int)
    B["stadium_wind_dir"] = B.stadium * 100 + B.pv_wind_dir.fillna(0).astype(int)
    B["move"] = B.boat - B.entry_course
    g = B.groupby(KEY)
    B["n_boats"] = g.boat.transform("size")
    B["race_any_front"] = g.move.transform(lambda s: (s > 0).any()).astype(int)

    B["ex_time_dev"] = B.ex_time - g.ex_time.transform("mean")
    B["ex_time_rank"] = g.ex_time.rank(method="min")
    B["ex_time_gap_best"] = B.ex_time - g.ex_time.transform("min")
    # 自分以外で一番速い艇との差（マイナス＝自分が1位でその差だけ離している）
    def _lead(s):
        v = s.values
        out = np.full(len(v), np.nan)
        for i in range(len(v)):
            o = np.delete(v, i)
            o = o[~np.isnan(o)]
            if len(o) and not np.isnan(v[i]):
                out[i] = v[i] - o.min()
        return pd.Series(out, index=s.index)
    B["ex_time_lead"] = g.ex_time.transform(_lead)
    ym = B.race_date.dt.to_period("M")
    if stadium_ex_mean is not None:
        B["ex_time_dev_stadium"] = B.ex_time - B.stadium.map(stadium_ex_mean)
    else:
        B["ex_time_dev_stadium"] = B.ex_time - B.groupby([B.stadium, ym]).ex_time.transform("mean")

    B["ex_st_abs"] = B.ex_st.abs()
    B["ex_st_flying"] = (B.ex_st < 0).astype(float).where(B.ex_st.notna())
    B["ex_st_rank"] = g.ex_st_abs.rank(method="min") if "ex_st_abs" in B else np.nan
    B["ex_st_rank"] = B.groupby(KEY).ex_st_abs.rank(method="min")
    B["ex_st_dev"] = B.ex_st_abs - B.groupby(KEY).ex_st_abs.transform("mean")
    for col in ["nat_win_rate", "motor_top2", "avg_st"]:
        B[f"{col}_dev"] = B[col] - B.groupby(KEY)[col].transform("mean")
    B["nat_win_rate_rank"] = B.groupby(KEY).nat_win_rate.rank(method="min", ascending=False)

    # 隣の艇（1つ内・1つ外のコース）と1コースの艇の情報
    nb = B[KEY + ["entry_course", "nat_win_rate", "ex_time_dev", "ex_st_abs", "rc_win", "rc_remain"]].drop_duplicates(KEY + ["entry_course"])
    for name, shift in [("in", 1), ("out", -1)]:
        t = nb.copy()
        t["entry_course"] = t.entry_course + shift
        t = t.rename(columns={c: f"{name}_{c}" for c in ["nat_win_rate", "ex_time_dev", "ex_st_abs", "rc_win", "rc_remain"]})
        B = B.merge(t, on=KEY + ["entry_course"], how="left")
    c1 = nb[nb.entry_course == 1].drop(columns="entry_course").rename(
        columns={c: f"c1_{c}" for c in ["nat_win_rate", "ex_time_dev", "ex_st_abs", "rc_win", "rc_remain"]})
    B = B.merge(c1, on=KEY, how="left")
    return B


def build(B: pd.DataFrame, R: pd.DataFrame, history: pd.DataFrame | None = None, tabs: dict | None = None,
          stadium_ex_mean: dict | None = None) -> pd.DataFrame:
    """B: 予想したい艇（entry_course 入り）、R: レース情報、history: 過去の結果（B と同じ形）。
    tabs を渡すと history の代わりにそれを使う（画面用のスナップショット）。"""
    if tabs is None:
        tabs = history_tables(history)
    B = add_history_features(B, tabs)
    B = add_race_features(B, R, stadium_ex_mean)
    for c in CATEGORICAL:
        B[c] = B[c].fillna(-1).astype(int)
    return B
