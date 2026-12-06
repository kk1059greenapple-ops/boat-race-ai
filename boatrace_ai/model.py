"""予想モデル（指示書 4.3 の構造）。

  P(1着=i, 2着=j, 3着=k) = Σ_t P(i が1着) × P(決まり手 t | i が1着)
                               × P(j が2着 | i, t) × P(k が3着 | i, t, j)

- どのモデルも LightGBM。入力は features.FEATURES（オッズ・人気・払戻は入っていない）。
- 120通りは構造上、合計がちょうど1になる。
- 万舟確率 = Σ_組 P(組) × q(組)。q(組)＝「その組で決まった時に払戻が1万円以上になる確率」
  （過去の結果で学習。払戻は正解ラベルとしてだけ使い、入力には使わない）。
"""
from __future__ import annotations

import itertools

import lightgbm as lgb
import numpy as np
import pandas as pd

from .dataset import KEY
from .features import CATEGORICAL, FEATURES, TECHS

PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=63, min_data_in_leaf=200,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              verbose=-1, num_threads=8, seed=1)

W_EXTRA = ["w_course", "w_tech", "rel_w", "w_ex_time_dev", "w_nat_win_rate", "w_rc_remain"]
S_EXTRA = ["s_course", "rel_s", "s_ex_time_dev", "s_nat_win_rate"]
SECOND_FEATURES = FEATURES + W_EXTRA
THIRD_FEATURES = FEATURES + W_EXTRA + S_EXTRA
Q_POS_COLS = ["entry_course", "nat_win_rate_rank", "racer_class", "ex_time_rank", "rc_win", "strength", "motor_top2_dev"]
Q_RACE_COLS = ["stadium", "grade", "race_kind", "pv_wind", "pv_wave", "n_boats", "fixed_entry"]
Q_FEATURES = [f"p{p}_{c}" for p in (1, 2, 3) for c in Q_POS_COLS] + Q_RACE_COLS


def _ds(X, y, feats, cat):
    return lgb.Dataset(X[feats], label=y, categorical_feature=[c for c in cat if c in feats], free_raw_data=False)


def _fit(params, Xtr, ytr, Xva, yva, feats, cat, rounds=3000):
    dtr = _ds(Xtr, ytr, feats, cat)
    dva = _ds(Xva, yva, feats, cat)
    return lgb.train(params, dtr, rounds, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])


# ------------------------------------------------------------------ 学習用の行を作る
def winner_table(X: pd.DataFrame) -> pd.DataFrame:
    w = X[X.place == 1][KEY + ["entry_course", "ex_time_dev", "nat_win_rate", "rc_remain", "race_technique", "boat"]]
    return w.rename(columns={"entry_course": "w_course", "ex_time_dev": "w_ex_time_dev", "nat_win_rate": "w_nat_win_rate",
                             "rc_remain": "w_rc_remain", "race_technique": "w_tech", "boat": "w_boat"})


def second_rows(X: pd.DataFrame) -> pd.DataFrame:
    w = winner_table(X).dropna(subset=["w_tech"])
    S = X.merge(w, on=KEY)
    S = S[S.boat != S.w_boat]
    S = S[S.groupby(KEY).place.transform(lambda s: (s == 2).any())]
    S["rel_w"] = S.entry_course - S.w_course
    S["y"] = (S.place == 2).astype(int)
    return S


def third_rows(X: pd.DataFrame) -> pd.DataFrame:
    S = second_rows(X)
    s = S[S.place == 2][KEY + ["entry_course", "ex_time_dev", "nat_win_rate", "boat"]].rename(
        columns={"entry_course": "s_course", "ex_time_dev": "s_ex_time_dev", "nat_win_rate": "s_nat_win_rate", "boat": "s_boat"})
    T = S.merge(s, on=KEY)
    T = T[T.boat != T.s_boat]
    T = T[T.groupby(KEY).place.transform(lambda s: (s == 3).any())]
    T["rel_s"] = T.entry_course - T.s_course
    T["y"] = (T.place == 3).astype(int)
    return T


def q_rows(X: pd.DataFrame, combos: pd.DataFrame) -> pd.DataFrame:
    """combos: KEY + b1,b2,b3（艇番）。各位置の艇の特徴を横に並べる。"""
    base = X[KEY + ["boat"] + Q_POS_COLS]
    out = combos.copy()
    for p in (1, 2, 3):
        t = base.rename(columns={c: f"p{p}_{c}" for c in Q_POS_COLS}).rename(columns={"boat": f"b{p}"})
        out = out.merge(t, on=KEY + [f"b{p}"], how="left")
    race = X.drop_duplicates(KEY)[KEY + [c for c in Q_RACE_COLS if c not in KEY]]
    return out.merge(race, on=KEY, how="left")


# ------------------------------------------------------------------ モデル本体
class RaceModel:
    def __init__(self):
        self.win = self.tech = self.second = self.third = self.q = None
        self.allowed = None  # course -> 使える決まり手

    # 学習 -----------------------------------------------------------
    def fit(self, Xtr: pd.DataFrame, Xva: pd.DataFrame, log=print):
        p = dict(PARAMS)
        self.win = _fit(p, Xtr, Xtr.win, Xva, Xva.win, FEATURES, CATEGORICAL)
        log(f"win: {self.win.best_iteration} rounds")

        wtr, wva = Xtr[(Xtr.place == 1) & Xtr.race_technique.notna()], Xva[(Xva.place == 1) & Xva.race_technique.notna()]
        cnt = wtr.groupby(["entry_course", "race_technique"]).size().unstack(fill_value=0)
        self.allowed = {int(c): [int(t) for t in TECHS if cnt.loc[c].get(t, 0) >= 5] for c in cnt.index}
        pm = dict(PARAMS, objective="multiclass", num_class=len(TECHS), metric="multi_logloss", num_leaves=31)
        self.tech = _fit(pm, wtr, wtr.race_technique.astype(int) - 1, wva, wva.race_technique.astype(int) - 1, FEATURES, CATEGORICAL)
        log(f"tech: {self.tech.best_iteration} rounds")

        Str, Sva = second_rows(Xtr), second_rows(Xva)
        self.second = _fit(p, Str, Str.y, Sva, Sva.y, SECOND_FEATURES, CATEGORICAL + ["w_tech"])
        log(f"second: {self.second.best_iteration} rounds")
        Ttr, Tva = third_rows(Xtr), third_rows(Xva)
        self.third = _fit(p, Ttr, Ttr.y, Tva, Tva.y, THIRD_FEATURES, CATEGORICAL + ["w_tech"])
        log(f"third: {self.third.best_iteration} rounds")

        def actual(X):
            g = X[X.place <= 3].pivot_table(index=KEY, columns="place", values="boat", aggfunc="first").dropna()
            g.columns = ["b1", "b2", "b3"]
            g = g.astype(int).reset_index()
            pay = X.drop_duplicates(KEY)[KEY + ["trifecta_payout"]]
            g = g.merge(pay, on=KEY)
            g = g[g.trifecta_payout.notna()]
            q = q_rows(X, g)
            q["y"] = (q.trifecta_payout >= 10000).astype(int)
            return q
        Qtr, Qva = actual(Xtr), actual(Xva)
        self.q = _fit(dict(p, num_leaves=31), Qtr, Qtr.y, Qva, Qva.y, Q_FEATURES, ["stadium", "race_kind", "grade"])
        log(f"q: {self.q.best_iteration} rounds")
        return self

    # 予想 -----------------------------------------------------------
    def predict_win(self, X: pd.DataFrame) -> np.ndarray:
        p = self.win.predict(X[FEATURES], num_iteration=self.win.best_iteration)
        s = pd.Series(p, index=X.index).groupby([X[k] for k in KEY]).transform("sum").values
        return p / s

    def predict_tech(self, X: pd.DataFrame) -> np.ndarray:
        """各艇が1着になった場合の決まり手の確率（行＝艇、列＝TECHS）。"""
        p = self.tech.predict(X[FEATURES], num_iteration=self.tech.best_iteration)
        mask = np.zeros_like(p)
        for i, c in enumerate(X.entry_course.values):
            for t in self.allowed.get(int(c), TECHS):
                mask[i, t - 1] = 1
        p = p * mask
        return p / p.sum(axis=1, keepdims=True)

    def predict_combos(self, X: pd.DataFrame, min_tech: float = 1e-3) -> pd.DataFrame:
        """X: いくつかのレースの艇（features.build 済み）。戻り値: KEY, b1, b2, b3, prob（レースごとに合計1）。"""
        X = X.reset_index(drop=True)
        pw = self.predict_win(X)
        pt = self.predict_tech(X)
        X = X.assign(_pw=pw)
        for j, t in enumerate(TECHS):
            X[f"_pt{t}"] = pt[:, j]

        # 1着×決まり手
        W = []
        for t in TECHS:
            w = X[KEY + ["boat", "entry_course", "ex_time_dev", "nat_win_rate", "rc_remain", "_pw", f"_pt{t}"]].copy()
            w["w_tech"] = t
            w["_pwt"] = w._pw * w[f"_pt{t}"]
            W.append(w[w[f"_pt{t}"] >= min_tech].drop(columns=[f"_pt{t}"]))
        W = pd.concat(W).rename(columns={"boat": "w_boat", "entry_course": "w_course", "ex_time_dev": "w_ex_time_dev",
                                         "nat_win_rate": "w_nat_win_rate", "rc_remain": "w_rc_remain"})
        # 1着の確率は、切り捨てた決まり手の分を戻して合計を保つ
        W["_pwt"] = W._pwt / W.groupby(KEY + ["w_boat"])._pwt.transform("sum") * W._pw

        # 2着
        S = X.merge(W, on=KEY)
        S = S[S.boat != S.w_boat]
        S["rel_w"] = S.entry_course - S.w_course
        S["_p2"] = self.second.predict(S[SECOND_FEATURES], num_iteration=self.second.best_iteration)
        S["_p2"] = S._p2 / S.groupby(KEY + ["w_boat", "w_tech"])._p2.transform("sum")
        s = S[KEY + ["w_boat", "w_tech", "boat", "entry_course", "ex_time_dev", "nat_win_rate", "_p2"]].rename(
            columns={"boat": "s_boat", "entry_course": "s_course", "ex_time_dev": "s_ex_time_dev", "nat_win_rate": "s_nat_win_rate"})

        # 3着
        T = S.drop(columns=["_p2"]).merge(s, on=KEY + ["w_boat", "w_tech"])
        T = T[(T.boat != T.s_boat)]
        T["rel_s"] = T.entry_course - T.s_course
        T["_p3"] = self.third.predict(T[THIRD_FEATURES], num_iteration=self.third.best_iteration)
        T["_p3"] = T._p3 / T.groupby(KEY + ["w_boat", "w_tech", "s_boat"])._p3.transform("sum")
        T["prob"] = T._pwt * T._p2 * T._p3
        out = T.groupby(KEY + ["w_boat", "s_boat", "boat"]).prob.sum().reset_index()
        out = out.rename(columns={"w_boat": "b1", "s_boat": "b2", "boat": "b3"})
        out["prob"] = out.prob / out.groupby(KEY).prob.transform("sum")
        return out

    def predict_q(self, X: pd.DataFrame, combos: pd.DataFrame) -> np.ndarray:
        Q = q_rows(X, combos[KEY + ["b1", "b2", "b3"]])
        return self.q.predict(Q[Q_FEATURES], num_iteration=self.q.best_iteration)

    def predict_tech_combo(self, X: pd.DataFrame) -> pd.DataFrame:
        """艇ごとの「1着×決まり手」の確率（画面表示・分析用）。"""
        pw = self.predict_win(X)
        pt = self.predict_tech(X)
        out = X[KEY + ["boat", "entry_course"]].copy()
        for j, t in enumerate(TECHS):
            out[f"p_t{t}"] = pw * pt[:, j]
        return out


def all_combos(boats: list[int]) -> list[tuple[int, int, int]]:
    return list(itertools.permutations(boats, 3))
