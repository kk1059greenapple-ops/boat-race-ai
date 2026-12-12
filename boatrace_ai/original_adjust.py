"""オリジナル展示（1周・半周・回り足・直線）で、AIの120通りの確率を少し直す（フェーズ8。2026-12-13 に過去1年分で係数を決め直した）。

仕組み：
  新しい確率(i-j-k) ∝ 今の確率(i-j-k) × exp( Σ_項目 β[1着,項目]·z[i,項目] + β[2着,項目]·z[j,項目] + β[3着,項目]·z[k,項目] )

- z ＝「その艇のタイム − そのレースで値がある艇の平均」を、場・項目ごとのばらつき（標準偏差）で割った値。
  マイナス＝速い。値が無い艇・項目は 0（直さない）。1周と半周は別の項目（第13章：混ぜない）。
- β は scripts/fit_original_adjust.py で、集まった日の実際の着順に合うように決める（オッズは使わない）。
- オリジナル展示が無いレース（江戸川など）・取れていない日は、今の確率のまま。
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

ITEMS = ["isshu", "hanshu", "mawariashi", "chokusen"]
ITEM_LABEL = {"isshu": "1周", "hanshu": "半周", "mawariashi": "回り足", "chokusen": "直線"}
MIN_BOATS = 4      # その項目の値がある艇が4艇未満のレースでは、その項目を使わない
CLIP = 3.0
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(ROOT, "models", "original_adjust.json")


def load(path: str = PATH) -> dict | None:
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else None


def raw_diffs(B: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """B：1行＝1艇（keys, boat, ot_<項目>）。各項目の「レース平均との差」（値が無い・艇が少ない時は NaN）。"""
    out = B[keys + ["boat"]].copy()
    g = B.groupby(keys)
    for it in ITEMS:
        v = pd.to_numeric(B.get(f"ot_{it}"), errors="coerce") if f"ot_{it}" in B else pd.Series(np.nan, index=B.index)
        n = v.groupby([B[k] for k in keys]).transform("count")
        d = v - v.groupby([B[k] for k in keys]).transform("mean")
        out[f"d_{it}"] = d.where(n >= MIN_BOATS)
    return out


def z_scores(D: pd.DataFrame, stadium, sd: dict) -> np.ndarray:
    """raw_diffs の結果 → z（行＝艇、列＝ITEMS）。stadium は行ごとの場番号（Series か 1つの値）。"""
    st = pd.Series(stadium, index=D.index) if np.isscalar(stadium) else pd.Series(np.asarray(stadium), index=D.index)
    Z = np.zeros((len(D), len(ITEMS)))
    for j, it in enumerate(ITEMS):
        s = st.astype(int).astype(str).map(sd[it]["by_stadium"]).fillna(sd[it]["all"]).values
        z = D[f"d_{it}"].values / s
        Z[:, j] = np.clip(np.nan_to_num(z, nan=0.0), -CLIP, CLIP)
    return Z


def combo_score(b1, b2, b3, zmap: dict, beta: np.ndarray) -> np.ndarray:
    """beta：形 (3, len(ITEMS))。zmap：艇番 → z（長さ len(ITEMS)）。"""
    zero = np.zeros(len(ITEMS))
    Z1 = np.array([zmap.get(int(b), zero) for b in b1])
    Z2 = np.array([zmap.get(int(b), zero) for b in b2])
    Z3 = np.array([zmap.get(int(b), zero) for b in b3])
    return Z1 @ beta[0] + Z2 @ beta[1] + Z3 @ beta[2]


def adjust_race(combos: pd.DataFrame, exhibition_boats: list[dict], stadium: int, params: dict) -> tuple[pd.DataFrame, bool]:
    """1レース分の combos（b1,b2,b3,p）の p を直す。戻り値：(直した combos, オリジナル展示を使ったか)。"""
    run = set(combos.b1) | set(combos.b2) | set(combos.b3)
    B = pd.DataFrame([{"k": 0, "boat": b["boat"], **{f"ot_{it}": b.get(f"ot_{it}") for it in ITEMS}}
                      for b in exhibition_boats if b.get("boat") in run])   # 欠場の艇は平均に入れない
    if B.empty:
        return combos, False
    D = raw_diffs(B, ["k"])
    if D[[f"d_{it}" for it in ITEMS]].notna().sum().sum() == 0:
        return combos, False
    Z = z_scores(D, stadium, params["sd"])
    zmap = {int(b): Z[i] for i, b in enumerate(D.boat)}
    beta = np.array(params["beta"])
    s = combo_score(combos.b1.values, combos.b2.values, combos.b3.values, zmap, beta)
    p = combos.p.values * np.exp(s - s.max())
    out = combos.copy()
    out["p"] = p / p.sum()
    return out, True
