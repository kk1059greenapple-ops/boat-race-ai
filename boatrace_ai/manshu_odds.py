"""万舟確率特化（オッズ込み）：そのレースが万舟（3連単の払戻1万円以上）になる確率を、AIの予想とオッズの両方から出す。

2026-12-07 持ち主の指示で、AIの本体（オッズを一切使わない予想）とは別に作った参考の数字。
- AIの本体・買い目・万舟確率（オッズなし）・5段階の表示には使わない。画面と毎晩の記録に、別の数字として出すだけ。
- 学習はオッズの確定値（締切時点）で行った。画面では締切前のその時のオッズで計算するので、締切までにオッズが動くと数字も変わる。
- モデルは scripts/train_manshu_odds.py で作る（models/manshu_odds.pkl）。
"""
from __future__ import annotations

import os
import pickle

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(ROOT, "models", "manshu_odds.pkl")

FEATURES = [
    # AIの予想（オッズなし）から
    "ai_manshu", "ai_fav_win", "ai_win1", "ai_top_p", "ai_entropy",
    # オッズから
    "mkt_manshu", "mkt_top", "mkt_entropy", "mkt_fav_win", "mkt_win1", "fav_odds", "n_under10", "overround",
    # AIとオッズを合わせて
    "ai_p_on_100x", "ai_p_on_50x", "ai_mkt_kl", "ai_top_odds", "ai_fav_is_pop",
    # レース
    "stadium", "race_number", "grade", "pv_wind", "pv_wave", "n_boats",
]
CATEGORICAL = ["stadium"]


def _entropy(p):
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def race_features(b1, p, odds, ai_manshu, stadium, race_number, grade, pv_wind, pv_wave) -> dict | None:
    """1レース分。b1・p・odds は120通り（以下）の配列（同じ並び）。odds が無い目は NaN。オッズが無ければ None。"""
    b1 = np.asarray(b1, dtype=int)
    p = np.asarray(p, dtype=float)
    o = np.asarray(odds, dtype=float)
    ok = np.isfinite(o) & (o > 0)
    if ok.sum() < 3:
        return None
    inv = np.where(ok, 1.0 / np.where(ok, o, 1.0), 0.0)
    imp = inv / inv.sum()
    boats = np.unique(b1)
    ai_win = {b: p[b1 == b].sum() for b in boats}
    mk_win = {b: imp[b1 == b].sum() for b in boats}
    ai_fav = max(ai_win, key=ai_win.get)
    mk_fav = max(mk_win, key=mk_win.get)
    top = int(np.argmax(p))
    q = np.clip(imp, 1e-9, 1)
    return {
        "ai_manshu": float(ai_manshu), "ai_fav_win": float(ai_win[ai_fav]), "ai_win1": float(ai_win.get(1, 0.0)),
        "ai_top_p": float(p.max()), "ai_entropy": _entropy(p),
        "mkt_manshu": float(imp[o >= 100].sum()), "mkt_top": float(imp.max()), "mkt_entropy": _entropy(imp),
        "mkt_fav_win": float(mk_win[mk_fav]), "mkt_win1": float(mk_win.get(1, 0.0)), "fav_odds": float(np.nanmin(o[ok])),
        "n_under10": int((o[ok] < 10).sum()), "overround": float(inv.sum()),
        "ai_p_on_100x": float(p[ok & (o >= 100)].sum()), "ai_p_on_50x": float(p[ok & (o >= 50)].sum()),
        "ai_mkt_kl": float((p[ok] * np.log(np.clip(p[ok], 1e-9, 1) / q[ok])).sum()),
        "ai_top_odds": float(o[top]) if ok[top] else np.nan, "ai_fav_is_pop": int(ai_fav == mk_fav),
        "ai_fav_boat": int(ai_fav), "mkt_fav_boat": int(mk_fav),   # 表示用（モデルの材料には入れていない）
        "stadium": int(stadium), "race_number": int(race_number), "grade": float(grade) if grade is not None else np.nan,
        "pv_wind": float(pv_wind) if pv_wind is not None else np.nan,
        "pv_wave": float(pv_wave) if pv_wave is not None else np.nan, "n_boats": int(len(boats)),
    }


# ---- 条件A・B（2026-12-07 持ち主の指示）。feats＝race_features の結果 ＋ "mo"（特化の確率）
def _cond_a(f: dict) -> bool:
    """条件A：特化25%以上・1号艇の人気上の1着率40%未満・G3以上（grade 1〜4）。"""
    return f["mo"] >= 0.25 and f["mkt_win1"] < 0.40 and f["grade"] < 5


def _cond_b(f: dict) -> bool:
    """条件B：特化20%以上・AIの1着本命と人気の1着本命が違う・100倍以上の目にAIが付けた確率が人気（オッズから出した確率）より小さい。"""
    return f["mo"] >= 0.20 and f["ai_fav_is_pop"] == 0 and f["ai_p_on_100x"] < max(f["mkt_manshu"], 1e-3)


CONDITIONS = {"A": _cond_a, "B": _cond_b}
CONDITION_TEXT = {"A": "特化25%以上・1号艇の人気上の1着率40%未満・G3以上",
                  "B": "特化20%以上・AIの本命と人気の本命が違う・AIが100倍以上の目を人気ほど来ると見ていない"}
# 2026年1月1日〜12月6日の全レース（約5万2千、確定オッズ）で、その条件に当てはまったレースの実際の万舟率（3連単1万円以上）。
# 2026-12-14：オリジナル展示の補正（1年分）を入れた予想で数え直した（前は A 288レース 37.8%・B 340レース 31.2%）
CONDITION_STATS = {"A": {"races": 272, "manshu_rate": 0.357}, "B": {"races": 452, "manshu_rate": 0.259}}


GRADE_LABEL = {1: "SG", 2: "G1", 3: "G2", 4: "G3", 5: "一般戦"}


def _p(x) -> str:
    return f"{100 * float(x):.1f}%"


def describe_condition(name: str, f: dict) -> list[str]:
    """条件の中身を1項目ずつ、このレースの値を付けて（画面用）。"""
    if name == "A":
        g = f.get("grade")
        g = GRADE_LABEL.get(int(g), "不明") if g is not None and g == g else "不明"
        return [f"万舟確率特化が25%以上（このレース {_p(f['mo'])}）",
                f"1号艇の人気上の1着率が40%未満（オッズから計算。このレース {_p(f['mkt_win1'])}）",
                f"G3以上のグレードレース（このレース {g}）"]
    if name == "B":
        return [f"万舟確率特化が20%以上（このレース {_p(f['mo'])}）",
                f"AIの1着本命と人気の1着本命が違う（AI {f.get('ai_fav_boat', '?')}号艇・人気 {f.get('mkt_fav_boat', '?')}号艇）",
                f"100倍以上の目が来る確率を、AIは人気（オッズ）ほど高く見ていない"
                f"（AI {_p(f['ai_p_on_100x'])}・人気 {_p(f['mkt_manshu'])}）"]
    return []


def cond_ok(name: str, feats: dict | None) -> bool:
    if not feats or feats.get("mo") is None:
        return False
    try:
        return bool(CONDITIONS[name](feats))
    except (TypeError, ValueError, KeyError):
        return False


def matched_conditions(feats: dict | None) -> list[str]:
    return [k for k in CONDITIONS if cond_ok(k, feats)]


def load(path: str = PATH) -> dict | None:
    return pickle.load(open(path, "rb")) if os.path.exists(path) else None


def predict(model: dict, feats: dict | None) -> float | None:
    """確率（補正後）。オッズが無い時は None。"""
    if not model or feats is None:
        return None
    import pandas as pd
    X = pd.DataFrame([feats])[model["features"]]
    X["stadium"] = pd.Categorical(X.stadium, categories=list(range(1, 25)))
    raw = float(model["booster"].predict(X, num_iteration=model["best_iteration"])[0])
    c = model.get("calibration")
    if c:
        lg = np.log(np.clip(raw, 1e-6, 1 - 1e-6) / (1 - np.clip(raw, 1e-6, 1 - 1e-6)))
        return float(1 / (1 + np.exp(-(c["coef"] * lg + c["intercept"]))))
    return raw
