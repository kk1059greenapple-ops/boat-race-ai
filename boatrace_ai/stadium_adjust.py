"""場ごとの、1号艇の1着率の仕上げの補正（2026-12-18 持ち主の指示）。

AI は場も材料にして予想しているが、それでも実際の結果とずれる場がある（戸田は1年を通して約6ポイント高め、児島は2026年後半に約9ポイント高め）。
- 直近180日の「AIの1号艇の1着率」と「実際に1着だったか」を場ごとに比べ、はっきりずれている場（MIN_Z 以上）だけ直す。ほかの場は直さない。
- 直す量は logit の足し算。レース数が少ない時に大きく直しすぎないよう、0 に寄せる（TAU）。
- 1号艇が1着の目を全部同じ倍率で上げ下げし、残りの目は合計が1になるようにそろえる（2・3着の並びの比は変えない）。
- 前の期間だけで決めて次の月に試した検証（2026-06-07〜12-17）：1着率の正確さは少し良くなる。買い目の回収率は変わらない。
係数は models/stadium_adjust.json。AI を学習し直すとずれも変わるので、scripts/monthly_retrain.py が毎月作り直す。
今のAIのまま決め直す時は scripts/fit_stadium_adjust.py。
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(ROOT, "models", "stadium_adjust.json")
DAYS = 180
TAU = 0.2       # 場ごとのずれ（logit）の、ふつうのばらつき
MIN_Z = 2.0     # 予想と実際の差が、偶然のばらつきの何倍以上なら直すか


def _sg(x):
    return 1 / (1 + np.exp(-x))


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def load(path: str = PATH) -> dict | None:
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else None


def fit(D: pd.DataFrame) -> dict[str, dict]:
    """D：1行＝1レース（stadium, p＝補正前の1号艇の1着率, y＝1号艇が1着なら1）。場ごとの補正の量。use が False の場は直さない。"""
    out = {}
    for s, g in D.groupby("stadium"):
        z0, y = _logit(g.p), g.y.values.astype(float)
        q = _sg(z0)
        z = (y - q).sum() / np.sqrt((q * (1 - q)).sum())
        a = 0.0
        for _ in range(30):
            q = _sg(z0 + a)
            a -= ((q - y).sum() + a / TAU ** 2) / ((q * (1 - q)).sum() + 1 / TAU ** 2)
        out[str(int(s))] = {"offset": round(float(a), 4), "z": round(float(z), 2), "races": int(len(g)),
                            "predicted": round(float(g.p.mean()), 4), "actual": round(float(y.mean()), 4),
                            "use": bool(abs(z) >= MIN_Z)}
    return out


def save(stadiums: dict, fit_from: str, fit_to: str, made_at: str, path: str = PATH) -> None:
    json.dump({"_説明": "場ごとの1号艇の1着率の補正（logit に足す量）。use が true の場だけ使う。boatrace_ai/stadium_adjust.py 参照",
               "fit_from": fit_from, "fit_to": fit_to, "made_at": made_at, "stadiums": stadiums},
              open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def adjust_race(combos: pd.DataFrame, stadium: int, params: dict | None) -> tuple[pd.DataFrame, float]:
    """1レース分の combos（b1,b2,b3,p。p の合計は1）を直す。戻り値：(直した combos, 足した量。直さない時は 0.0)。"""
    s = ((params or {}).get("stadiums") or {}).get(str(int(stadium)))
    one = combos.b1.values == 1
    if not s or not s["use"] or not one.any() or one.all():
        return combos, 0.0
    p = combos.p.values
    w = p[one].sum()
    w2 = float(_sg(_logit(w) + s["offset"]))
    out = combos.copy()
    out["p"] = np.where(one, p * w2 / w, p * (1 - w2) / (1 - w))
    return out, float(s["offset"])
