"""買い目の4セット・点数／ライン・おすすめマーク・ブレーキ・人気とのズレ（指示書 5〜6章）。

ここで初めてオッズを使う。AIの確率（補正後）はすでに出ている前提。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .betting import synthetic_odds

SETS = [("ai", "AIのおすすめ", 0, np.inf), ("honmei", "本命モード", 0, 40), ("chuana", "中穴モード", 40, 100),
        ("manshu", "万舟モード", 100, np.inf)]
LINES = [2, 3, 5, 10]
COUNTS = [6, 10, 15, 20, 30, 40]
CHUANA_FILL_MIN = 30  # 点数で出す時、中穴（40〜99倍）の目が足りなければ、30倍以上の残りの目から確率の高い順に足す（2026-12-08 持ち主の指示）
SMALL_PROB = 0.01   # これより小さい確率の目は、適正オッズを「目安」と表示


@dataclass
class BetSet:
    key: str
    name: str
    rows: pd.DataFrame      # combo, p, fair, odds
    skipped: bool           # ラインで「見送り」
    total_p: float
    syn_odds: float
    fair: float


def with_odds(combos: pd.DataFrame, odds: dict) -> pd.DataFrame:
    d = combos.copy()
    d["odds"] = d.combo.map(odds)
    d["fair"] = 1.0 / d.p
    return d


def _finish(key, name, rows, skipped=False):
    tp = float(rows.p.sum()) if len(rows) else 0.0
    return BetSet(key, name, rows, skipped, tp, synthetic_odds(rows.odds.dropna()) if len(rows) else np.nan,
                  1.0 / tp if tp > 0 else np.nan)


def make_sets(d: pd.DataFrame, mode: str, value: float, member_odds: dict | None = None) -> list[BetSet]:
    """mode: "count"（点数）か "line"（合成オッズのライン）。
    member_odds：どの目を選ぶかを決めるオッズ（「買い目を検索」した時のもの）。表示のオッズは d.odds（最新）。"""
    d = d.sort_values("p", ascending=False)
    sel = d.combo.map(member_odds) if member_odds is not None else d.odds
    out = []
    for key, name, lo, hi in SETS:
        if key == "ai":
            cand = d
        else:
            cand = d[(sel >= lo) & (sel < hi)]
        if mode == "count":
            rows = cand.head(int(value))
            if key == "chuana" and len(rows) < int(value):
                extra = d[(sel >= CHUANA_FILL_MIN) & ~d.index.isin(rows.index)]
                rows = pd.concat([rows, extra.head(int(value) - len(rows))]).sort_values("p", ascending=False)
            out.append(_finish(key, name, rows))
            continue
        # ライン：確率の高い順に足し、次を足すと合成オッズがラインを下回る所で止める
        inv, chosen = 0.0, []
        so = sel.loc[cand.index]
        for idx, o in so.items():
            if not o or np.isnan(o) or o <= 0:
                continue
            if 1.0 / (inv + 1.0 / o) < value:
                break
            inv += 1.0 / o
            chosen.append(idx)
        rows = cand.loc[chosen]
        out.append(_finish(key, name, rows, skipped=len(rows) == 0))
    return out


def count_table(d: pd.DataFrame) -> pd.DataFrame:
    """点数ごとの「当たる確率」と「合成オッズ」（AIのおすすめ）。"""
    d = d.sort_values("p", ascending=False)
    rows = []
    for n in COUNTS:
        s = d.head(n)
        rows.append({"点数": n, "当たる確率": s.p.sum(), "合成オッズ": synthetic_odds(s.odds.dropna())})
    return pd.DataFrame(rows)


def recommend_mark(ai_set: BetSet, member_odds: dict | None = None) -> str | None:
    """表示中の「AIのおすすめ」を 40倍未満・40〜99倍・100倍以上に分け、当たる確率の合計が一番大きい価格帯。"""
    r = ai_set.rows
    if r.empty:
        return None
    o = r.combo.map(member_odds) if member_odds is not None else r.odds
    if o.isna().all():
        return None
    band = np.select([o < 40, o < 100], ["honmei", "chuana"], "manshu")
    band = pd.Series(band, index=r.index)[o.notna()]
    return r.loc[band.index].groupby(band).p.sum().idxmax()


def brake(mark: str | None, favorite_win: float, threshold: float = 0.65) -> bool:
    return mark in ("chuana", "manshu") and favorite_win >= threshold


def popular_favorite(odds: dict) -> int | None:
    """3連単オッズから頭ごとに Σ(1/オッズ) を出し、一番売れている艇。"""
    if not odds:
        return None
    s = {}
    for c, o in odds.items():
        if o and o > 0:
            h = int(c.split("-")[0])
            s[h] = s.get(h, 0) + 1 / o
    return max(s, key=s.get) if s else None


def boat_probs(combos: pd.DataFrame) -> pd.DataFrame:
    """120通り（b1,b2,b3,p）から、艇ごとの1着率と3連対率（3着以内に入る確率）。欠場の艇は入らない。"""
    rows = []
    for b in sorted(set(combos.b1) | set(combos.b2) | set(combos.b3)):
        rows.append({"boat": int(b), "win": float(combos.p[combos.b1 == b].sum()),
                     "top3": float(combos.p[(combos.b1 == b) | (combos.b2 == b) | (combos.b3 == b)].sum())})
    return pd.DataFrame(rows, columns=["boat", "win", "top3"])
