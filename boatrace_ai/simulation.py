"""買い目のシミュレーションの資金配分（2026-12-18 持ち主の指示）。保存と答え合わせは ledger.py、画面は sim_page.py。"""
from __future__ import annotations

import numpy as np

from . import ledger as L
from .betting import allocate_equal_payout

UNIT = 100
EVEN_PAYOUT, FLAT, BY_PROB, MANUAL = "どれが当たっても同じくらい戻る", "全部同じ金額", "当たりやすい目に多く", "自分で決める"
METHODS = [EVEN_PAYOUT, FLAT, BY_PROB, MANUAL]


def allocate(method: str, p, odds, budget: int) -> list[int]:
    """予算を100円単位で振り分ける（どの目も最低100円、合計は予算ちょうど。100円未満の端数は切り捨て）。"""
    k, units = len(p), int(budget) // UNIT
    if k == 0 or units < k:
        raise ValueError(f"{k}点を買うには、最低{k * UNIT:,}円が必要です。")
    if method == EVEN_PAYOUT:
        o = np.asarray(odds, dtype=float)
        if not np.all(o > 0):                       # NaN（オッズがまだ）もここに入る
            raise ValueError("オッズがまだ無い目があるので、この配分は使えません。")
        return [int(x) for x in allocate_equal_payout(o, units * UNIT, UNIT)]
    w = np.ones(k) if method == FLAT else np.asarray(p, dtype=float)
    share = w / w.sum() * (units - k)
    n = np.floor(share + 1e-9).astype(int)
    for i in np.argsort(-(share - n), kind="stable")[:units - k - n.sum()]:
        n[i] += 1
    return [int(x) * UNIT for x in n + 1]


def new_sim(race: tuple[str, int, int], set_name: str, method: str, rows, amounts: list[int], user: str) -> dict:
    """rows：combo, p, odds の表。金額0の目は買わない。オッズは保存した時のもの（答え合わせは確定した払戻でする）。"""
    lines = []
    for r, a in zip(rows.itertuples(), amounts):
        if not a:
            continue
        L.check_amount(a)
        ln = {"combo": r.combo, "amount": int(a), "p": round(float(r.p), 5)}
        if r.odds == r.odds:                        # NaN は保存しない
            ln["odds"] = round(float(r.odds), 1)
        lines.append(ln)
    if not lines:
        raise ValueError("金額を入れた買い目がありません。")
    return dict(L.new_record(*race, "3連単", lines, user), set_name=set_name, method=method)
