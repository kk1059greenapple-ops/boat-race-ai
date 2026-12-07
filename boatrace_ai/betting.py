"""買い目・合成オッズ・資金振り分け（成績計算用）。オッズはここで初めて使う（予想の後）。"""
from __future__ import annotations

import numpy as np

BANDS = {"honmei": (0, 40), "chuana": (30, np.inf), "manshu": (100, np.inf)}


def synthetic_odds(odds) -> float:
    o = np.asarray([x for x in odds if x and x > 0], dtype=float)
    return 1.0 / np.sum(1.0 / o) if len(o) else np.nan


def pick_by_count(probs, n: int):
    """当たる確率が高い順に n 点（probs の並び順の index）。"""
    order = np.argsort(-np.asarray(probs), kind="stable")
    return order[:n]


def pick_by_line(probs, odds, line: float):
    """確率が高い順に足し、次を足すと合成オッズが line を下回るところで止める。1点目で下回れば空（見送り）。"""
    order = np.argsort(-np.asarray(probs), kind="stable")
    inv = 0.0
    chosen = []
    for i in order:
        o = odds[i]
        if not o or o <= 0:
            continue
        if 1.0 / (inv + 1.0 / o) < line:
            break
        inv += 1.0 / o
        chosen.append(i)
    return np.array(chosen, dtype=int)


def allocate_equal_payout(odds, budget: int = 10000, unit: int = 100) -> np.ndarray:
    """どの目が当たっても払戻がほぼ同じになるよう、100円単位で振り分ける。

    丸め方：各目に最低100円を置き、残りの100円を「今その目が当たった時の払戻が一番少ない目」に
    1枚ずつ足していく（払戻の最小値を最大にする）。合計はちょうど budget。
    点数×100円が budget を超える時は、確率の高い順に budget/100 点までしか買わない（呼び出し側で並べておく）。
    """
    o = np.asarray(odds, dtype=float)
    n_units = budget // unit
    k = len(o)
    if k == 0:
        return np.zeros(0, dtype=int)
    if k > n_units:
        stake = np.zeros(k, dtype=int)
        stake[:n_units] = 1
        return stake * unit
    stake = np.ones(k, dtype=int)
    for _ in range(n_units - k):
        i = int(np.argmin(stake * o))
        stake[i] += 1
    return stake * unit
