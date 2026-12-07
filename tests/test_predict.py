"""予想のテスト：120通りの合計が1、進入コースを変えると計算が変わる、2着・3着が1着によって変わる。"""
import os

import numpy as np
import pytest

from boatrace_ai import fetch, predict as P

FIX = os.path.join(os.path.dirname(__file__), "fixtures")
if not os.path.exists(os.path.join(FIX, "toda_20261206_1R_race-detail.html")):
    pytest.skip("tests/fixtures の取得済みページが無いため飛ばします", allow_module_level=True)


@pytest.fixture(scope="module")
def race():
    st = lambda n: fetch.apollo_state(open(os.path.join(FIX, n), encoding="utf-8").read())  # noqa: E731
    pg = fetch.parse_program(st("toda_20261206_1R_race-detail.html"), "2026-12-06", 2, 1)
    ex = fetch.parse_exhibition(st("toda_20261206_1R_original-tenji.html"), "2026-12-06", 2, 1)
    return P.load_assets(), pg, ex


def test_sum_to_one_and_120(race):
    a, pg, ex = race
    pr = P.predict(a, pg, ex, P.default_entry(pg, ex))
    assert len(pr.combos) == 120 and abs(pr.combos.p.sum() - 1) < 1e-9
    assert 0 < pr.manshu < 1


def test_entry_change_recalculates(race):
    a, pg, ex = race
    e = P.default_entry(pg, ex)
    base = P.predict(a, pg, ex, e)
    e2 = dict(e)
    e2[1], e2[4] = 4, 1
    moved = P.predict(a, pg, ex, e2)
    assert moved.win[4] > base.win[4] + 0.1 and moved.win[1] < base.win[1]


def test_second_depends_on_winner(race):
    a, pg, ex = race
    c = P.predict(a, pg, ex, P.default_entry(pg, ex)).combos
    # 2着の確率は1着の艇によって変わる（1着を条件にしている）。
    # 同じ艇（4号艇）が2着に来る条件付き確率を、1着の艇ごとに比べ、全部同じでないこと
    def cond(w, s=4):
        x = c[c.b1 == w]
        return x[x.b2 == s].p.sum() / x.p.sum()
    vals = [cond(w) for w in (1, 2, 3, 5, 6)]
    assert max(vals) - min(vals) > 0.03


def test_no_odds_in_features():
    from boatrace_ai.features import FEATURES
    from boatrace_ai.model import SECOND_FEATURES, THIRD_FEATURES, Q_FEATURES
    for f in FEATURES + SECOND_FEATURES + THIRD_FEATURES + Q_FEATURES:
        assert not any(w in f for w in ("odds", "payout", "popular", "ninki"))


def test_boat_probs_win_and_top3():
    import itertools
    import pandas as pd
    from boatrace_ai import recommend as RC
    C = pd.DataFrame([dict(b1=a, b2=b, b3=c, p=1 / 120) for a, b, c in itertools.permutations(range(1, 7), 3)])
    bp = RC.boat_probs(C)
    assert list(bp.boat) == [1, 2, 3, 4, 5, 6]
    assert abs(bp.win.sum() - 1) < 1e-9 and abs(bp.top3.sum() - 3) < 1e-9
    C5 = C[(C.b1 != 6) & (C.b2 != 6) & (C.b3 != 6)].copy()
    C5["p"] = 1 / len(C5)
    assert 6 not in set(RC.boat_probs(C5).boat)    # 欠場の艇は出さない


def test_default_entry_with_absent_boat_packs_courses():
    from types import SimpleNamespace
    from boatrace_ai import predict as P
    pg = SimpleNamespace(racers=[{"boat": b, "absent": b == 4} for b in range(1, 7)])
    assert P.default_entry(pg, None) == {1: 1, 2: 2, 3: 3, 5: 4, 6: 5}
    ex = SimpleNamespace(boats=[{"boat": b, "ex_course": c} for b, c in [(1, 1), (2, 3), (3, 2), (5, 4), (6, 5)]])
    assert P.default_entry(pg, ex) == {1: 1, 2: 3, 3: 2, 5: 4, 6: 5}
