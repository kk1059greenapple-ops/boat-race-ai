"""買い目のセット・ライン・マーク・ブレーキのテスト（オッズは手で作る）。"""
import numpy as np
import pandas as pd

from boatrace_ai import recommend as RC


def _d():
    combos = pd.DataFrame({"combo": ["1-2-3", "1-3-2", "2-1-3", "1-2-4", "3-1-2", "4-5-6"],
                           "p": [0.30, 0.20, 0.15, 0.10, 0.05, 0.01]})
    odds = {"1-2-3": 3.0, "1-3-2": 5.0, "2-1-3": 45.0, "1-2-4": 12.0, "3-1-2": 60.0, "4-5-6": 900.0}
    return RC.with_odds(combos, odds), odds


def test_fair_odds_is_inverse_prob():
    d, _ = _d()
    assert np.allclose(d.fair, 1 / d.p)


def test_count_sets_and_bands():
    d, _ = _d()
    ai, hon, chu, man = RC.make_sets(d, "count", 2)
    assert list(ai.rows.combo) == ["1-2-3", "1-3-2"]
    assert list(hon.rows.combo) == ["1-2-3", "1-3-2"]          # 40倍未満
    assert list(chu.rows.combo) == ["2-1-3", "3-1-2"]          # 40〜99倍
    assert list(man.rows.combo) == ["4-5-6"]                    # 足りない時は出せる分だけ
    assert abs(ai.syn_odds - 1 / (1 / 3 + 1 / 5)) < 1e-9
    assert abs(ai.fair - 1 / 0.5) < 1e-9


def test_line_stops_before_dropping_below():
    d, _ = _d()
    ai = RC.make_sets(d, "line", 2)[0]
    # 3倍 → 3と5の合成1.875倍 < 2 なので1点で止まる
    assert list(ai.rows.combo) == ["1-2-3"] and not ai.skipped
    ai = RC.make_sets(d, "line", 5)[0]
    assert ai.skipped and ai.rows.empty                        # 1点目で下回る → 見送り


def test_mark_and_brake():
    d, odds = _d()
    ai = RC.make_sets(d, "count", 6)[0]
    assert RC.recommend_mark(ai) == "honmei"
    assert RC.brake("chuana", 0.70) and not RC.brake("chuana", 0.60) and not RC.brake("honmei", 0.9)
    assert RC.popular_favorite(odds) == 1


def test_chuana_fills_to_count_from_30x_and_up():
    d, _ = _d()
    chu = RC.make_sets(d, "count", 3)[2]
    # 40〜99倍は 2-1-3・3-1-2 の2つ → 30倍以上の残り（4-5-6 の900倍）を足して3点。12倍・5倍・3倍は入れない
    assert sorted(chu.rows.combo) == ["2-1-3", "3-1-2", "4-5-6"]
    hon = RC.make_sets(d, "count", 5)[1]
    assert len(hon.rows) == 3                                   # 本命は今のまま（足りなければ出せる分だけ）
