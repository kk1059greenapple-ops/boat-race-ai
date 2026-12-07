"""万舟確率特化（オッズ込み）のテスト。ネットにはつながない。"""
import itertools

import numpy as np

from boatrace_ai import manshu_odds as MO


def _race(odds_scale=1.0):
    c = list(itertools.permutations(range(1, 7), 3))
    b1 = np.array([x[0] for x in c])
    p = np.where(b1 == 1, 3.0, 1.0)
    p = p / p.sum()
    odds = np.round(0.75 / p * odds_scale, 1)
    return b1, p, odds


def test_features_and_probability():
    b1, p, odds = _race()
    f = MO.race_features(b1, p, odds, 0.15, 2, 5, 5, 3, 2)
    assert set(MO.FEATURES) <= set(f)
    assert abs(f["ai_win1"] - p[b1 == 1].sum()) < 1e-9 and 0 <= f["mkt_manshu"] <= 1
    m = MO.load()
    if m:   # モデルがある時は 0〜1 の確率が出る
        v = MO.predict(m, f)
        assert 0 < v < 1
    # オッズが無い時は出さない
    assert MO.race_features(b1, p, np.full(len(p), np.nan), 0.15, 2, 5, 5, 3, 2) is None
    assert MO.predict(m, None) is None


def test_matched_conditions():
    f = dict(mo=0.30, mkt_win1=0.30, grade=4.0, ai_fav_is_pop=0, ai_p_on_100x=0.05, mkt_manshu=0.10)
    assert MO.matched_conditions(f) == ["A", "B"]
    assert MO.matched_conditions(dict(f, grade=5.0)) == ["B"]
    assert MO.matched_conditions(dict(f, mo=0.22, ai_fav_is_pop=1)) == []
    assert MO.matched_conditions(None) == [] and MO.matched_conditions(dict(f, mo=None)) == []
    assert set(MO.CONDITION_STATS) == set(MO.CONDITIONS) == set(MO.CONDITION_TEXT)


def test_describe_condition_shows_race_values():
    f = dict(mo=0.30, mkt_win1=0.32, grade=2.0, ai_fav_is_pop=0, ai_fav_boat=3, mkt_fav_boat=1, ai_p_on_100x=0.05, mkt_manshu=0.10)
    a = MO.describe_condition("A", f)
    assert len(a) == 3 and "30.0%" in a[0] and "32.0%" in a[1] and "G1" in a[2]
    b = MO.describe_condition("B", f)
    assert len(b) == 3 and "AI 3号艇・人気 1号艇" in b[1] and "AI 5.0%・人気 10.0%" in b[2]
    assert "不明" in MO.describe_condition("A", dict(f, grade=float("nan")))[2]
