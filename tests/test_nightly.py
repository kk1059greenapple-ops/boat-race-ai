"""毎晩の処理（買い目・答え合わせ）と成績の集計のテスト。ネットにはつながない。"""
import itertools
import json

import numpy as np
import pandas as pd

from boatrace_ai import nightly as N
from boatrace_ai import performance as PF

D = pd.Timestamp("2026-12-06")
KEY = {"race_date": D, "stadium": 2, "race_number": 1}


def combos_frame(seed=0):
    rng = np.random.default_rng(seed)
    c = ["-".join(map(str, x)) for x in itertools.permutations(range(1, 7), 3)]
    p = rng.dirichlet(np.ones(120) * 0.5)
    odds = np.round(0.75 / p, 1).clip(1.1, 9999)
    return pd.DataFrame({"combo": c, "p": p, "odds": odds})


def test_make_bets_patterns_and_budget():
    marks, rows = N.make_bets(combos_frame(), KEY, manshu=0.2)
    assert set(marks) == {"mark10", "mark20", "mark30"}
    assert [r["pattern"] for r in rows] == [p[0] for p in N.PATTERNS]
    for r, (_, band, mode, n, _m) in zip(rows, N.PATTERNS):
        stakes = [int(x) for x in r["stakes"].split(",")] if r["stakes"] else []
        assert len(stakes) == r["n"]
        if mode == "count":
            assert r["n"] <= n
        elif r["n"]:
            o = np.array([float(x) for x in r["odds"].split(",")])
            assert 1 / (1 / o).sum() >= n     # 合成オッズがラインを下回らない
        if stakes:
            assert sum(stakes) == 10000 and all(s % 100 == 0 and s >= 100 for s in stakes)
        odds = [float(x) for x in r["odds"].split(",")] if r["odds"] else []
        lo, hi = {"ai": (0, 1e9), "honmei": (0, 40), "chuana": (30, 1e9), "manshu": (100, 1e9)}[band]
        assert all(lo <= o < hi for o in odds)


def test_manshu_mode_only_when_manshu_high():
    _, low = N.make_bets(combos_frame(), KEY, manshu=0.10)
    _, high = N.make_bets(combos_frame(), KEY, manshu=0.15)
    for lo, hi, p in zip(low, high, N.PATTERNS):
        if isinstance(p[4], str):
            assert lo["n"] == 0 and hi["n"] == 0          # 条件A・B は特化の材料が無ければ買わない
        elif p[4] is not None:
            assert lo["n"] == 0 and lo["stake_total"] == 0 and hi["n"] > 0
        else:
            assert lo["combos"] == hi["combos"]


def test_condition_patterns_follow_feats():
    base = dict(mo=0.30, mkt_win1=0.30, grade=4.0, ai_fav_is_pop=0, ai_p_on_100x=0.05, mkt_manshu=0.10)
    def n_of(feats, cond):
        _, rows = N.make_bets(combos_frame(), KEY, manshu=0.20, feats=feats)
        return {r["pattern"]: r["n"] for r in rows if f"条件{cond}" in r["pattern"]}
    assert all(v > 0 for v in n_of(base, "A").values()) and all(v > 0 for v in n_of(base, "B").values())
    assert all(v == 0 for v in n_of(dict(base, grade=5.0), "A").values())       # 一般戦は条件Aに入らない
    assert all(v == 0 for v in n_of(dict(base, mo=0.22), "A").values())          # 特化25%未満
    assert all(v > 0 for v in n_of(dict(base, mo=0.22), "B").values())           # 条件Bは20%以上でよい
    assert all(v == 0 for v in n_of(dict(base, ai_fav_is_pop=1), "B").values())  # 本命が同じなら入らない
    assert all(v == 0 for v in n_of(dict(base, ai_p_on_100x=0.2), "B").values())
    assert all(v == 0 for v in n_of(dict(base, mo=None), "A").values())          # 特化が無ければ買わない
    assert all(v == 0 for v in n_of(dict(base, grade=float("nan")), "A").values())


def _results(tri, places):
    RR = pd.DataFrame([dict(KEY, technique=1, trifecta=json.dumps([{"combination": c, "payout": p} for c, p in tri]))])
    RB = pd.DataFrame([dict(KEY, boat=b, place_raw=pl) for b, pl in places.items()])
    return RR, RB


def _bet(combos, stakes):
    return pd.DataFrame([dict(KEY, pattern="AIのおすすめ 10点", n=len(combos), combos=",".join(combos),
                              stakes=",".join(map(str, stakes)))])


def test_settle_hit_refund_deadheat_cancel():
    # 当たり：1-2-3 に 300円、払戻 1,500円 → 4,500円
    RR, RB = _results([("1-2-3", 1500)], {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6})
    s = N.settle_bets(_bet(["1-2-3", "1-3-2"], [300, 9700]), RR, RB).iloc[0]
    assert s.hit and s.payout == 4500 and s.refund == 0 and s.investment == 10000
    # 6号艇がフライング → 6 を含む目は返還し、投資額から引く
    RR, RB = _results([("1-2-3", 1500)], {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 14})
    s = N.settle_bets(_bet(["1-2-6", "1-3-2"], [5000, 5000]), RR, RB).iloc[0]
    assert not s.hit and s.refund == 5000 and s.investment == 5000 and s.payout == 0
    # 2着同着：当たりの目が2つ
    RR, RB = _results([("2-5-1", 3720), ("2-5-4", 10770)], {1: 3, 2: 1, 3: 6, 4: 3, 5: 2, 6: 5})
    s = N.settle_bets(_bet(["2-5-1", "2-5-4"], [500, 200]), RR, RB).iloc[0]
    assert s.hit and s.payout == 5 * 3720 + 2 * 10770
    # 中止（3連単の払戻なし）→ 全部返還
    RR, RB = _results([], {b: None for b in range(1, 7)})
    s = N.settle_bets(_bet(["1-2-3"], [10000]), RR, RB).iloc[0]
    assert s.refund == 10000 and s.investment == 0 and not s.hit


def test_summarize_and_by_mark():
    rows = []
    for i, (mark, hit, pay) in enumerate([("honmei", True, 15000), ("honmei", False, 0), ("manshu", True, 30000)]):
        for name in PF.PATTERN_NAMES:
            rows.append(dict(race_date=D, stadium=2, race_number=i + 1, pattern=name, investment=10000, payout=pay,
                             hit=hit, mark10=mark, mark20=mark, mark30=mark))
    d = pd.DataFrame(rows)
    d["bought"] = d.investment > 0
    s = PF.summarize(d)
    r = s[s.pattern == "AIのおすすめ 10点"].iloc[0]
    assert r.races == 3 and r.hits == 2 and r.investment == 30000 and r.payout == 45000 and r.profit == 15000
    assert np.isclose(r.roi, 1.5) and np.isclose(r.hit_rate, 2 / 3)
    m = PF.by_mark(d, 10)
    assert set(m.mark.astype(str)) == {"本命", "万舟"}
    assert m[(m.mark == "本命") & (m.pattern == "本命モード 6点")].races.iloc[0] == 2
    assert PF.filter_period(d, "day", "2026-12-07").empty
    assert len(PF.filter_period(d, "week", "2026-11-30")) == len(d)


def test_records_from_open_absent_and_zero():
    """Open API の 0（データなし）は空にし、展示に出ていない艇は欠場にする。"""
    prog = {"programs": [{"race_date": "2026-12-06", "race_stadium_number": 2, "race_number": 1, "race_grade_number": 5,
                          "race_title": "t", "race_subtitle": "s", "race_distance": 1800, "race_closed_at": None,
                          "boats": [{"racer_boat_number": b, "racer_number": 4000 + b, "racer_weight": 0 if b == 2 else 52}
                                    for b in range(1, 7)]}]}
    prev = {"previews": [{"race_stadium_number": 2, "race_number": 1, "race_wind": 3,
                          "boats": [{"racer_boat_number": b, "racer_course_number": None if b == 6 else b,
                                     "racer_exhibition_time": 0 if b == 6 else 6.8, "racer_start_timing": 0.1}
                                    for b in range(1, 7)]}]}
    (pg, ex), = N.records_from_open(prog, prev)
    assert [r["absent"] for r in pg.racers] == [False] * 5 + [True]
    assert pg.racers[1]["weight"] is None
    assert ex.boats[5]["ex_time"] is None and ex.has_exhibition and ex.weather["pv_wind"] == 3
    (pg2, ex2), = N.records_from_open(prog, None)
    assert ex2 is None and not any(r["absent"] for r in pg2.racers)


def test_add_original_merges_values():
    prog = {"programs": [{"race_date": "2026-12-06", "race_stadium_number": 2, "race_number": 1, "race_grade_number": 5,
                          "race_title": "t", "race_subtitle": "s", "race_distance": 1800, "race_closed_at": None,
                          "boats": [{"racer_boat_number": b, "racer_number": 4000 + b} for b in range(1, 7)]}]}
    prev = {"previews": [{"race_stadium_number": 2, "race_number": 1,
                          "boats": [{"racer_boat_number": b, "racer_course_number": b, "racer_exhibition_time": 6.8}
                                    for b in range(1, 7)]}]}
    orig = {(2, 1): ("直線なし", [{"boat": b, "ot_isshu": 37.0 + b, "ot_chokusen": None} for b in range(1, 7)])}
    (pg, ex), = N.add_original(N.records_from_open(prog, prev), orig)
    assert ex.original_status == "直線なし" and ex.boats[2]["ot_isshu"] == 40.0 and ex.boats[2]["ot_chokusen"] is None
    (pg, ex), = N.add_original(N.records_from_open(prog, prev), None)
    assert "ot_isshu" not in ex.boats[0]
