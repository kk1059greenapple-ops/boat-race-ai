import datetime as dt

from boatrace_ai import nightly as N
from boatrace_ai import results_boaters as R

JST = R.JST


def _state(places, suspended=False, combo="125", payout=1040):
    s = {"CrawledRaceResult:1": {"isSuspended": suspended, "winMethod": "逃げ", "weather": "雨", "windSpeed": 2,
                                 "windDirection": 12, "waveHeight": 5, "weatherDegree": 12, "waterDegree": 19,
                                 "winningNumber3t1": combo, "resultPayout3t1": payout,
                                 "racers": [{"__ref": f"CrawledRaceResultRacer:{b}"} for b in range(1, 7)]}}
    for b, p in zip(range(1, 7), places):
        s[f"CrawledRaceResultRacer:{b}"] = {"boatNumber": b, "startSinnyu": b, "startTime": 0.1, "chakuPosition": p}
    return s


def test_place_number():
    assert [R.place_number(x) for x in ["1", "６", "Ｆ", "L", "欠", "転", "エ", "落", None]] == [1, 6, 14, 15, 16, 9, 8, 10, None]


def test_parse_result_and_open_shape():
    r = R.parse_result(_state(["1", "2", "6", "Ｆ", "3", "欠"]))
    assert r["technique"] == 1 and r["weather"] == 3 and r["trifecta"] == [{"combination": "1-2-5", "payout": 1040}]
    assert [b["place"] for b in r["boats"]] == [1, 2, 6, 14, 3, 16]
    raw = {"races": {"03-12": {"stadium": 3, "race_number": 12, "status": "ok", "result": r, "odds": {"1-2-5": 10.4}}}}
    j = R.to_open_results(raw, "2026-12-07")
    RR, RB = N.results_frame(j, "2026-12-07")
    assert RR.trifecta_payout[0] == 1040 and RR.technique[0] == 1
    assert RB.place_raw.tolist() == [1, 2, 6, 14, 3, 16]
    assert R.odds_map(raw) == {(3, 12): {"1-2-5": 10.4}}


def test_not_run_yet_and_suspended():
    assert R.parse_result(_state([None] * 6, combo=None, payout=None)) is None   # まだ走っていない
    assert R.parse_result({}) is None
    r = R.parse_result(_state([None] * 6, suspended=True, combo=None, payout=None))
    assert r["suspended"] and r["trifecta"] == []


def test_previews_from_original():
    raw = {"races": {"03-12": {"exhibition": {"stadium": 3, "race_number": 12, "weather": {"pv_wind": 2, "pv_wave": 5},
                                              "boats": [{"boat": 1, "ex_course": 1, "ex_st": 0.1, "ex_time": 6.8, "tilt": 0}]}}}}
    p = R.previews_from_original(raw, "2026-12-07")["previews"][0]
    assert p["race_wind"] == 2 and p["boats"][0]["racer_exhibition_time"] == 6.8


def test_nightly_includes_today_after_23():
    assert N.last_day(dt.datetime(2026, 12, 8, 23, 5, tzinfo=JST)) == dt.date(2026, 12, 8)
    assert N.last_day(dt.datetime(2026, 12, 8, 22, 59, tzinfo=JST)) == dt.date(2026, 12, 7)
    assert N.last_day(dt.datetime(2026, 12, 9, 3, 0, tzinfo=JST)) == dt.date(2026, 12, 8)
