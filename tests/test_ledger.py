"""収支の記録のテスト。ネットにも Firebase にもつながない。"""
import copy
import datetime as dt

import pytest
import requests
from streamlit.testing.v1 import AppTest

from boatrace_ai import ledger as L
from boatrace_ai.storage import FirebaseStore, StoreError

DAY = {"results": [
    {"race_stadium_number": 3, "race_number": 1,
     "boats": [{"racer_boat_number": b, "racer_place_number": p} for b, p in ((1, 3), (2, 1), (3, 4), (4, 2), (5, 16), (6, 5))],
     "payouts": {"trifecta": [{"combination": "2-4-1", "payout": 3300}], "trio": [{"combination": "1=2=4", "payout": 190}],
                 "exacta": [{"combination": "2-4", "payout": 1830}], "win": [{"combination": "2", "payout": 290}],
                 "quinella_place": [{"combination": "2=4", "payout": 160}, {"combination": "1=2", "payout": 110}]}},
    {"race_stadium_number": 3, "race_number": 2, "boats": [], "payouts": {"trifecta": []}}]}
TODAY = dt.date(2026, 12, 18)


def combos(text, t="3連単", a=None):
    return [x["combo"] for x in L.parse_bets(text, t, a)]


def test_parse():
    assert combos("1-2-3 １－３－２\n214") == ["1-2-3", "1-3-2", "2-1-4"]
    assert combos("1-23-234") == ["1-2-3", "1-2-4", "1-3-2", "1-3-4"]
    assert combos("3=1=2, 1-2-3", "3連複") == ["1-2-3"]
    assert combos("1 3", "単勝") == ["1", "3"] and combos("4-2", "2連複") == ["2-4"]
    assert L.parse_bets("1-2-3:500 1-2-4", "3連単", 200) == [{"combo": "1-2-3", "amount": 500}, {"combo": "1-2-4", "amount": 200}]
    assert L.parse_bets("1-2-3", "3連単") == [{"combo": "1-2-3"}]
    for bad in ("", "1-2", "1-2-7", "1-1-1", "abc", "1-2-3:150", "1-2-3:500 1-2-3:300", "1234"):
        with pytest.raises(ValueError):
            L.parse_bets(bad, "3連単")


def rec(text, t="3連単", a=None, rn=1, date="2026-12-17"):
    r = L.new_record(date, 3, rn, t, L.parse_bets(text, t, a))
    r["result"] = L.find_result(DAY, r, TODAY)
    return r


def test_settle_hit_refund_and_assumed_amount():
    s = L.settle(rec("2-4-1 2-1-4 2-4-5", a=500))          # 5号艇は欠場 → 返還
    assert (s["stake"], s["refund"], s["payout"], s["hit"]) == (1000, 500, 16500, True)
    s = L.settle(rec("2-4-1"))
    assert s["assumed"] and (s["stake"], s["payout"]) == (100, 3300)
    assert L.settle(rec("1-2-4", "3連複", 1000))["payout"] == 1900
    assert L.settle(rec("2-4 1-2 1-6", "拡連複", 100))["hit_points"] == 2
    assert L.settle(rec("2-1", "2連単", 100))["hit"] is False


def test_not_yet_and_cancelled():
    r = rec("1-2-3", rn=2)
    assert r["result"] is None and L.settle(r)["settled"] is False
    r["result"] = L.find_result(DAY, r, TODAY + dt.timedelta(days=1))
    s = L.settle(r)
    assert s["settled"] and s["refund"] == 100 and s["stake"] == 0


def test_summary_counts_a_race_once():
    d = L.table([rec("2-4-1", a=100), rec("1-2", "2連単", 300), rec("1-2-3", rn=2), rec("5-1-2", a=100)])
    s = L.summarize(d)
    assert (s["races"], s["hit_races"], s["stake"], s["payout"], s["profit"]) == (1, 1, 400, 3300, 2900)
    assert L.summarize(L.table([]))["roi"] is None


class Fake:
    def __init__(self):
        self.d = {}

    def get(self, path):
        return copy.deepcopy(self.d) or None

    def put(self, path, v):
        self.d[path.rsplit("/", 1)[1]] = copy.deepcopy(v)

    def delete(self, path):
        del self.d[path.rsplit("/", 1)[1]]


def test_delete_needs_an_id():
    with pytest.raises(ValueError):
        L.delete(Fake(), "")


def _script():
    import streamlit as st
    import ledger_page
    ledger_page.render(st.session_state["store"])


def _open(store):
    at = AppTest.from_function(_script, default_timeout=30)
    at.session_state["store"] = store
    return at.run()


def test_page_saves_and_survives_restart(monkeypatch):
    import ledger_page
    monkeypatch.setattr(ledger_page.N, "open_api_json", lambda kind, date: DAY if kind == "results" else
                        {"programs": [{"race_stadium_number": 3, "race_number": 1}]})
    monkeypatch.setattr(ledger_page, "_today", lambda: TODAY)
    store = Fake()
    at = _open(store)
    assert not at.exception
    at.date_input(key="lg_date").set_value(dt.date(2026, 12, 17))
    at.selectbox(key="lg_stadium").set_value(3)
    at.text_area(key="lg_text").set_value("2-4-1 2-1-4")
    at.number_input(key="lg_amount").set_value(500)
    next(b for b in at.button if b.label == "記録する").click().run()
    assert not at.exception and len(store.d) == 1 and at.success
    assert next(iter(store.d.values()))["result"]["payouts"]["3連単"] == {"2-4-1": 3300}
    again = _open(store)                                       # アプリを開き直しても残っている
    page = " ".join(m.value for m in again.markdown)
    assert "1650.0%" in page and "100.0%" in page and "+15,500円" in page
    at.selectbox(key="lg_race").set_value(5)                   # 開催が無いレースは断り、入力は残す
    at.text_area(key="lg_text").set_value("1-2-3")
    next(b for b in at.button if b.label == "記録する").click().run()
    assert at.error and len(store.d) == 1 and at.text_area(key="lg_text").value == "1-2-3"
    i = next(iter(store.d))
    again.checkbox(key=f"lg_c_{i}").check().run()
    again.button(key=f"lg_d_{i}").click().run()
    assert not again.exception and store.d == {}


def test_store_error_hides_secret(monkeypatch):
    def boom(method, url, params, **k):
        raise requests.ConnectionError(f"{url}?auth={params['auth']}")
    monkeypatch.setattr(requests, "request", boom)
    with pytest.raises(StoreError) as e:
        FirebaseStore("https://x.test", "himitsu").get("v2/a")
    assert "himitsu" not in str(e.value)
    assert e.value.__context__ is None
