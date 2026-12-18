"""シミュレーションのテスト。ネットにも Firebase にもつながない。"""
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from boatrace_ai import ledger as L
from boatrace_ai import results_boaters as RBS
from boatrace_ai import simulation as S
from tests.test_ledger import DAY, TODAY, Fake, _click

P, O = [0.2, 0.1, 0.05], [5.0, 10.0, 33.0]


def test_allocate():
    for m in S.METHODS[:3]:
        for budget in (300, 1000, 10000, 12345):
            a = S.allocate(m, P, O, budget)
            assert sum(a) == budget // 100 * 100 and min(a) >= 100 and all(x % 100 == 0 for x in a)
    assert S.allocate(S.FLAT, P, O, 1000) == [400, 300, 300]
    back = np.array(S.allocate(S.EVEN_PAYOUT, P, O, 10000)) * O
    assert back.max() / back.min() < 1.15      # 100円単位の丸めの分だけずれる
    a = S.allocate(S.BY_PROB, P, O, 10000)
    assert a[0] > a[1] > a[2]
    with pytest.raises(ValueError):
        S.allocate(S.FLAT, P, O, 200)
    with pytest.raises(ValueError):
        S.allocate(S.EVEN_PAYOUT, P, [5.0, np.nan, 3.0], 1000)
    assert sum(S.allocate(S.BY_PROB, P, [np.nan] * 3, 1000)) == 1000


def test_new_sim_drops_zero_and_nan():
    rows = pd.DataFrame({"combo": ["1-2-3", "1-2-4", "1-3-2"], "p": P, "odds": [5.0, np.nan, 33.0]})
    r = S.new_sim(("2026-12-17", 3, 1), "本命", S.MANUAL, rows, [500, 100, 0], "none")
    assert [x["combo"] for x in r["lines"]] == ["1-2-3", "1-2-4"] and "odds" not in r["lines"][1]
    for bad in ([0, 0, 0], [150, 0, 0]):
        with pytest.raises(ValueError):
            S.new_sim(("2026-12-17", 3, 1), "本命", S.MANUAL, rows, bad, "none")


def _panel():
    import pandas as pd
    import streamlit as st
    import sim_page
    from boatrace_ai import recommend as RC
    rows = pd.DataFrame({"combo": ["2-4-1", "2-1-4", "1-2-4"], "p": [0.2, 0.1, 0.05], "odds": st.session_state["odds"]})
    for k in ("ai", "honmei"):
        sim_page.panel(st.session_state["store"], ("2026-12-17", 3, 1), RC.BetSet(k, k, rows, False, 0.35, 3.0, 2.9))


def _page():
    import streamlit as st
    import sim_page
    sim_page.render(st.session_state["store"])


def _open(fn, store, odds=(5.0, 10.0, 33.0)):
    at = AppTest.from_function(fn, default_timeout=30)
    at.session_state["store"], at.session_state["odds"] = store, list(odds)
    at.run()
    assert not at.exception
    return at


def _box(at, label):
    return next(b for b in at.selectbox if b.label == label)


def test_panel_saves_and_page_settles(monkeypatch):
    import ledger_page
    ledger_page._results.clear()
    monkeypatch.setattr(ledger_page.N, "open_api_json", lambda kind, date: DAY)
    monkeypatch.setattr(ledger_page, "_today", lambda: TODAY)
    store = Fake()
    L.save_user(store, {"id": "a" * 12, "name": "たろう", "created_at": "1"})
    L.save_user(store, {"id": "b" * 12, "name": "はなこ", "created_at": "2"})
    at = _open(_panel, store)
    at.button[0].click().run()
    _click(at, "🧮 シミュレーション")                             # 2つの枠を同時に開いても動く
    assert not at.exception and sum(b.label == "この配分で保存" for b in at.button) == 2
    _box(at, "誰のシミュレーション？").set_value("b" * 12).run()
    _box(at, "資金の配分").set_value(S.FLAT).run()
    at.number_input[0].set_value(3000).run()
    _click(at, "この配分で保存")
    sims = list(store.t[L.SIMS].values())
    assert len(sims) == 1 and store.d == {} and at.success
    assert sims[0]["user"] == "b" * 12 and [x["amount"] for x in sims[0]["lines"]] == [1000, 1000, 1000]
    assert sims[0]["set_name"] == "AIのおすすめ" and sims[0]["method"] == S.FLAT

    page = _open(_page, store)
    assert not [e for e in page.expander if "3点" in e.label]      # 最初は たろう：記録なし
    _box(page, "誰のシミュレーション？").set_value("b" * 12).run()
    assert not page.exception
    text = " ".join(m.value for m in page.markdown)
    assert "1100.0%" in text and "+30,000円" in text and "1件中 1件的中" in text
    assert next(iter(store.t[L.SIMS].values()))["result"]["payouts"]["3連単"] == {"2-4-1": 3300}   # 結果も保存される
    assert not [b for b in page.button if "を削除（" in b.label]    # シミュレーションがある人は消せない
    i = next(iter(store.t[L.SIMS]))
    page.checkbox(key=f"lg_c_{i}").check().run()
    page.button(key=f"lg_d_{i}").click().run()
    assert not page.exception and store.t[L.SIMS] == {}


def test_panel_without_odds_and_manual():
    store = Fake()
    at = _open(_panel, store, [np.nan] * 3)
    at.button[0].click().run()
    assert S.EVEN_PAYOUT not in _box(at, "資金の配分").options
    _box(at, "資金の配分").set_value(S.MANUAL).run()
    assert [n.label for n in at.number_input] == ["1-2-4", "2-1-4", "2-4-1"]
    at.number_input[0].set_value(0)
    at.number_input[2].set_value(700)
    _click(at, "この配分で保存")
    r = next(iter(store.t[L.SIMS].values()))
    assert {x["combo"]: x["amount"] for x in r["lines"]} == {"2-1-4": 100, "2-4-1": 700} and r["user"] == L.NO_USER


def _state(places, combo="241", payout=3300, suspended=False):
    s = {"CrawledRaceResult:1": {"isSuspended": suspended, "winningNumber3t1": combo, "resultPayout3t1": payout,
                                 "winningNumberW1": "24", "resultPayoutW1": 160, "winningNumberW2": "12", "resultPayoutW2": 110,
                                 "racers": [{"__ref": f"R:{i}"} for i in range(len(places))]}}
    for i, p in enumerate(places):
        s[f"R:{i}"] = {"boatNumber": i + 1, "chakuPosition": p}
    return s


def _rec(*combos):
    return L.new_record("2026-12-18", 3, 1, "3連単", [{"combo": c, "amount": 1000} for c in combos], "none")


def test_live_result_provisional_then_final():
    live = lambda *a, **k: L.live_result(RBS.live_race(_state(*a, **k), 3, 1), r, TODAY)
    r = _rec("2-4-1", "2-5-1")
    assert live([], combo=None, payout=None) is None and RBS.live_race({}, 3, 1) is None
    r["result"] = live([])                                        # 払戻だけ出た
    assert r["result"]["provisional"] and L.waiting(r) and r["result"]["payouts"]["拡連複"] == {"2-4": 160, "1-2": 110}
    s = L.settle(r)
    assert (s["hit"], s["payout"], s["refund"]) == (True, 33000, 0)
    assert live(["3", "1", "4", "2", None, "5"])["provisional"]   # 着順が一部だけ
    r["result"] = live(["3", "1", "4", "2", "Ｆ", "5"])
    assert not L.waiting(r) and L.settle(r)["refund"] == 1000     # 5号艇の分は返還になる
    r["result"] = live([], combo=None, payout=None, suspended=True)
    assert not L.waiting(r) and L.settle(r)["refund"] == 2000


def test_live_update_waits_and_limits_requests(monkeypatch):
    import ledger_page as sim_page
    sim_page._live.clear()
    calls, now = [], [1_000_000.0]
    monkeypatch.setattr(sim_page, "_today", lambda: TODAY)
    monkeypatch.setattr(sim_page, "_closed", lambda d: {(3, 1): now0})
    state = [_state([], combo=None, payout=None)]
    monkeypatch.setattr(RBS, "fetch_live", lambda d, s, r: calls.append((d, s, r)) or RBS.live_race(state[0], s, r))
    now0, store = now[0], Fake()
    recs = [_rec("2-4-1"), _rec("1-2-3")]
    old = dict(_rec("2-4-1"), date="2026-12-10")
    up = lambda dt_: sim_page._live_update(store, recs + [old], now0 + dt_, L.SIMS)
    assert not up(-600) and not up(300) and calls == []           # 発走前・直後は行かない
    assert not up(600) and not up(601) and len(calls) == 1        # 同じ区切りでは1回、同じレースは1回
    state[0] = _state([])
    assert up(840) and len(calls) == 2 and store.t[L.SIMS][recs[0]["id"]]["result"]["provisional"]
    state[0] = _state(["3", "1", "4", "2", "5", "6"])
    assert up(1500) and len(calls) == 3 and not L.waiting(recs[0])
    assert not up(3000) and len(calls) == 3                       # 確定したら、もう行かない


def test_page_shows_live_result(monkeypatch):
    import ledger_page
    sim_page = ledger_page
    sim_page._live.clear(), sim_page._closed.clear()
    today = ledger_page._today().isoformat()
    monkeypatch.setattr(ledger_page.N, "open_api_json", lambda kind, date: None if kind == "results" else {"programs": [
        {"race_stadium_number": 3, "race_number": 1, "race_closed_at": f"{today} 00:00:00"}]})
    monkeypatch.setattr(sim_page.time, "time", lambda: sim_page._closed(today)[(3, 1)] + 700)
    monkeypatch.setattr(RBS, "fetch_live", lambda d, s, r: RBS.live_race(_state([]), s, r))
    store = Fake()
    r = dict(_rec("2-4-1"), date=today, set_name="本命", method=S.FLAT)
    L.save(store, r, L.SIMS)
    at = _open(_page, store)
    assert any("🎯 的中 +32,000円（速報）" in e.label for e in at.expander)
    assert "3300.0%" in " ".join(m.value for m in at.markdown)
    # 収支ページでも同じように付く
    L.save_user(store, {"id": "a" * 12, "name": "たろう", "created_at": "1"})
    b = L.new_record(today, 3, 1, "拡連複", [{"combo": "2-4", "amount": 1000}], "a" * 12)
    w = L.new_record(today, 3, 1, "単勝", [{"combo": "2", "amount": 1000}], "a" * 12)
    L.save(store, b), L.save(store, w)
    at = _open(_ledger, store)
    labels = [e.label for e in at.expander]
    assert any("拡連複" in x and "🎯 的中 +600円（速報）" in x for x in labels)
    assert any("単勝" in x and "結果待ち" in x for x in labels)        # 払戻がまだ無い買い方は「返還」にしない
    assert store.t[L.PATH][b["id"]]["result"]["provisional"] and "result" not in store.t[L.PATH][w["id"]]


def _ledger():
    import streamlit as st
    import ledger_page
    ledger_page.render(st.session_state["store"])


def test_bought_goes_to_ledger(monkeypatch):
    import ledger_page
    monkeypatch.setattr(ledger_page.N, "open_api_json", lambda kind, date: DAY)
    monkeypatch.setattr(ledger_page, "_today", lambda: TODAY)
    store = Fake()
    uid = "a" * 12
    L.save_user(store, {"id": uid, "name": "たろう", "created_at": "1"})
    sims = []
    for created in ("1", "2"):
        r = L.new_record("2026-12-17", 3, 1, "3連単", [{"combo": c, "amount": 1000, "p": 0.1, "odds": 5.0} for c in ("2-4-1", "1-2-3", "2-1-4")], uid)
        sims.append(dict(r, set_name="本命", method=S.FLAT, created_at=created))
        L.save(store, sims[-1], L.SIMS)
    a, b = (r["id"] for r in sims)
    at = _open(_page, store)
    press = lambda k: at.button(key=k).click().run()   # noqa: E731
    press(f"sm_bb_{a}")                                          # そのまま
    assert not [n for n in at.number_input] and any("3点・合計 3,000円" in m.value for m in at.markdown)
    press(f"sm_bs_{a}")
    assert not at.exception and len(store.d) == 1 and any("収支に追加済み" in x.value for x in at.success)
    got = next(iter(store.d.values()))
    assert got["user"] == uid and got["from_sim"] == a and got["lines"][0] == {"combo": "2-4-1", "amount": 1000}
    assert L.settle(got)["payout"] == 33000                      # 結果も一緒に入る
    assert not [x for x in at.button if x.key == f"sm_bb_{a}"]   # 2回は入れられない

    press(f"sm_bb_{b}")                                          # 変更する
    at.radio(key=f"sm_bm_{b}").set_value("変更する").run()
    at.number_input(key=f"sm_ba_{b}_1-2-3").set_value(0)
    at.number_input(key=f"sm_ba_{b}_2-4-1").set_value(250)
    press(f"sm_bs_{b}")
    assert at.error and "2-4-1" in at.error[0].value and len(store.d) == 1
    at.number_input(key=f"sm_ba_{b}_2-4-1").set_value(500)
    press(f"sm_bs_{b}")
    got = next(r for r in store.d.values() if r["from_sim"] == b)
    assert got["lines"] == [{"combo": "2-4-1", "amount": 500}, {"combo": "2-1-4", "amount": 1000}]
    assert [x["amount"] for x in store.t[L.SIMS][b]["lines"]] == [1000] * 3      # シミュレーションの方は変わらない
    L.delete(store, got["id"])                                   # 収支で消したら、また入れられる
    again = _open(_page, store)
    assert [x for x in again.button if x.key == f"sm_bb_{b}"] and not [x for x in again.button if x.key == f"sm_bb_{a}"]
    led = _open(_ledger, store)
    assert "+30,000円" in " ".join(m.value for m in led.markdown)
