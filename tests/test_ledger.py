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


@pytest.fixture(autouse=True)
def _no_cache():
    """前のテストで取った結果・開催を使い回さない。"""
    import ledger_page
    ledger_page._results.clear()
    ledger_page._races.clear()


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
    """パスごとの入れ物（Firebase の代わり）。"""
    def __init__(self):
        self.t = {L.PATH: {}, L.USERS: {}, L.SIMS: {}}

    @property
    def d(self):
        return self.t[L.PATH]

    def get(self, path):
        return copy.deepcopy(self.t[path]) or None

    def put(self, path, v):
        p, i = path.rsplit("/", 1)
        self.t[p][i] = copy.deepcopy(v)

    def delete(self, path):
        p, i = path.rsplit("/", 1)
        del self.t[p][i]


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


def _click(at, label):
    next(b for b in at.button if b.label == label).click().run()
    assert not at.exception


def _add_user(at, name):
    at.text_input(key="lg_new_name").set_value(name)
    _click(at, "ユーザーを追加")


def _pick(at, *cols):
    """1着・2着・3着の艇番を選んで、一覧に追加する。"""
    for i, c in enumerate(cols):
        at.button_group(key=f"lg_p{i}").set_value(c).run()
    at.button(key="lg_pick").click().run()
    assert not at.exception


def test_users_have_separate_ledgers(monkeypatch):
    import ledger_page
    monkeypatch.setattr(ledger_page.N, "open_api_json", lambda kind, date: None)
    store = Fake()
    old = L.new_record("2026-12-17", 3, 1, "3連単", [{"combo": "1-2-3"}])
    del old["user"]                                            # 人ごとに分ける前の記録
    L.save(store, old)
    at = _open(store)
    assert at.selectbox(key="lg_user").options == ["名前なし"]
    _add_user(at, "たろう")
    _add_user(at, " たろう ")
    assert at.error and len(store.t[L.USERS]) == 1             # 同じ名前は断る
    _add_user(at, "はなこ")
    taro, hana = (u["id"] for u in L.load_users(store))
    assert at.selectbox(key="lg_user").value == hana
    _pick(at, [1], [2], [3, 4])
    _click(at, "記録する")
    assert [r["user"] for r in store.d.values() if "user" in r] == [hana]
    labels = lambda: [e.label for e in at.expander if "3連単" in e.label]   # noqa: E731
    assert len(labels()) == 1 and "2点" in labels()[0]
    assert not [b for b in at.button if "を削除（" in b.label]               # 記録がある人は消せない
    at.selectbox(key="lg_user").set_value(taro).run()
    assert labels() == []
    at.text_input(key=f"lg_name_{taro}").set_value("次郎")
    _click(at, "名前を変更")
    assert store.t[L.USERS][taro]["name"] == "次郎"
    _click(at, "「次郎」を削除（記録が無い人だけ）")
    assert list(store.t[L.USERS]) == [hana] and len(store.d) == 2
    at.selectbox(key="lg_user").set_value(L.NO_USER).run()
    assert len(labels()) == 1 and "1点" in labels()[0]
    at2 = AppTest.from_function(_script, default_timeout=30)   # 開き直しても URL の人のまま
    at2.session_state["store"] = store
    at2.query_params["user"] = L.NO_USER
    assert at2.run().selectbox(key="lg_user").value == L.NO_USER


def test_page_saves_and_survives_restart(monkeypatch):
    import ledger_page
    monkeypatch.setattr(ledger_page.N, "open_api_json", lambda kind, date: DAY if kind == "results" else
                        {"programs": [{"race_stadium_number": 3, "race_number": 1}]})
    monkeypatch.setattr(ledger_page, "_today", lambda: TODAY)
    store = Fake()
    at = _open(store)
    assert not at.exception and not [b for b in at.button if b.label == "記録する"]   # 人を追加するまで記録できない
    _add_user(at, "たろう")
    at.date_input(key="lg_date").set_value(dt.date(2026, 12, 17))
    at.selectbox(key="lg_stadium").set_value(3)
    at.number_input(key="lg_unit").set_value(500)
    _pick(at, [2], [1, 4], [1, 4])
    next(b for b in at.button if b.label == "記録する").click().run()
    assert not at.exception and len(store.d) == 1 and at.success
    assert next(iter(store.d.values()))["result"]["payouts"]["3連単"] == {"2-4-1": 3300}
    again = _open(store)                                       # アプリを開き直しても残っている
    page = " ".join(m.value for m in again.markdown)
    assert "1650.0%" in page and "100.0%" in page and "+15,500円" in page
    at.selectbox(key="lg_race").set_value(5)                   # 開催が無いレースは断り、入力は残す
    _pick(at, [1], [2], [3])
    next(b for b in at.button if b.label == "記録する").click().run()
    assert at.error and len(store.d) == 1 and at.number_input(key="lg_a_3連単_1-2-3").value == 500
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


def test_pick_bets_and_amounts(monkeypatch):
    import ledger_page
    monkeypatch.setattr(ledger_page.N, "open_api_json", lambda kind, date: None)
    store = Fake()
    at = _open(store)
    _add_user(at, "たろう")
    assert at.button(key="lg_pick").disabled
    at.button_group(key="lg_p0").set_value([1]).run()
    assert at.button(key="lg_pick").disabled                   # 2着・3着がまだ
    _pick(at, [1], [2, 3], [ledger_page.ALL])
    amounts = lambda: {n.key[5:]: n.value for n in at.number_input if n.key.startswith("lg_a_")}   # noqa: E731
    assert len(amounts()) == 8 and set(amounts().values()) == {100}
    assert at.button_group(key="lg_p0").value == []            # 追加したら選び直せる
    at.number_input(key="lg_a_3連単_1-2-3").set_value(700).run()
    _pick(at, [1], [2], [3])                                   # 同じ目を足しても金額は変わらない
    assert len(amounts()) == 8 and amounts()["3連単_1-2-3"] == 700
    at.number_input(key="lg_unit").set_value(300).run()
    _click(at, "全部 300円にそろえる")
    assert set(amounts().values()) == {300}
    at.selectbox(key="lg_type").set_value("2連複").run()
    _pick(at, [2, 4], [2, 4])
    assert amounts()["2連複_2-4"] == 300 and len(amounts()) == 9
    at.number_input(key="lg_a_3連単_1-2-3").set_value(150)
    _click(at, "記録する")
    assert at.error and "1-2-3" in at.error[0].value and store.d == {}
    for k in [k for k in amounts() if k.startswith("3連単") and k != "3連単_1-2-3"]:
        at.number_input(key=f"lg_a_{k}").set_value(0)
    at.number_input(key="lg_a_3連単_1-2-3").set_value(1200)    # 入れてすぐ押しても反映される
    _click(at, "記録する")
    assert {r["bet_type"]: r["lines"] for r in store.d.values()} == {
        "3連単": [{"combo": "1-2-3", "amount": 1200}], "2連複": [{"combo": "2-4", "amount": 300}]}
    assert amounts() == {}
    at.selectbox(key="lg_type").set_value("単勝").run()
    _pick(at, [3])
    assert list(amounts()) == ["単勝_3"]
    _click(at, "買い目を全部消す")
    assert amounts() == {}


def test_retry_after_failed_save_does_not_duplicate(monkeypatch):
    import ledger_page
    monkeypatch.setattr(ledger_page.N, "open_api_json", lambda kind, date: None)
    store = Fake()
    at = _open(store)
    _add_user(at, "たろう")
    _pick(at, [1], [2], [3])
    at.selectbox(key="lg_type").set_value("単勝").run()
    _pick(at, [1])
    real, n = L.save, []

    def flaky(*a):
        n.append(1)
        if len(n) == 2:
            raise StoreError("x")
        real(*a)
    monkeypatch.setattr(L, "save", flaky)
    _click(at, "記録する")
    assert at.error and len(store.d) == 1
    _click(at, "記録する")
    assert at.success and sorted(r["bet_type"] for r in store.d.values()) == ["3連単", "単勝"]
