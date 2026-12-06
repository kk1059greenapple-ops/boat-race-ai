"""取得処理とボタンごとの動き（どのページを取りに行くか）のテスト。ネットにはつながない。"""
import os

import pytest

from boatrace_ai import fetch, race_state

HERE = os.path.dirname(__file__)
FIX = os.path.join(HERE, "fixtures")
# 取得したページ（boaters の内容）は public リポジトリに入れないので、無い時はテストを飛ばす
if not os.path.exists(os.path.join(FIX, "toda_20261206_1R_race-detail.html")):
    pytest.skip("tests/fixtures の取得済みページが無いため飛ばします", allow_module_level=True)


def _state(name):
    return fetch.apollo_state(open(os.path.join(FIX, name), encoding="utf-8").read())


def test_parse_pages():
    pg = fetch.parse_program(_state("toda_20261206_1R_race-detail.html"), "2026-12-06", 2, 1)
    assert [r["boat"] for r in pg.racers] == [1, 2, 3, 4, 5, 6]
    assert pg.racers[0]["racer_number"] == 5300 and pg.racers[0]["racer_class"] == 3
    ex = fetch.parse_exhibition(_state("toda_20261206_1R_original-tenji.html"), "2026-12-06", 2, 1)
    assert [b["ex_course"] for b in ex.boats] == [1, 2, 3, 4, 5, 6]
    assert ex.weather["pv_wind_dir"] == 17 and ex.original_status == "4項目そろい"
    assert all(b["ot_hanshu"] is None for b in ex.boats)   # 空は None のまま（数字で埋めない）
    od = fetch.parse_odds(_state("toda_20261206_1R_odds.html"))
    assert len(od) == 120 and od["4-3-5"] == 20.8


def test_original_status_rules():
    full = [{"ot_isshu": 36.1, "ot_mawariashi": 5.7, "ot_chokusen": 6.8} for _ in range(6)]
    assert fetch.original_status(full)[0] == "4項目そろい"
    half = [{"ot_hanshu": 18.1, "ot_mawariashi": 5.7, "ot_chokusen": 6.8} for _ in range(6)]
    assert fetch.original_status(half)[0] == "半周"
    part = [dict(b) for b in full]
    part[2]["ot_chokusen"] = None
    assert fetch.original_status(part)[0] == "一部欠け"
    no_straight = [{"ot_isshu": 36.1, "ot_mawariashi": 5.7} for _ in range(6)]
    assert fetch.original_status(no_straight)[0] == "直線なし"
    assert fetch.original_status([{} for _ in range(6)])[0] == "なし"


class Recorder:
    def __init__(self, monkeypatch):
        self.calls = []
        ex = fetch.parse_exhibition(_state("toda_20261206_1R_original-tenji.html"), "2026-12-06", 2, 1)
        pg = fetch.parse_program(_state("toda_20261206_1R_race-detail.html"), "2026-12-06", 2, 1)
        monkeypatch.setattr(fetch, "fetch_program", lambda *k: self.calls.append("program") or pg)
        monkeypatch.setattr(fetch, "fetch_exhibition", lambda *k: self.calls.append("exhibition") or ex)
        monkeypatch.setattr(fetch, "fetch_odds", lambda *k: self.calls.append("odds") or ({"1-2-3": 5.0}, 0.0))


def test_buttons_fetch_only_needed_pages(monkeypatch):
    rec = Recorder(monkeypatch)
    st = race_state.RaceState()
    k = ("2026-12-06", 2, 1)
    st.search(*k)
    assert rec.calls == ["program", "exhibition", "odds"]       # 未確定：展示とオッズ（出走表は初回だけ）
    rec.calls.clear()
    st.update_odds(*k)
    assert rec.calls == ["odds"]                                # オッズだけ
    rec.calls.clear()
    st.update_exhibition(*k)
    assert rec.calls == ["exhibition"]                          # 展示だけ（出走表はキャッシュ）
    rec.calls.clear()
    st.confirm(*k)
    st.search(*k)
    assert rec.calls == ["odds"]                                # 確定済み：オッズだけ最新に
    rec.calls.clear()
    st.update_exhibition(*k)
    assert rec.calls == []                                      # 確定中は展示を取りに行かない
    st.unconfirm(*k)
    st.update_exhibition(*k)
    assert rec.calls == ["exhibition"]


def test_program_cache_shared_between_sessions(monkeypatch):
    rec = Recorder(monkeypatch)
    shared = {}
    race_state.RaceState(shared).search("2026-12-06", 2, 1)
    rec.calls.clear()
    race_state.RaceState(shared).search("2026-12-06", 2, 1)
    assert "program" not in rec.calls


def test_firebase_path_guard():
    from boatrace_ai.storage import FirebaseStore
    s = FirebaseStore("https://example.firebaseio.com", "x")
    with pytest.raises(ValueError):
        s._u("users/abc")
    assert s._u("v2/confirmed_exhibitions/2026-12-06/02/01").endswith("/v2/confirmed_exhibitions/2026-12-06/02/01.json")


def test_polite_interval(monkeypatch):
    import time as _t
    times = []

    class R:
        status_code = 200
        text = "ok"

    c = fetch.PoliteClient(min_interval=0.2)
    monkeypatch.setattr(c.session, "get", lambda *a, **k: times.append(_t.time()) or R())
    for _ in range(3):
        c.get("https://example.invalid/")
    assert all(b - a >= 0.19 for a, b in zip(times, times[1:]))
