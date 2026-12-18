"""Mac が止まっている時の代わりの見回りのテスト。ネットにはつながない。"""
import datetime as dt
import json
import subprocess
import threading
from types import SimpleNamespace

import pytest
import requests

from boatrace_ai import discord, fetch
from boatrace_ai import notify as NT
from boatrace_ai import notify_backup as NB

URL = "https://discord.com/api/webhooks/1/abc-_X"
T = lambda h, m: dt.datetime(2026, 12, 18, h, m, tzinfo=NB.JST)   # noqa: E731


class Store:
    def __init__(self):
        self.d = {}

    def get(self, p):
        return json.loads(json.dumps(self.d.get(p)))

    def put(self, p, v):
        self.d[p] = json.loads(json.dumps(v))


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    NB._MEM.clear()
    monkeypatch.setattr(fetch.PoliteClient, "_errors", 0)
    monkeypatch.setattr(fetch.PoliteClient, "_last", 0.0)


def _beat(at, **state):
    return {"at": at.isoformat(), "date": at.date().isoformat(), "state": state}


def test_mac_stopped():
    assert not NB.mac_stopped(_beat(T(12, 0)), T(12, 15))
    assert NB.mac_stopped(_beat(T(12, 0)), T(12, 16))
    night = _beat(T(21, 40) - dt.timedelta(days=1))
    assert not NB.mac_stopped(night, T(7, 10)) and NB.mac_stopped(night, T(7, 20))    # 朝すぐには引き継がない


def test_patrol_only_when_mac_is_known_to_be_stopped(monkeypatch):
    ran = []
    monkeypatch.setattr(NT, "run", lambda now, io: ran.append(now) or {"checked": 2, "sent": 1})
    beat = [None]
    monkeypatch.setattr(NB, "read_heartbeat", lambda: beat[0])
    s = Store()
    assert "分からない" in NB.patrol(s, URL, T(12, 0))
    beat[0] = _beat(T(11, 55))
    assert "Mac が見回って" in NB.patrol(s, URL, T(12, 0))
    assert "時間外" in NB.patrol(s, URL, T(22, 0)) and ran == []
    assert "通知 1件" in NB.patrol(s, URL, T(12, 30)) and len(ran) == 1


def _race(monkeypatch, get):
    """蒲郡5R（締切12:40）だけがある日。"""
    pg = SimpleNamespace(stadium=7, race_number=5, closed_at="2026-12-18 12:40:00", racers=[{"boat": b} for b in range(1, 7)])
    monkeypatch.setattr(NT.N, "programs", lambda d: {"programs": [1]})
    monkeypatch.setattr(NT.N, "records_from_open", lambda p, x: [(pg, None)])
    monkeypatch.setattr(NT.PB, "collect_day", lambda d: pytest.fail("アプリからは集めない"))
    monkeypatch.setattr(NT, "save_state", lambda *a: pytest.fail("アプリのファイルには書かない"))
    monkeypatch.setattr(fetch, "_client", fetch.PoliteClient(0))
    monkeypatch.setattr(fetch.client().session, "get", get)


def test_refused_once_stops_for_the_day(monkeypatch):
    calls, texts, s = [], [], Store()
    _race(monkeypatch, lambda url, timeout: calls.append(url) or SimpleNamespace(status_code=403, text=""))
    monkeypatch.setattr(NB, "read_heartbeat", lambda: _beat(T(12, 0)))
    monkeypatch.setattr(discord, "send", lambda u, t: texts.append(t) or True)
    assert "断られた" in NB.patrol(s, URL, T(12, 30))
    assert len(calls) == 1 and len(texts) == 1 and "12:30" in texts[0]
    NB._MEM.clear()                                             # アプリが起き直しても止まったまま
    assert "断られた" in NB.patrol(s, URL, T(12, 35))
    assert len(calls) == 1 and len(texts) == 1
    assert fetch.PoliteClient._errors == 0                      # 画面の検索には影響しない
    assert not getattr(fetch._mode, "one_try", False)


def test_temporary_error_does_not_stop_the_day(monkeypatch):
    texts, s = [], Store()
    _race(monkeypatch, lambda url, timeout: SimpleNamespace(status_code=500, text=""))
    monkeypatch.setattr(NB, "read_heartbeat", lambda: _beat(T(12, 0)))
    monkeypatch.setattr(discord, "send", lambda u, t: texts.append(t) or True)
    assert "アプリが見回って" in NB.patrol(s, URL, T(12, 30)) and texts == []


def test_sends_once_and_respects_mac_records(monkeypatch):
    import pandas as pd
    texts, s, reads = [], Store(), []
    _race(monkeypatch, None)
    ex = SimpleNamespace(boats=[{"boat": b, "ex_time": 6.8, "ex_course": b} for b in range(1, 7)], has_exhibition=True,
                         original_items=["1周"], original_status="4項目そろい")
    monkeypatch.setattr(fetch, "fetch_exhibition", lambda *a: reads.append(a) or ex)
    monkeypatch.setattr(fetch, "fetch_odds", lambda *a: ({"1-2-3": 5.0, "1-2-4": 6.0, "1-3-2": 7.0}, 0.0))
    monkeypatch.setattr(NT.P, "load_assets", lambda: 1)
    monkeypatch.setattr(NT.P, "default_entry", lambda *a: None)
    monkeypatch.setattr(NT.P, "predict", lambda *a: SimpleNamespace(combos=pd.DataFrame({"combo": ["1-2-3"], "p": [0.5]}), manshu=0.3))
    monkeypatch.setattr(NT, "manshu_conditions", lambda *a: (0.25, []))
    monkeypatch.setattr(NT, "check_sets", lambda d: [{"points": 6, "p": 0.7, "syn": 1.6, "combos": ["1-2-3"]}])
    monkeypatch.setattr(discord, "send", lambda u, t: texts.append(t) or True)
    beat = [_beat(T(12, 0), judged={"7-5": "x"}, sent={}, sent_manshu={})]
    monkeypatch.setattr(NB, "read_heartbeat", lambda: beat[0])
    NB.patrol(s, URL, T(12, 30))
    assert reads == [] and texts == []                          # Mac が判定したレースは見ない
    NB._MEM.clear()
    beat[0] = _beat(T(12, 0))
    assert "通知 2件" in NB.patrol(s, URL, T(12, 30)) and len(texts) == 2
    NB._MEM.clear()
    NB.patrol(s, URL, T(12, 35))
    assert len(reads) == 1 and len(texts) == 2                  # 同じレースは1回だけ


def test_window_is_15_minutes():
    ps = [SimpleNamespace(stadium=1, race_number=r, closed_at=f"2026-12-18 12:{m}:00") for r, m in ((1, 15), (2, 16))]
    assert [p.race_number for p in NT.candidates(ps, "2026-12-18", T(12, 0), NB.WINDOW_MIN)] == [1]


def test_start_needs_secrets_and_runs_one_thread(monkeypatch):
    made, alive = [], []

    class Th:
        def __init__(self, target, name, daemon):
            self.name = name

        def start(self):
            made.append(1), alive.append(self)
    monkeypatch.setattr(NB, "threading", SimpleNamespace(Thread=Th, enumerate=lambda: alive, Lock=threading.Lock))
    NB.start(Store(), None)
    assert "まだ使えません" in NB.status_text()
    NB.start(Store(), "https://discord.gg/abc")
    assert "形が違います" in NB.status_text() and not made
    NB.start(None, URL)
    assert not made
    NB.start(Store(), URL), NB.start(Store(), URL)
    assert len(made) == 1
    NB.start(None, None)


def test_ready_message_once(monkeypatch):
    texts, s = [], Store()
    monkeypatch.setattr(discord, "send", lambda u, t: texts.append(t) or True)
    NB._say_ready(s, URL), NB._say_ready(s, URL)
    assert len(texts) == 1


def test_discord_send(monkeypatch):
    res, sent, waits = [], [], []
    R = lambda code, body: SimpleNamespace(status_code=code, json=lambda: body)   # noqa: E731
    monkeypatch.setattr(discord.requests, "post", lambda u, **k: sent.append(k["json"]["content"]) or res.pop(0))
    monkeypatch.setattr(discord.time, "sleep", waits.append)
    res[:] = [R(429, {"retry_after": 2}), R(200, {"id": "1"})]
    assert discord.send(URL, "a") and waits == [2.0]
    res[:] = [R(200, {})]
    assert not discord.send(URL, "a")                           # メッセージができていない
    assert not discord.send("https://discord.gg/x", "a")
    parts = discord.split("あ" * 1500 + "\n" + "い" * 1500 + "\n" + "う" * 4500)
    assert all(len(p) <= 2000 for p in parts) and "".join(parts).count("う") == 4500

    def boom(*a, **k):
        raise requests.ConnectionError(URL)
    monkeypatch.setattr(discord.requests, "post", boom)
    assert discord.send(URL, "a") is False


def test_beat_replaces_one_commit(tmp_path, monkeypatch):
    git = lambda *a, cwd: subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True, text=True).stdout   # noqa: E731
    bare, work = tmp_path / "bare.git", tmp_path / "work"
    git("init", "-q", "--bare", str(bare), cwd=tmp_path), git("init", "-q", str(work), cwd=tmp_path)
    git("remote", "add", "origin", str(bare), cwd=work)
    monkeypatch.setattr(NT, "ROOT", str(work))
    monkeypatch.setattr(NT, "STATE_DIR", str(tmp_path / "state"))
    NT.save_state("2026-12-18", {"sent": {"7-5": {}}, "judged": {"7-5": "x"}})
    assert NT.beat(T(12, 0)) and NT.beat(T(12, 5))
    assert git("rev-list", "--count", "heartbeat", cwd=bare).strip() == "1"
    j = json.loads(git("show", "heartbeat:heartbeat.json", cwd=bare))
    assert j["at"].startswith("2026-12-18T12:05") and j["state"]["judged"] == {"7-5": "x"}
    git("remote", "set-url", "origin", str(tmp_path / "none"), cwd=work)
    assert NT.beat(T(12, 10)) is False                          # 置けなくても見回りは続く
