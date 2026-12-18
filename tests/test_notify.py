import os
import datetime as dt
import itertools
from types import SimpleNamespace

import numpy as np
import pandas as pd

from boatrace_ai import notify as NT

JST = NT.JST


def _pg(st, rn, closed, racers=None):
    return SimpleNamespace(stadium=st, race_number=rn, closed_at=closed,
                           racers=racers or [{"boat": b, "absent": False} for b in range(1, 7)])


def _ex(boats, items=("1周",), status="4項目そろい"):
    return SimpleNamespace(boats=boats, has_exhibition=any(b.get("ex_time") for b in boats),
                           original_items=list(items), original_status=status)


def test_candidates_window():
    now = dt.datetime(2026, 12, 8, 10, 0, tzinfo=JST)
    ps = [_pg(1, 1, "2026-12-08 10:02:00"), _pg(1, 2, "2026-12-08 10:15:00"), _pg(1, 3, "2026-12-08 10:18:00"),
          _pg(1, 4, "2026-12-08 10:19:00"), _pg(2, 1, "2026-12-08 10:10:00"), _pg(2, 2, None)]
    got = [(p.stadium, p.race_number) for p in NT.candidates(ps, "2026-12-08", now)]
    assert got == [(2, 1), (1, 2), (1, 3)]      # 3分未満・18分超・締切なしは入らない。締切の早い順


def test_ready_needs_exhibition_and_original():
    boats = [{"boat": b, "ex_time": 6.8, "ex_course": b} for b in range(1, 7)]
    assert NT.ready(_pg(1, 1, None), None) == "展示まだ"
    assert NT.ready(_pg(1, 1, None), _ex([{"boat": 1}])) == "展示まだ"
    assert NT.ready(_pg(1, 1, None), _ex(boats, items=())) == "オリジナル展示まだ"
    assert NT.ready(_pg(3, 1, None), _ex(boats, items=())) is None   # 江戸川は展示だけでよい
    assert NT.ready(_pg(1, 1, None), _ex(boats)) is None
    few = _pg(1, 1, None, [{"boat": b, "absent": b > 2} for b in range(1, 7)])
    assert NT.ready(few, _ex(boats)) == "出走3艇未満"


def test_ex_note():
    boats = [{"boat": b, "ex_time": 6.8, "ex_course": b} for b in range(1, 7)]
    assert NT.ex_note(_pg(1, 1, None), None) == "展示：なし（無いまま予想）／オリジナル展示：なし（無いまま予想）"
    assert NT.ex_note(_pg(1, 1, None), _ex(boats, items=())) == "展示：あり／オリジナル展示：なし（無いまま予想）"
    assert NT.ex_note(_pg(3, 1, None), _ex(boats, items=())) == "展示：あり／オリジナル展示：もともと無い場"
    assert NT.ex_note(_pg(1, 1, None), _ex(boats)) == "展示：あり／オリジナル展示：4項目そろい"


def test_mark_absent():
    pg = _pg(1, 1, None)
    boats = [{"boat": b, "ex_time": 6.8, "ex_course": b} for b in range(1, 6)] + [{"boat": 6}]
    NT.mark_absent(pg, _ex(boats))
    assert [r["absent"] for r in pg.racers] == [False] * 5 + [True]


def _combos(top_p, top_odds, rest_odds=200.0):
    rows = list(itertools.permutations(range(1, 7), 3))
    p = np.full(len(rows), (1 - top_p) / (len(rows) - 6))
    p[:6] = top_p / 6
    odds = np.full(len(rows), rest_odds)
    odds[:6] = top_odds
    return pd.DataFrame({"combo": [f"{a}-{b}-{c}" for a, b, c in rows], "p": p, "odds": odds})


def test_check_sets_condition():
    # 6点：確率の合計 66%、各オッズ 10倍 → 合成 10/6 ≒ 1.67倍 → 条件に合う
    hits = NT.check_sets(_combos(0.66, 10.0))
    assert hits[0]["points"] == 6 and hits[0]["syn"] > 1.5 and len(hits[0]["combos"]) == 6   # 10点も合う（残りの4点は200倍）
    assert NT.check_sets(_combos(0.66, 8.0)) == []      # 合成 1.33倍 → 合わない
    assert NT.check_sets(_combos(0.50, 10.0)) == []     # 確率 50% → 合わない


def test_send_line_without_settings_does_not_send(monkeypatch, capsys):
    monkeypatch.delenv("LINE_CHANNEL_ACCESS_TOKEN", raising=False)
    monkeypatch.delenv("LINE_USER_ID", raising=False)
    assert NT.send_line("テスト") is False
    assert "テスト" in capsys.readouterr().out


def test_manshu_message_is_place_and_race_only():
    pg = _pg(11, 9, None)
    t = NT.manshu_message(pg, dt.datetime(2026, 12, 8, 15, 5, tzinfo=JST), 0.27, ["A", "B"])
    assert t.splitlines()[0] == "【万舟特化 27%】びわこ 9R（締切 15:05）"
    assert t.splitlines()[1] == "万舟の条件A・Bにも当てはまります"
    assert "-" not in t.splitlines()[0]          # 買い目は載せない
    boats = [{"boat": b, "ex_time": 6.8, "ex_course": b} for b in range(1, 7)]
    assert NT.manshu_message(pg, None, 0.21, [], _ex(boats)).splitlines()[1].startswith("http")   # 展示ありなら書かない
    assert NT.manshu_message(pg, None, 0.21, [], None).splitlines()[1].startswith("展示：なし")


def test_manshu_hit():
    assert NT.manshu_hit(0.20, [], 0.20) and NT.manshu_hit(0.10, ["A"], 0.05)
    assert not NT.manshu_hit(0.25, [], 0.19) and not NT.manshu_hit(0.19, [], 0.30)   # 万舟率と特化は両方20%以上
    assert not NT.manshu_hit(None, [], 0.30) and not NT.manshu_hit(0.30, [])


def test_gh_path_found_without_path(monkeypatch):
    # launchd の PATH（~/.local/bin が無い）でも gh を探せること
    from boatrace_ai import notify as NT
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    p = NT.gh_path()
    assert p is None or os.access(p, os.X_OK)


def test_send_via_github_calls_discord(monkeypatch):
    calls = []
    monkeypatch.delenv("LINE_CHANNEL_ACCESS_TOKEN", raising=False)
    monkeypatch.setenv("LINE_VIA_GITHUB", "1")
    monkeypatch.setattr(NT, "gh_path", lambda: "gh")
    monkeypatch.setattr(NT.subprocess, "run", lambda cmd, **k: calls.append(cmd) or NT.subprocess.CompletedProcess(cmd, 0, "", ""))
    assert NT.send_line("あ" * 5000) is True
    assert "discord.yml" in calls[0] and "line.yml" not in calls[0] and calls[0][-1] == "text=" + "あ" * 5000


def _discord():
    """discord.yml の中の Python を取り出す。"""
    import os
    import textwrap
    s = open(os.path.join(NT.ROOT, ".github", "workflows", "discord.yml"), encoding="utf-8").read()
    ns = {"__name__": "discord_yml"}
    exec(textwrap.dedent(s.split("<<'PY'\n")[1].rsplit("          PY", 1)[0]), ns)
    return ns


def test_discord_split():
    split = _discord()["split"]
    assert split("a\n\nb") == ["a\n\nb"]
    text = "\n".join(f"{i}:" + "あ" * 90 for i in range(60))
    parts = split(text)
    assert len(parts) > 1 and all(len(p) <= 2000 for p in parts) and "\n".join(parts) == text
    assert [len(p) for p in split("x" * 4500)] == [2000, 2000, 500]


def test_discord_retries_after_429_and_hides_url(monkeypatch, capsys):
    import io
    import urllib.error
    import pytest
    d, n, waits = _discord(), [], []

    class OK(io.BytesIO):
        status = 200

    def fake(req, timeout):
        n.append(req)
        if len(n) == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "", {}, io.BytesIO(b'{"retry_after": 1.5}'))
        if len(n) == 2:
            raise urllib.error.HTTPError(req.full_url, 429, "", {"Retry-After": "3"}, io.BytesIO(b"x"))
        return OK(b'{"id": "1"}')
    monkeypatch.setattr(d["urllib"].request, "urlopen", fake)
    monkeypatch.setattr(d["time"], "sleep", waits.append)
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://discord.com/api/webhooks/1/himitsu\n")
    monkeypatch.setenv("TEXT", "テスト")
    d["main"]()
    assert waits == [1.5, 3.0] and n[0].get_header("User-agent")

    def broken(req, timeout):
        raise ValueError(req.full_url)
    monkeypatch.setattr(d["urllib"].request, "urlopen", broken)
    with pytest.raises(SystemExit) as e:
        d["main"]()
    assert "himitsu" not in str(e.value) + capsys.readouterr().out


def test_discord_url_shape():
    f = _discord()["url_problem"]
    assert f("https://discord.com/api/webhooks/1/a-b_c") is None and f("https://discordapp.com/api/webhooks/1/abc") is None
    for u in ("https://discord.com/channels/1/2", "https://discord.gg/x", "https://discord.com/api/webhooks/1", "abc"):
        assert f(u)
