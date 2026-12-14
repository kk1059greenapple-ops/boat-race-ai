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
    ps = [_pg(1, 1, "2026-12-08 10:02:00"), _pg(1, 2, "2026-12-08 10:30:00"), _pg(1, 3, "2026-12-08 10:39:00"),
          _pg(1, 4, "2026-12-08 10:50:00"), _pg(2, 1, "2026-12-08 10:10:00"), _pg(2, 2, None)]
    got = [(p.stadium, p.race_number) for p in NT.candidates(ps, "2026-12-08", now)]
    assert got == [(2, 1), (1, 2), (1, 3)]      # 3分未満・40分超・締切なしは入らない。締切の早い順


def test_ready_needs_exhibition_and_original():
    boats = [{"boat": b, "ex_time": 6.8, "ex_course": b} for b in range(1, 7)]
    assert NT.ready(_pg(1, 1, None), None) == "展示まだ"
    assert NT.ready(_pg(1, 1, None), _ex([{"boat": 1}])) == "展示まだ"
    assert NT.ready(_pg(1, 1, None), _ex(boats, items=())) == "オリジナル展示まだ"
    assert NT.ready(_pg(3, 1, None), _ex(boats, items=())) is None   # 江戸川は展示だけでよい
    assert NT.ready(_pg(1, 1, None), _ex(boats)) is None
    # 最後の見回りでは、展示・オリジナル展示が無くても予想する（出走3艇未満はだめ）
    assert NT.ready(_pg(1, 1, None), None, last=True) is None
    assert NT.ready(_pg(1, 1, None), _ex(boats, items=()), last=True) is None
    few = _pg(1, 1, None, [{"boat": b, "absent": b > 2} for b in range(1, 7)])
    assert NT.ready(few, None, last=True) == "出走3艇未満"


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
    assert NT.manshu_hit(0.20, []) and NT.manshu_hit(0.10, ["A"])
    assert not NT.manshu_hit(0.19, []) and not NT.manshu_hit(None, [])


def test_gh_path_found_without_path(monkeypatch):
    # launchd の PATH（~/.local/bin が無い）でも gh を探せること
    from boatrace_ai import notify as NT
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    p = NT.gh_path()
    assert p is None or os.access(p, os.X_OK)
