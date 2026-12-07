"""オリジナル展示の取得の順番と、表の作り方のテスト（ネットにはつながない）。"""
import datetime as dt

from boatrace_ai import original as O


def _set(monkeypatch, enabled):
    monkeypatch.setattr(O, "_settings", lambda: {"start_date": "2026-12-07",
                                                 "backfill": {"enabled": enabled, "from": "2026-12-03", "to": "2026-12-06"}})


def test_target_dates_order(monkeypatch):
    _set(monkeypatch, False)
    assert O.target_dates(dt.datetime(2026, 12, 9, 12, tzinfo=O.JST)) == ["2026-12-07", "2026-12-08"]
    # 23:00 以降はその日も
    assert O.target_dates(dt.datetime(2026, 12, 9, 23, tzinfo=O.JST))[-1] == "2026-12-09"
    # 過去1年分は OK をもらってから。新しい日を先に、過去の分は新しい日から古い日へ
    _set(monkeypatch, True)
    assert O.target_dates(dt.datetime(2026, 12, 9, 12, tzinfo=O.JST)) == \
        ["2026-12-07", "2026-12-08", "2026-12-06", "2026-12-05", "2026-12-04", "2026-12-03"]


def test_write_table_keeps_blanks(tmp_path, monkeypatch):
    monkeypatch.setattr(O, "NIGHTLY", str(tmp_path))
    ex = {"stadium": 1, "race_number": 1, "original_status": "半周", "original_items": ["hanshu"],
          "weather": {"pv_wind": 5}, "boats": [{"boat": b, "ot_isshu": None, "ot_hanshu": 3.5 + b / 100} for b in range(1, 7)]}
    raw = {"races": {"01-01": {"status": "ok", "exhibition": ex}}}
    import os
    os.makedirs(O.day_dir("2026-12-06"))
    O.write_table("2026-12-06", raw)
    import pandas as pd
    d = pd.read_parquet(os.path.join(O.day_dir("2026-12-06"), "original.parquet"))
    assert d.ot_isshu.isna().all() and d.ot_hanshu.notna().all() and (d.original_status == "半周").all()


def test_window_is_23_to_7(monkeypatch):
    monkeypatch.setattr(O, "DEADLINE", None)
    at = lambda h, m=0: dt.datetime(2026, 12, 8, h, m, tzinfo=O.JST)  # noqa: E731
    assert O.in_window(at(23)) and O.in_window(at(2)) and O.in_window(at(6, 59))
    assert not O.in_window(at(7)) and not O.in_window(at(15)) and not O.in_window(at(22, 59))
    monkeypatch.setattr(O, "DEADLINE", at(2))
    assert O.in_window(at(1, 59)) and not O.in_window(at(2))      # --minutes の区切り
