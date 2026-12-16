import datetime as dt

from boatrace_ai import runner as RN

JST = RN.JST


def t(h, m, d=8):
    return dt.datetime(2026, 12, d, h, m, tzinfo=JST)


def test_notify_slots():
    s = RN.notify_slots(dt.date(2026, 12, 8))
    assert s[0] == t(7, 0) and s[-1] == t(21, 40) and len(s) == 89


def test_current_slot():
    assert RN.current_slot(t(6, 59)) is None
    assert RN.current_slot(t(7, 0)) == t(7, 0)
    assert RN.current_slot(t(7, 9)) == t(7, 0)
    assert RN.current_slot(t(7, 19)) == t(7, 10)
    assert RN.current_slot(t(21, 49)) == t(21, 40)
    assert RN.current_slot(t(22, 0)) is None


def test_next_event():
    assert RN.next_event(t(7, 5)) == t(7, 10)
    assert RN.next_event(t(22, 10)) == t(23, 0)          # 23:00 にその日の分を取る
    assert RN.next_event(t(23, 30)) == t(7, 0, d=9)
    assert RN.next_event(t(3, 0)) == t(7, 0)


def test_is_night():
    assert RN.is_night(t(23, 0)) and RN.is_night(t(6, 59))
    assert not RN.is_night(t(7, 0)) and not RN.is_night(t(22, 59))
