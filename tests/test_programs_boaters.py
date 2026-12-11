from boatrace_ai import fetch
from boatrace_ai import programs_boaters as PB


def test_parse_race_list_keeps_only_the_day():
    st = {"CrawledRace:1": {"raceId": "2026-12-110701"}, "CrawledRace:2": {"raceId": "2026-12-112412"},
          "CrawledRace:3": {"raceId": "2026-12-100101"}, "CrawledRaceDay:9": {"date": "2026-12-11"}}
    assert PB.parse_race_list(st, "2026-12-11") == [(7, 1), (24, 12)]


def test_to_open_program_shape():
    pg = fetch.Program(date="2026-12-11", stadium=2, race_number=1, closed_at="2026-12-11T10:45:00+09:00",
                       grade=5, grade_raw=None, title="ルーキーシリーズ第２４戦", subtitle="ファーストＢ", distance=1800,
                       entry_method=None, day_number=1,
                       racers=[{"boat": 1, "racer_number": 5368, "racer_name": "宮崎", "racer_class": 3, "age": 24,
                                "weight": 52, "f_count": 0, "l_count": 0, "avg_st": 0.17, "nat_win_rate": 6.24,
                                "motor_no": 52, "boat_no": 36}])
    p = PB.to_open_program(pg)
    assert p["race_closed_at"] == "2026-12-11 10:45:00"
    assert p["race_title"] == "ルーキーシリーズ第24戦" and p["race_subtitle"] == "ファーストB"
    b = p["boats"][0]
    assert b["racer_boat_number"] == 1 and b["racer_class_number"] == 3 and b["racer_national_top_1_percent"] == 6.24
    assert b["racer_assigned_motor_number"] == 52


def test_load_programs_needs_complete(tmp_path, monkeypatch):
    monkeypatch.setattr(PB, "NIGHTLY", str(tmp_path))
    raw = {"date": "2026-12-11", "complete": False, "race_list": [[2, 1]],
           "races": {"02-01": {"status": "ok", "program": {"race_stadium_number": 2, "race_number": 1, "boats": []}}}}
    PB.save("2026-12-11", raw)
    assert PB.load_programs("2026-12-11") is None
    raw["complete"] = True
    PB.save("2026-12-11", raw)
    assert PB.load_programs("2026-12-11")["programs"][0]["race_number"] == 1
