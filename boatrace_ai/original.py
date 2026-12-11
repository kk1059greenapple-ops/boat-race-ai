"""オリジナル展示を boaters から取って保存する。

2026-12-08 持ち主の指示で、Mac ではなく GitHub Actions（.github/workflows/original.yml）で動かす
（この日、Actions から boaters が読めると確かめた。それまでは断られていたので Mac の launchd で動かしていた）。
終わったレースのオリジナル展示は boaters に残り続けるので、その晩に取れなくても、後からまとめて取れる。

- 取るのは夜 23:00〜翌 7:00（WINDOW_START〜WINDOW_END。1日の終わりに取る。持ち主の指示）。
  7:00 からは通知（notify）が boaters を読むので、同時に2本にならないよう分けている。
- 1本ずつ・2秒以上あける決まりはそのまま。連続5回エラーで止まったら、その回は止める。
- まだ取っていない日を古い順に取る（config/settings.json の original_collect.start_date から）。
  その日のレースは 23:00 以降に取る（全レースが終わっているため）。それまでは前の日までの分。
- 1レース1ページ（直前情報・オリジナル展示のページ）。1本ずつ・2秒以上あける。429/503 は待つ。連続5回エラーで止める。
- 1日分取り終わるごとに、data/nightly/YYYY/YYYYMMDD/original.json.gz と original.parquet を GitHub に送る。
- --recent-only：開始日〜今日の分だけ取り、続けて boaters の結果・確定オッズ（results_boaters）も取る。
  23:00 の回はこのあと nightly で成績を出し、そのあと過去1年分を取る（original.yml。2026-12-08 持ち主の指示）。

使い方:  python -m boatrace_ai.original [--minutes N] [--force]（--minutes：N 分たったら区切る。--force：時間帯に関係なく取る。試し用）
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import fcntl
import gzip
import json
import logging
import os
import subprocess

import pandas as pd
import requests

from . import fetch
from . import programs_boaters as PB
from . import results_boaters as RBS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NIGHTLY = os.environ.get("BOATRACE_NIGHTLY_DIR", os.path.join(ROOT, "data", "nightly"))
JST = dt.timezone(dt.timedelta(hours=9))
WINDOW_START = 23            # この時刻から取り始める（その日のレースも取る）
WINDOW_END = 7               # この時刻になったら止める
PROGRAMS = "https://raw.githubusercontent.com/boatraceopenapi/programs/gh-pages/docs/v2/{y}/{ymd}.json"
FINAL = ("ok", "no_data")     # これ以上取り直さない状態
PAUSE_HOURS = 12              # 連続エラーで止まったら、この時間は取りに行かない

log = logging.getLogger("boatrace_ai.original")


class OutOfWindow(Exception):
    pass


DEADLINE: dt.datetime | None = None   # --minutes の区切り
ANYTIME = False                       # --anytime：時間帯に関係なく取る（昼は runner が通知の合間に動かす。2026-12-08 持ち主の指示）


def in_window(now: dt.datetime) -> bool:
    """取ってよい時間帯か（夜 23:00〜翌 7:00。2026-12-08 持ち主の指示）。--minutes の区切りを過ぎたら False。"""
    if DEADLINE is not None and now >= DEADLINE:
        return False
    return ANYTIME or now.hour >= WINDOW_START or now.hour < WINDOW_END


def _settings() -> dict:
    return json.load(open(os.path.join(ROOT, "config", "settings.json"), encoding="utf-8"))["original_collect"]


def start_date() -> dt.date:
    return dt.date.fromisoformat(_settings()["start_date"])


def target_dates(now: dt.datetime, backfill: bool = True) -> list[str]:
    """取る日の順番：開始日から今日（23:00 前は昨日）までを古い順 → 過去1年分（フェーズ7）を新しい日から古い日へ。
    過去1年分は settings の backfill.enabled が true の時だけ（持ち主の OK をもらってから true にする）。"""
    end = now.date() if now.hour >= WINDOW_START else now.date() - dt.timedelta(days=1)
    d, out = start_date(), []
    while d <= end:
        out.append(d.isoformat())
        d += dt.timedelta(days=1)
    bf = _settings().get("backfill", {})
    if backfill and bf.get("enabled"):
        d, first = dt.date.fromisoformat(bf["to"]), dt.date.fromisoformat(bf["from"])
        while d >= first:
            if d.isoformat() not in out:
                out.append(d.isoformat())
            d -= dt.timedelta(days=1)
    return out


def day_dir(date: str) -> str:
    d = date.replace("-", "")
    return os.path.join(NIGHTLY, d[:4], d)


def _path(date: str) -> str:
    return os.path.join(day_dir(date), "original.json.gz")


def load(date: str) -> dict:
    if os.path.exists(_path(date)):
        with gzip.open(_path(date), "rt", encoding="utf-8") as f:
            return json.load(f)
    return {"date": date, "complete": False, "races": {}}


def save(date: str, raw: dict) -> None:
    os.makedirs(day_dir(date), exist_ok=True)
    with gzip.open(_path(date) + ".tmp", "wt", encoding="utf-8") as f:
        json.dump(raw, f, ensure_ascii=False)
    os.replace(_path(date) + ".tmp", _path(date))


def race_list(date: str) -> list[tuple[int, int]] | None:
    """その日のレース（Open API の出走表。GitHub から取るので boaters には行かない）。まだ無ければ None。"""
    ymd = date.replace("-", "")
    r = requests.get(PROGRAMS.format(y=ymd[:4], ymd=ymd), timeout=120, headers={"User-Agent": fetch.USER_AGENT})
    if r.status_code == 404:
        return boaters_race_list(date)
    r.raise_for_status()
    return sorted({(int(x["race_stadium_number"]), int(x["race_number"])) for x in r.json()["programs"]})


def boaters_race_list(date: str) -> list[tuple[int, int]] | None:
    """Open API に出走表が無い日（2026-12-11 に起きた）は、boaters から出走表を取って使う（programs_boaters.py）。
    ここ数日の分だけ（それより古い日は Open API に必ずある）。"""
    age = (dt.datetime.now(JST).date() - dt.date.fromisoformat(date)).days
    if not 0 <= age <= 3:
        return None
    raw = PB.load(date)
    if not raw.get("complete"):
        log.info("%s: Open API に出走表が無いので、boaters から取ります", date)
        raw = PB.collect_day(date)
    return [tuple(x) for x in raw.get("race_list") or []] or None


def collect_day(date: str, force: bool = False, limit: int | None = None) -> dict:
    raw = load(date)
    races = race_list(date)
    if races is None:
        log.info("%s: 出走表がまだありません", date)
        return raw
    if limit:
        races = races[:limit]
    for st, rn in races:
        k = f"{st:02d}-{rn:02d}"
        if raw["races"].get(k, {}).get("status") in FINAL:
            continue
        if not force and not in_window(dt.datetime.now(JST)):
            save(date, raw)
            raise OutOfWindow
        rec = {"stadium": st, "race_number": rn, "fetched_at": dt.datetime.now(JST).isoformat(timespec="seconds")}
        try:
            ex = fetch.fetch_exhibition(date, st, rn)
            if ex is None:
                rec["status"] = "no_data"          # boaters にそのレースが無い（中止など）
            else:
                rec.update(status="ok", exhibition=dataclasses.asdict(ex))
        except FileNotFoundError:
            rec["status"] = "no_data"
        except fetch.FetchStopped:
            save(date, raw)
            raise
        except Exception as e:  # noqa: BLE001  取れなかったレースは次回やり直す
            log.warning("%s %s: %s", date, k, e)
            rec.update(status="error", error=str(e)[:200])
        raw["races"][k] = rec
        if len(raw["races"]) % 10 == 0:
            save(date, raw)
    # 上限（--limit）で一部だけ取った時は「そろった」にしない（2026-12-08 の試しで起きたため）
    raw["complete"] = not limit and all(raw["races"].get(f"{s:02d}-{r:02d}", {}).get("status") in FINAL for s, r in races)
    save(date, raw)
    write_table(date, raw)
    return raw


def write_table(date: str, raw: dict) -> None:
    """1行＝1艇の表。空の値は空のまま（0 や 9.99 で埋めない。第13章）。"""
    rows = []
    for k, rec in sorted(raw["races"].items()):
        ex = rec.get("exhibition")
        if not ex:
            continue
        base = {"race_date": pd.Timestamp(date), "stadium": ex["stadium"], "race_number": ex["race_number"],
                "original_status": ex["original_status"], "original_items": ",".join(ex["original_items"]),
                **{f"bv_{c}": v for c, v in ex["weather"].items()}}
        for b in ex["boats"]:
            rows.append({**base, **b})
    if rows:
        pd.DataFrame(rows).to_parquet(os.path.join(day_dir(date), "original.parquet"), index=False)


def git(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", ROOT, *args], check=check, capture_output=True, text=True)


def push_day(date: str, what: str = "original") -> None:
    if what == "results":
        files, msg = [RBS.path(date)], f"data: 結果・確定オッズ（boaters） {date}"
    else:
        files, msg = [_path(date), os.path.join(day_dir(date), "original.parquet")], f"data: オリジナル展示 {date}"
    files = [p for p in files if os.path.exists(p)]
    if not files:
        return
    git("add", "--", *files)
    if git("diff", "--cached", "--quiet", check=False).returncode == 0:
        return
    git("commit", "-q", "-m", msg)
    for _ in range(5):
        if git("pull", "-q", "--rebase", "origin", "main", check=False).returncode == 0 and \
                git("push", "-q", "origin", "HEAD:main", check=False).returncode == 0:
            return
    log.error("%s: GitHub に送れませんでした（次回また送ります）", date)


def results_dates(now: dt.datetime, only: str | None = None) -> list[str]:
    """boaters から結果・確定オッズを取る日：まだ答え合わせ（nightly）していない、開始日から今日（23:00 前は昨日）まで。"""
    dates = [only] if only else target_dates(now, backfill=False)
    return [d for d in dates if not os.path.exists(os.path.join(day_dir(d), "status.json"))
            and not RBS.load(d).get("complete")]


def collect_results(now: dt.datetime, force: bool, only: str | None, push: bool) -> None:
    for date in results_dates(now, only):
        races = race_list(date)
        if races is None:
            continue
        log.info("%s: 結果・確定オッズを取ります", date)
        raw = RBS.collect_day(date, races, lambda: force or in_window(dt.datetime.now(JST)))
        n = sum(v.get("status") == "ok" for v in raw["races"].values())
        log.info("%s: 結果 %d レース%s", date, n, "（そろいました）" if raw["complete"] else "（まだのレースがあります）")
        if push:
            push_day(date, "results")
        if not raw["complete"] and not force and not in_window(dt.datetime.now(JST)):
            raise OutOfWindow


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="時間帯に関係なく取る（試し用）")
    ap.add_argument("--no-push", action="store_true", help="GitHub に送らない（試し用）")
    ap.add_argument("--date", help="この日だけ取る（試し用）")
    ap.add_argument("--limit", type=int, help="取るレース数の上限（試し用）")
    ap.add_argument("--minutes", type=int, help="この分数たったら区切る（GitHub Actions の時間の上限に合わせる）")
    ap.add_argument("--anytime", action="store_true",
                    help="時間帯に関係なく取る（--minutes の区切りは守る）。その日のレースは 23:00 前には取らない")
    ap.add_argument("--recent-only", action="store_true",
                    help="開始日〜今日の分（オリジナル展示と、boaters の結果・確定オッズ）だけ取る。過去1年分は取らない")
    a = ap.parse_args(argv)
    now = dt.datetime.now(JST)
    global DEADLINE, ANYTIME
    ANYTIME = a.anytime
    if a.minutes:
        DEADLINE = now + dt.timedelta(minutes=a.minutes)
    if not a.force and not in_window(now):
        return
    stop_file = os.path.join(ROOT, ".original_collect.stopped")
    if not a.force and os.path.exists(stop_file) and \
            (dt.datetime.now().timestamp() - os.path.getmtime(stop_file)) < PAUSE_HOURS * 3600:
        return
    lock = open(os.path.join(ROOT, ".original_collect.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log.info("前回の取得がまだ動いています")
        return
    if not a.no_push:
        git("pull", "-q", "--rebase", "origin", "main", check=False)
    current = None
    try:
        tried: set[str] = set()
        while True:
            # 1日取るごとに順番を見直す（過去1年分を取っている途中でも、23:00 を過ぎたらその日の分を先に取る）
            dates = [a.date] if a.date else target_dates(dt.datetime.now(JST), backfill=not a.recent_only)
            todo = [d for d in dates if d not in tried and not load(d).get("complete")]
            if not todo:
                break
            date = current = todo[0]
            tried.add(date)
            raw = load(date)
            log.info("%s: 取得を始めます（取得済み %d レース）", date, sum(v.get("status") in FINAL for v in raw["races"].values()))
            raw = collect_day(date, a.force, a.limit)
            log.info("%s: %s", date, "そろいました" if raw["complete"] else "まだ取れていないレースがあります")
            if not a.no_push:
                push_day(date)
        # その日の分のオリジナル展示を取り終えたら、結果・確定オッズを取る（このあと nightly が答え合わせする）
        if a.recent_only or a.date:
            collect_results(dt.datetime.now(JST), a.force, a.date, not a.no_push)
    except OutOfWindow:
        log.info("取る時間帯を過ぎたので止めます（次回、続きから取ります）")
    except fetch.FetchStopped as e:
        log.error("連続エラーで止めました（%d時間は取りに行きません）: %s", PAUSE_HOURS, e)
        open(stop_file, "w").write(f"{dt.datetime.now(JST).isoformat()} {e}\n")
    finally:
        if not a.no_push and current:
            push_day(current)       # 途中で止まった日も、取れた分は送る


if __name__ == "__main__":
    main()
