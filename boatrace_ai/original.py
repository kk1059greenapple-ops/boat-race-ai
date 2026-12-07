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


def in_window(now: dt.datetime) -> bool:
    """取ってよい時間帯か（夜 23:00〜翌 7:00。2026-12-08 持ち主の指示）。--minutes の区切りを過ぎたら False。"""
    if DEADLINE is not None and now >= DEADLINE:
        return False
    return now.hour >= WINDOW_START or now.hour < WINDOW_END


def _settings() -> dict:
    return json.load(open(os.path.join(ROOT, "config", "settings.json"), encoding="utf-8"))["original_collect"]


def start_date() -> dt.date:
    return dt.date.fromisoformat(_settings()["start_date"])


def target_dates(now: dt.datetime) -> list[str]:
    """取る日の順番：開始日から今日（23:00 前は昨日）までを古い順 → 過去1年分（フェーズ7）を新しい日から古い日へ。
    過去1年分は settings の backfill.enabled が true の時だけ（持ち主の OK をもらってから true にする）。"""
    end = now.date() if now.hour >= WINDOW_START else now.date() - dt.timedelta(days=1)
    d, out = start_date(), []
    while d <= end:
        out.append(d.isoformat())
        d += dt.timedelta(days=1)
    bf = _settings().get("backfill", {})
    if bf.get("enabled"):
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
        return None
    r.raise_for_status()
    return sorted({(int(x["race_stadium_number"]), int(x["race_number"])) for x in r.json()["programs"]})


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


def push_day(date: str) -> None:
    files = [p for p in (_path(date), os.path.join(day_dir(date), "original.parquet")) if os.path.exists(p)]
    git("add", "--", *files)
    if git("diff", "--cached", "--quiet", check=False).returncode == 0:
        return
    git("commit", "-q", "-m", f"data: オリジナル展示 {date}")
    for _ in range(5):
        if git("pull", "-q", "--rebase", "origin", "main", check=False).returncode == 0 and \
                git("push", "-q", "origin", "HEAD:main", check=False).returncode == 0:
            return
    log.error("%s: GitHub に送れませんでした（次回また送ります）", date)


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="時間帯に関係なく取る（試し用）")
    ap.add_argument("--no-push", action="store_true", help="GitHub に送らない（試し用）")
    ap.add_argument("--date", help="この日だけ取る（試し用）")
    ap.add_argument("--limit", type=int, help="取るレース数の上限（試し用）")
    ap.add_argument("--minutes", type=int, help="この分数たったら区切る（GitHub Actions の時間の上限に合わせる）")
    a = ap.parse_args(argv)
    now = dt.datetime.now(JST)
    global DEADLINE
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
            todo = [d for d in ([a.date] if a.date else target_dates(dt.datetime.now(JST)))
                    if d not in tried and not load(d).get("complete")]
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
