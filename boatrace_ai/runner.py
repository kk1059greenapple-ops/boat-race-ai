"""1日中動く係（2026-12-08 持ち主の指示）。

boaters が GitHub Actions を断るようになった（2026-12-08 22:44）ので、持ち主の Mac の launchd で動かす
（scripts/setup_mac_collector.sh）。Mac が起きている時だけ動く。通知は Mac に秘密の値を置かず、
GitHub の discord.yml を起動して Discord に送る（NOTIFY_VIA_GITHUB=1）。GitHub で動かす時は runner.yml。

GitHub の時刻指定の実行は、遅れたり飛ばされたりする（2026-12-08、20分ごとの通知が1日1回しか動かなかった）。
そこで1回起動したら中で時刻を見ながら次の順に続けて動き、終わる前に次の回を起動してつなぐ。
  1. 通知の見回り：7:00〜21:40 の 5分ごと。boatrace_ai.notify
  2. 23:00〜7:00：その日のオリジナル展示・結果・確定オッズを取り（original --recent-only）、成績を出す（nightly）
  3. それ以外の時間はずっと、過去1年分のオリジナル展示を取る（original --anytime）。
     次の通知の見回りや 23:00 の手前で区切る（「どんどん取って」持ち主の指示）。
どれも boaters には1本ずつ・2秒以上あけて行く（1つずつ順に動かすので、同時に2本にならない）。

使い方:  python -m boatrace_ai.runner --minutes 340
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import os
import subprocess
import sys
import time

JST = dt.timezone(dt.timedelta(hours=9))
NOTIFY_FIRST = (7, 0)       # 通知の見回り：最初
NOTIFY_LAST = (21, 40)      # 通知の見回り：最後
NOTIFY_EVERY = 5            # 分（2026-12-16 展示がそろってから判定する。展示は締切15分前くらいなので5分ごと）
NIGHT_START, NIGHT_END = 23, 7
GAP = 5.0                   # 1つ終えてから次を始めるまで（boaters へのリクエストの間隔を守る）
BULK_INTERVAL = "5"         # 過去分のまとめ取り：1リクエストごとに5秒あける（負担をかけない程度に。2026-12-08 持ち主の指示）
DAY_INTERVAL = "3"          # その日の分（オリジナル展示・結果・オッズ）：3秒

log = logging.getLogger("boatrace_ai.runner")


def notify_slots(day: dt.date) -> list[dt.datetime]:
    t = dt.datetime(day.year, day.month, day.day, *NOTIFY_FIRST, tzinfo=JST)
    end = dt.datetime(day.year, day.month, day.day, *NOTIFY_LAST, tzinfo=JST)
    out = []
    while t <= end:
        out.append(t)
        t += dt.timedelta(minutes=NOTIFY_EVERY)
    return out


def current_slot(now: dt.datetime) -> dt.datetime | None:
    """今が受け持つ見回りの時刻（直近の過ぎた時刻。次の時刻まで有効）。見回りの時間外なら None。"""
    past = [s for s in notify_slots(now.date()) if s <= now < s + dt.timedelta(minutes=NOTIFY_EVERY)]
    return past[-1] if past else None


def next_event(now: dt.datetime) -> dt.datetime:
    """次に区切るべき時刻：次の見回り、または 23:00（その日の分を取る）。"""
    cands = [s for d in (now.date(), now.date() + dt.timedelta(days=1)) for s in notify_slots(d) if s > now]
    night = dt.datetime(now.year, now.month, now.day, NIGHT_START, tzinfo=JST)
    if night > now:
        cands.append(night)
    return min(cands)


def is_night(now: dt.datetime) -> bool:
    return now.hour >= NIGHT_START or now.hour < NIGHT_END


def sh(*cmd: str, interval: str | None = None) -> int:
    log.info("$ %s", " ".join(cmd))
    env = dict(os.environ, BOATRACE_MIN_INTERVAL=interval) if interval else None
    r = subprocess.run(list(cmd), env=env)
    time.sleep(GAP)
    return r.returncode


def py(*args: str, interval: str | None = None) -> int:
    return sh(sys.executable, "-m", *args, interval=interval)


def commit(msg: str, *paths: str) -> None:
    sh("bash", "scripts/commit_data.sh", msg, *paths)


def run(minutes: int) -> None:
    end = dt.datetime.now(JST) + dt.timedelta(minutes=minutes)
    done_slot = None
    while True:
        now = dt.datetime.now(JST)
        left = (end - now).total_seconds() / 60
        if left < 3:
            break
        slot = current_slot(now)
        if slot is not None and slot != done_slot:
            done_slot = slot
            py("boatrace_ai.notify", "run")
            commit("chore: notify", "data/notify")
            continue
        if is_night(now):
            py("boatrace_ai.original", "--recent-only", "--minutes", str(int(left)), interval=DAY_INTERVAL)
            sh("git", "pull", "-q", "--rebase", "origin", "main")
            py("boatrace_ai.nightly", "run")
            commit("chore: nightly", "data/nightly", "models/history_snapshot.pkl",
                   "models/stadium_ex_daily.json", "models/stadium_ex_mean.json")
        now = dt.datetime.now(JST)
        until = min(end, next_event(now))
        m = int((until - now).total_seconds() // 60)
        if m >= 1:
            t0 = time.time()
            py("boatrace_ai.original", "--anytime", "--minutes", str(m), interval=BULK_INTERVAL)
            if time.time() - t0 < 60:       # 取るものが無かった → 次の区切りまで待つ
                wait = min(30 * 60, max(0.0, (until - dt.datetime.now(JST)).total_seconds()))
                log.info("取るものが無いので %d 分待ちます", wait // 60)
                time.sleep(wait)
        else:
            time.sleep(max(1.0, (until - now).total_seconds()))


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=int, default=340, help="この分数たったら終わる（次の回は runner.yml が起動する）")
    run(ap.parse_args(argv).minutes)


if __name__ == "__main__":
    main()
