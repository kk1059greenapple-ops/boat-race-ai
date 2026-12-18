"""条件に合うレースを見つけて Discord で知らせる（2026-12-08 持ち主の指示）。GitHub Actions で20分ごとに動かす。

条件：AIのおすすめ 6点 か 10点 で、「AIの確率の合計（的中確率）60%以上」かつ「合成オッズ1.5倍以上」。
- 締切まで MIN_LEFT〜WINDOW 分のレースだけを見る（出走表は GitHub 上の Boatrace Open API）。
- 展示（展示タイム）が出ていて、オリジナル展示も出ている（江戸川はもともと無いので展示だけでよい）レースを、
  boaters から展示とその時のオッズを読んで（1レース2ページ・2秒以上あけて）予想する。
- 展示とオリジナル展示（江戸川は展示だけ）が出るまでは判定しない。出ないまま締切が近づいたレースは知らせない
  （2026-12-16 持ち主の指示。前は締切前の最後の見回りで、無いまま予想して知らせていた）。
- 展示がそろって判定したレースは data/notify/ の judged に記録し、もう読みに行かない（boaters の負担を増やさない）。
- 知らせたレースは data/notify/ に記録し、同じレースは2回知らせない。
- 送る時は GitHub の discord.yml を起動する（NOTIFY_VIA_GITHUB=1 の時）。ウェブフックの URL は GitHub の Secrets にだけ置く。
  NOTIFY_VIA_GITHUB が無い時は送らずに画面（ログ）に出すだけ。
- 過去のデータでは、この条件のレースの実際の的中率は約50〜55%で、AIの見込み（60%以上）より低い（reports 参照）。
- 万舟確率と万舟確率特化が両方 MANSHU_MIN（20%）以上のレースも、場名と何レース目かだけを別に知らせる（12-08 の指示、12-16 に万舟確率も条件に。買い目は載せない）。
  万舟の条件A・B（manshu_odds.CONDITIONS）は、当てはまれば文に添えるだけで、それだけでは知らせない（2026-12-18 持ち主の指示）。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import shutil
import subprocess
import sys

import requests

from . import fetch
from . import manshu_odds as MO
from . import nightly as N
from . import predict as P
from . import programs_boaters as PB
from . import recommend as RC
from .codes import STADIUMS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATE_DIR = os.environ.get("BOATRACE_NOTIFY_DIR", os.path.join(ROOT, "data", "notify"))
JST = dt.timezone(dt.timedelta(hours=9))
WINDOW_MIN = 18        # 締切まで18分以内のレースを見る。展示・オリジナル展示は締切15分前くらいに出るので、5分ごとに見て逃さない（2026-12-16 持ち主の話）
MIN_LEFT = 3           # 締切まで3分を切ったレースは見ない
INTERVAL = 5           # 見回りの間隔（分）。runner.NOTIFY_EVERY と同じ
COND_P = 0.60
COND_SYN = 1.5
POINTS = (6, 10)
MANSHU_MIN = 0.20     # 万舟確率（AI）と万舟確率特化（オッズ込み）が両方これ以上なら知らせる（2026-12-16 持ち主の指示。前は特化だけ）
NO_ORIGINAL = {3}      # オリジナル展示がもともと無い場（江戸川）
GITHUB_REPO = "kk1059greenapple-ops/boat-race-ai"
HEARTBEAT_BRANCH, HEARTBEAT_FILE = "heartbeat", "heartbeat.json"   # Mac が見回った合図（notify_backup.py がアプリから読む）
APP_URL = "https://boat-race-ai-icrbmhv7bnevivytxq46bk.streamlit.app/"

log = logging.getLogger("boatrace_ai.notify")
_MO_MODEL = None


def _closed(pg, date: str) -> dt.datetime | None:
    s = pg.closed_at
    if not s:
        return None
    try:
        t = dt.datetime.fromisoformat(str(s))
    except ValueError:
        try:
            t = dt.datetime.combine(dt.date.fromisoformat(date), dt.time.fromisoformat(str(s)[:5]))
        except ValueError:
            return None
    return t.replace(tzinfo=JST) if t.tzinfo is None else t


def candidates(programs: list, date: str, now: dt.datetime, window: int = WINDOW_MIN) -> list:
    """締切まで MIN_LEFT〜window 分のレース（締切の早い順）。"""
    out = []
    for pg in programs:
        c = _closed(pg, date)
        if c is None:
            continue
        left = (c - now).total_seconds() / 60
        if MIN_LEFT <= left <= window:
            out.append((c, pg))
    return [pg for _, pg in sorted(out, key=lambda x: x[0])]


def mark_absent(pg, ex) -> None:
    """展示で、進入も展示タイムも無い艇（他の艇には有る時）は欠場にする（毎晩の処理と同じ考え方）。"""
    if ex is None or not ex.has_exhibition:
        return
    eb = {b["boat"]: b for b in ex.boats}
    for r in pg.racers:
        b = eb.get(r["boat"], {})
        if b.get("ex_course") is None and b.get("ex_time") is None:
            r["absent"] = True


def ready(pg, ex) -> str | None:
    """予想してよいか。だめな時は理由。展示とオリジナル展示（江戸川は展示だけ）がそろうまで待つ。"""
    if sum(not r.get("absent") for r in pg.racers) < 3:
        return "出走3艇未満"
    if ex is None or not ex.has_exhibition:
        return "展示まだ"
    if pg.stadium not in NO_ORIGINAL and not ex.original_items:
        return "オリジナル展示まだ"
    return None


def ex_note(pg, ex) -> str:
    has_ex = ex is not None and ex.has_exhibition
    if pg.stadium in NO_ORIGINAL:
        orig = "もともと無い場"
    elif ex is not None and ex.original_items:
        orig = ex.original_status or "あり"
    else:
        orig = "なし（無いまま予想）"
    return f"展示：{'あり' if has_ex else 'なし（無いまま予想）'}／オリジナル展示：{orig}"


def check_sets(d) -> list[dict]:
    """with_odds 済みの120通りから、6点・10点で条件に合うもの。"""
    dd = d[d.odds.notna() & (d.odds > 0)]
    out = []
    for n in POINTS:
        s = next(x for x in RC.make_sets(dd, "count", n) if x.key == "ai")
        if len(s.rows) == n and s.total_p >= COND_P and s.syn_odds >= COND_SYN:
            out.append({"points": n, "p": float(s.total_p), "syn": float(s.syn_odds),
                        "combos": sorted(s.rows.combo.tolist())})
    return out


def message(pg, ex, closed: dt.datetime | None, hits: list[dict], odds_at: dt.datetime) -> str:
    name = STADIUMS.get(pg.stadium, (str(pg.stadium),))[0]
    lines = [f"【条件に合うレース】{name} {pg.race_number}R" + (f"（締切 {closed:%H:%M}）" if closed else "")]
    for h in hits:
        lines.append(f"■ AIのおすすめ {h['points']}点：的中確率 {100 * h['p']:.0f}% ・合成オッズ {h['syn']:.2f}倍")
        lines.append("  " + " ".join(h["combos"]))
    lines.append(ex_note(pg, ex))
    lines.append(f"オッズは {odds_at:%H:%M} 時点。締切までに動きます。")
    lines.append("過去の実際の的中率は約50〜55%（AIの見込みより低め）。")
    lines.append(APP_URL)
    return "\n".join(lines)


def manshu_conditions(pg, ex, pr, d) -> tuple[float | None, list[str]]:
    """万舟確率特化（オッズ込み）と、当てはまる条件（"A"・"B"）。モデルが無い・材料が足りない時は (None, [])。"""
    global _MO_MODEL
    if _MO_MODEL is None:
        _MO_MODEL = MO.load() or False
    model = _MO_MODEL
    if not model:
        return None, []
    w = getattr(ex, "weather", None) or {}
    f = MO.race_features(d.b1.values, d.p.values, d.odds.astype(float).values, pr.manshu, pg.stadium, pg.race_number,
                         getattr(pg, "grade", None), w.get("pv_wind"), w.get("pv_wave"))
    mo = MO.predict(model, f)
    if mo is None:
        return None, []
    f["mo"] = mo
    return mo, MO.matched_conditions(f)


def manshu_hit(mo: float | None, manshu: float | None) -> bool:
    """万舟確率と特化が両方 MANSHU_MIN 以上。条件A・Bだけでは知らせない（2026-12-18 持ち主の指示）。"""
    return mo is not None and manshu is not None and mo >= MANSHU_MIN and manshu >= MANSHU_MIN


def manshu_message(pg, closed: dt.datetime | None, mo: float | None, conds: list[str], ex=None,
                   manshu: float | None = None) -> str:
    name = STADIUMS.get(pg.stadium, (str(pg.stadium),))[0]
    rate = f"万舟率 {100 * manshu:.0f}%・" if manshu is not None else ""
    head = f"【{rate}万舟特化 {100 * mo:.0f}%】" if mo is not None else "【万舟】"
    lines = [head + f"{name} {pg.race_number}R" + (f"（締切 {closed:%H:%M}）" if closed else "")]
    if conds:
        lines.append(f"万舟の条件{'・'.join(conds)}にも当てはまります")
    note = ex_note(pg, ex)
    if "なし" in note:
        lines.append(note)
    return "\n".join(lines + [APP_URL])


def gh_path() -> str | None:
    """gh の場所。launchd の PATH には ~/.local/bin が無いので、よくある置き場所も探す（2026-12-14 これで 12/9 から送れていなかった）。"""
    found = shutil.which("gh")
    if found:
        return found
    for c in ("~/.local/bin/gh", "/opt/homebrew/bin/gh", "/usr/local/bin/gh"):
        c = os.path.expanduser(c)
        if os.access(c, os.X_OK):
            return c
    return None


def send(text: str) -> bool:
    """GitHub の discord.yml（ウェブフックの URL を Secrets に持つ）に Discord へ送ってもらう。2000文字を超える文は discord.yml が分ける。"""
    if os.environ.get("NOTIFY_VIA_GITHUB") != "1":
        print("（NOTIFY_VIA_GITHUB=1 が無いので送らずに表示）\n" + text)
        return False
    gh = gh_path()
    if gh is None:
        log.error("Discord の送信を GitHub に頼めませんでした：gh コマンドが見つかりません")
        return False
    r = subprocess.run([gh, "workflow", "run", "discord.yml", "--repo", GITHUB_REPO, "-f", f"text={text}"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        log.error("Discord の送信を GitHub に頼めませんでした：%s", r.stderr[:200])
    return r.returncode == 0


def state_path(date: str) -> str:
    return os.path.join(STATE_DIR, date[:4], date.replace("-", "") + ".json")


def load_state(date: str) -> dict:
    p = state_path(date)
    st = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {"sent": {}, "warned": False}
    st.setdefault("sent_manshu", {})
    return st


def save_state(date: str, st: dict) -> None:
    p = state_path(date)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(st, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def beat(now: dt.datetime | None = None) -> bool:
    """見回った合図と今日の記録を GitHub の heartbeat ブランチに置く。毎回1コミットだけに置き換えるので、履歴は増えず main も変わらない。"""
    now = now or dt.datetime.now(JST)
    date = now.date().isoformat()
    text = json.dumps({"at": now.isoformat(timespec="seconds"), "date": date, "state": load_state(date)}, ensure_ascii=False)

    def git(*a, stdin=None):
        return subprocess.run(["git", "-c", "user.name=github-actions[bot]",
                               "-c", "user.email=41898282+github-actions[bot]@users.noreply.github.com", *a],
                              cwd=ROOT, input=stdin, capture_output=True, text=True, timeout=60, check=True).stdout.strip()
    try:
        blob = git("hash-object", "-w", "--stdin", stdin=text)
        tree = git("mktree", stdin=f"100644 blob {blob}\t{HEARTBEAT_FILE}\n")
        commit = git("commit-tree", tree, "-m", "heartbeat")
        git("push", "-q", "-f", "origin", f"{commit}:refs/heads/{HEARTBEAT_BRANCH}")
        return True
    except (subprocess.SubprocessError, OSError) as e:
        log.warning("見回りの合図を置けませんでした（%s）", type(e).__name__)
        return False


def run(now: dt.datetime | None = None, dry_run: bool = False, io=None) -> dict:
    """io：アプリの代わりの見回り（notify_backup.py）の時だけ。記録の読み書き・送り方・見る範囲を差し替える。"""
    send_, window = (io.send, io.window) if io else (send, WINDOW_MIN)
    now = now or dt.datetime.now(JST)
    date = now.date().isoformat()
    prog = N.programs(date)
    if not prog and io is None:      # Open API に出走表が無い日は boaters から取る（2026-12-11 持ち主の指示）
        log.info("%s：Open API に出走表が無いので、boaters から取ります", date)
        try:
            PB.collect_day(date)
        except (fetch.FetchStopped, requests.RequestException, ValueError) as e:
            log.warning("boaters の出走表が取れません：%s", e)
        prog = N.programs(date)
    if not prog:
        log.warning("%s の出走表がまだありません", date)
        return {"date": date, "checked": 0, "sent": 0}
    programs = [pg for pg, _ in N.records_from_open(prog, None)]
    st = io.load(date) if io else load_state(date)
    st.setdefault("judged", {})
    todo = [pg for pg in candidates(programs, date, now, window) if f"{pg.stadium}-{pg.race_number}" not in st["judged"]
            and (f"{pg.stadium}-{pg.race_number}" not in st["sent"] or f"{pg.stadium}-{pg.race_number}" not in st["sent_manshu"])]
    log.info("%s：締切まで%d分以内で、まだ知らせていないレース %d", now.strftime("%H:%M"), window, len(todo))
    assets, sent, checked, changed = None, 0, 0, False
    for pg in todo:
        key = f"{pg.stadium}-{pg.race_number}"
        try:
            ex = fetch.fetch_exhibition(date, pg.stadium, pg.race_number)
            mark_absent(pg, ex)
            closed = _closed(pg, date)
            why = ready(pg, ex)
            if why:
                log.info("%s：%s", key, why)
                continue
            odds, t = fetch.fetch_odds(date, pg.stadium, pg.race_number)
        except FileNotFoundError:
            log.info("%s：ページが無い", key)
            continue
        except (fetch.FetchStopped, requests.RequestException) as e:
            log.error("boaters から読めませんでした（%s）。今回はここで止めます", e)
            if io:
                if isinstance(e, fetch.Refused):         # 断られたら、アプリの見回りはその日やめる
                    st["stopped"], changed = f"{now:%H:%M} {e}", True
                    send_(f"【お知らせ】アプリの代わりの見回りが、boaters に断られました（{now:%H:%M}）。今日はアプリからの通知を止めます。"
                          "Mac を開くと、Mac の見回りが再開します。")
                break
            if not st.get("warned") and not dry_run:
                send(f"【お知らせ】boaters から展示・オッズが読めませんでした（{now:%H:%M}）。今日の条件の通知が止まっているかもしれません。")
                st["warned"], changed = True, True
            break
        if len(odds) < 3:
            log.info("%s：オッズまだ", key)
            continue
        checked += 1
        if not dry_run:
            st["judged"][key] = now.isoformat(timespec="minutes")
            changed = True
        assets = assets or P.load_assets()
        pr = P.predict(assets, pg, ex, P.default_entry(pg, ex))
        d = RC.with_odds(pr.combos, odds)
        if key not in st["sent_manshu"]:
            mo, conds = manshu_conditions(pg, ex, pr, d)
            log.info("%s：万舟率 %.0f%%・万舟特化 %s・条件 %s", key, 100 * (pr.manshu or 0),
                     "−" if mo is None else f"{100 * mo:.0f}%", "・".join(conds) or "なし")
            if manshu_hit(mo, pr.manshu):
                text = manshu_message(pg, closed, mo, conds, ex, pr.manshu)
                ok = send_(text) if not dry_run else (print(text) or False)
                if ok or dry_run:
                    sent += 1
                if not dry_run:
                    st["sent_manshu"][key] = {"at": now.isoformat(timespec="minutes"), "mo": mo, "conds": conds, "ok": ok}
                    changed = True
        if key in st["sent"]:
            continue
        hits = check_sets(d)
        log.info("%s：%s", key, "条件に合う" if hits else "条件に合わない")
        if not hits:
            continue
        text = message(pg, ex, closed, hits, dt.datetime.fromtimestamp(t, JST))
        ok = send_(text) if not dry_run else (print(text) or False)
        if ok or dry_run:
            sent += 1
        if not dry_run:
            st["sent"][key] = {"at": now.isoformat(timespec="minutes"), "hits": hits, "ok": ok}
            changed = True
    if changed:
        io.save(date, st) if io else save_state(date, st)
    return {"date": date, "checked": checked, "sent": sent}


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "test", "send"],
                    help="test：テストのメッセージを1通送る／send：環境変数 TEXT をそのまま送る")
    ap.add_argument("--dry-run", action="store_true", help="送らず、記録もしない")
    ap.add_argument("--now", help="試し用：この時刻として動かす（例 2026-12-08T10:30）")
    a = ap.parse_args(argv)
    if a.cmd == "send":
        return 0 if send(os.environ.get("TEXT", "")) else 1
    if a.cmd == "test":
        ok = send("【テスト送信です】ボートレースAIの通知の見本です（実際のレースではありません）。\n\n"
                       "▼ 万舟率と万舟特化が両方20%以上の時\n【万舟率 23%・万舟特化 27%】びわこ 9R（締切 15:05）\n"
                       "万舟の条件Aにも当てはまります\n\n"
                       "▼ 的中確率60%以上・合成1.5倍以上の時\n【条件に合うレース】びわこ 9R（締切 15:05）\n"
                       "■ AIのおすすめ 6点：的中確率 62% ・合成オッズ 1.55倍\n  1-2-3 1-2-4 1-3-2 1-3-4 1-4-2 1-4-3\n\n" + APP_URL)
        print("送れました" if ok else "送れませんでした")
        return 0 if ok else 1
    now = dt.datetime.fromisoformat(a.now).replace(tzinfo=JST) if a.now else None
    print(run(now, dry_run=a.dry_run))
    if os.environ.get("NOTIFY_VIA_GITHUB") == "1" and not a.dry_run and not a.now:
        beat()


if __name__ == "__main__":
    sys.exit(main())
