"""収支の記録（2026-12-18 持ち主の指示）。買い目の読み取り・答え合わせ・集計・保存。画面は ledger_page.py。

- 1件＝1レース×1つの買い方：{"id", "date", "stadium", "race_number", "bet_type", "lines": [{"combo", "amount"}], "created_at", "result", "user"}
  amount は1点あたりの円。入れなかった時は無し（計算では ASSUMED 円とみなす）。
- 保存先は Firebase の v2/ledger/bets/{id}。1件ずつ書くので、別の端末で入れた記録を消さない。
- 人ごとに分ける（2026-12-18 持ち主の指示）：v2/ledger/users/{id} に {"id", "name"}。記録の "user" がその id。
  パスワードは無いので、名前を選べば誰の記録でも見られる。
- 結果と払戻は Boatrace Open API（GitHub 上の公開データ。全部の買い方の払戻がある）。当日の結果は、
  画面を開いている間 boaters からも取る（live_result。2026-12-18 持ち主の指示）。
  結果が確定したら記録にも書いておき、次からは取りに行かない。
"""
from __future__ import annotations

import datetime as dt
import itertools
import re
import unicodedata
import uuid

import pandas as pd

from .codes import STADIUMS

PATH = "v2/ledger/bets"
SIMS = "v2/ledger/sims"       # シミュレーション（実際には買っていない。形は収支の記録と同じ）
USERS = "v2/ledger/users"
NO_USER = "none"              # 人ごとに分ける前に入れた記録
NAME_MAX = 20
ASSUMED = 100                 # 金額を入れなかった時、1点いくらとみなすか
REFUND_PLACES = {14, 15, 16}  # F・L・欠場：その艇を含む目は返還
JST = dt.timezone(dt.timedelta(hours=9))
# 画面の名前 → (Open API の名前, 艇の数, 順番を区別するか)
BET_TYPES = {"3連単": ("trifecta", 3, True), "3連複": ("trio", 3, False), "2連単": ("exacta", 2, True),
             "2連複": ("quinella", 2, False), "拡連複": ("quinella_place", 2, False), "単勝": ("win", 1, True),
             "複勝": ("place", 1, True)}


# ---------------------------------------------------------------- 買い目の読み取り
def _norm(boats, ordered: bool) -> str:
    return "-".join(map(str, boats if ordered else sorted(boats)))


def parse_bets(text: str, bet_type: str, amount: int | None = None) -> list[dict]:
    """「1-2-3」「123」「1-23-234」（フォーメーション）「1-2-3:500」（この目だけ500円）を、空白・改行・カンマ区切りで読む。
    読めない時は ValueError（画面にそのまま出せる文）。"""
    _, n, ordered = BET_TYPES[bet_type]
    s = unicodedata.normalize("NFKC", text or "")
    s = re.sub(r"[‐‑‒–—―−ー→>=]", "-", s)
    s = re.sub(r"\s*([-:])\s*", r"\1", s)
    out: dict[str, int | None] = {}
    for tok in re.split(r"[\s,、/]+", s.strip()):
        if not tok:
            continue
        m = re.fullmatch(r"([1-6]+(?:-[1-6]+)*)(?::(\d+)円?)?", tok)
        if not m:
            raise ValueError(f"「{tok}」が読めません。艇番は1〜6で「{'-'.join('123'[:n])}」のように入れてください。")
        amt = int(m.group(2)) if m.group(2) else amount
        check_amount(amt)
        parts = m.group(1).split("-")
        if n == 1:
            parts = ["".join(parts)]
        elif len(parts) == 1 and len(tok.split(":")[0]) == n:
            parts = list(parts[0])                     # 123 → 1-2-3
        if len(parts) != n:
            raise ValueError(f"「{tok}」は{bet_type}の形ではありません（{n}艇を選びます）。")
        combos = [c for c in itertools.product(*[dict.fromkeys(p) for p in parts]) if len(set(c)) == n]
        if not combos:
            raise ValueError(f"「{tok}」は同じ艇が重なっています。")
        for c in combos:
            k = _norm(c, ordered)
            if k in out and out[k] != amt:
                raise ValueError(f"「{k}」が2回出てきて、金額が違います。")
            out[k] = amt
    if not out:
        raise ValueError("買い目を入れてください。")
    return [{"combo": k, "amount": v} if v is not None else {"combo": k} for k, v in out.items()]


def check_amount(amount: int | None) -> None:
    if amount is not None and (amount < 100 or amount % 100):
        raise ValueError("金額は100円単位で入れてください。")


def new_record(date: str, stadium: int, race_number: int, bet_type: str, lines: list[dict], user: str = NO_USER) -> dict:
    now = dt.datetime.now(JST)
    return {"id": f"{now:%Y%m%d%H%M%S}-{uuid.uuid4().hex[:8]}", "date": date, "stadium": int(stadium),
            "race_number": int(race_number), "bet_type": bet_type, "lines": lines, "user": user,
            "created_at": now.isoformat(timespec="seconds")}


# ---------------------------------------------------------------- 結果
def find_result(day: dict | None, rec: dict, today: dt.date) -> dict | None:
    """Open API の1日分の結果から、この記録のレースの結果。まだ出ていなければ None。
    中止のレースも「まだ」のレースも同じ空で入っているので、翌々日になっても空なら中止（全部返還）とみなす。"""
    x = next((r for r in (day or {}).get("results", []) if int(r["race_stadium_number"]) == rec["stadium"]
              and int(r["race_number"]) == rec["race_number"]), None)
    boats = (x or {}).get("boats") or []
    pays = (x or {}).get("payouts") or {}
    if any(pays.values()) or any(b.get("racer_place_number") for b in boats):
        if not any(pays.values()) and (today - dt.date.fromisoformat(rec["date"])).days < 2:
            return None                                # 着順だけ先に入った（払戻はまだ）
        return {"cancelled": False,
                "payouts": {t: {_key(p["combination"], t): int(p["payout"]) for p in pays.get(api) or [] if p.get("combination")}
                            for t, (api, _, _) in BET_TYPES.items()},
                "refund_boats": [int(b["racer_boat_number"]) for b in boats if b.get("racer_place_number") in REFUND_PLACES]}
    if x is not None and (today - dt.date.fromisoformat(rec["date"])).days >= 2:
        return {"cancelled": True, "payouts": {}, "refund_boats": []}
    return None


def live_result(live: tuple[dict, bool] | None, rec: dict, today: dt.date) -> dict | None:
    """boaters の結果（results_boaters.live_race）から。着順がそろう前は "provisional"（速報）を付け、後で取り直す。"""
    if live is None:
        return None
    race, final = live
    if final and not race["boats"]:
        return {"cancelled": True, "payouts": {}, "refund_boats": []}
    if not race["payouts"].get(BET_TYPES[rec["bet_type"]][0]):
        return None                                    # この買い方の払戻がまだ無い（空のまま答え合わせすると「返還」になる）
    res = find_result({"results": [race]}, rec, today)
    return res if res is None or final else dict(res, provisional=True)


def waiting(rec: dict) -> bool:
    """結果がまだ、または速報のまま。"""
    res = rec.get("result")
    return not res or bool(res.get("provisional"))


def _key(combination: str, bet_type: str) -> str:
    return _norm([int(c) for c in re.findall(r"[1-6]", combination)], BET_TYPES[bet_type][2])


def settle(rec: dict) -> dict:
    """1件の答え合わせ。stake＝買った額（返還を除く）、refund＝返還、payout＝払戻。結果がまだなら settled=False。"""
    lines = rec.get("lines") or []
    amounts = [ln.get("amount") or ASSUMED for ln in lines]
    out = {"points": len(lines), "total": sum(amounts), "assumed": any(not ln.get("amount") for ln in lines),
           "settled": False, "stake": 0, "refund": 0, "payout": 0, "hit": False, "live_points": 0, "hit_points": 0, "hits": []}
    res = rec.get("result")
    if not res:
        return out
    pays = (res.get("payouts") or {}).get(rec["bet_type"]) or {}
    bad = {str(b) for b in res.get("refund_boats") or []}
    for ln, a in zip(lines, amounts):
        if res.get("cancelled") or not pays or bad & set(ln["combo"].split("-")):
            out["refund"] += a
            continue
        out["stake"] += a
        out["live_points"] += 1
        if ln["combo"] in pays:
            out["payout"] += a // 100 * int(pays[ln["combo"]])
            out["hit_points"] += 1
            out["hits"].append(ln["combo"])
    out.update(settled=True, hit=bool(out["hits"]))
    return out


# ---------------------------------------------------------------- 集計
def table(records: list[dict], extra: tuple[str, ...] = ()) -> pd.DataFrame:
    rows = [dict({k: r[k] for k in ("id", "date", "stadium", "race_number", "bet_type", "created_at") + extra}, month=r["date"][:7],
                 place=STADIUMS[r["stadium"]][0], **settle(r)) for r in records]
    d = pd.DataFrame(rows)
    return d.sort_values(["date", "created_at"], ascending=False).reset_index(drop=True) if len(d) else d


def summarize(d: pd.DataFrame, by: tuple[str, ...] = ("date", "stadium", "race_number")) -> dict:
    """結果が出た記録だけの合計。的中率はレース単位（同じレースを何件に分けて入れても1レース）。by=("id",) なら1件ごと。
    全部返還のレースは数えない。"""
    z = {"races": 0, "hit_races": 0, "points": 0, "hit_points": 0, "stake": 0, "payout": 0, "profit": 0,
         "hit_rate": None, "point_rate": None, "roi": None}
    if d.empty:
        return z
    s = d[d.settled & (d.stake > 0)]
    if s.empty:
        return z
    g = s.groupby(list(by)).hit.any()
    z.update(races=len(g), hit_races=int(g.sum()), points=int(s.live_points.sum()), hit_points=int(s.hit_points.sum()),
             stake=int(s.stake.sum()), payout=int(s.payout.sum()))
    z.update(profit=z["payout"] - z["stake"], hit_rate=z["hit_races"] / z["races"], point_rate=z["hit_points"] / z["points"],
             roi=z["payout"] / z["stake"])
    return z


# ---------------------------------------------------------------- 保存
def load_all(store, path: str = PATH) -> list[dict]:
    d = store.get(path) or {}
    return [r for r in d.values() if isinstance(r, dict) and r.get("lines")]


def save(store, rec: dict, path: str = PATH) -> None:
    store.put(f"{path}/{rec['id']}", rec)


def delete(store, rec_id: str, path: str = PATH) -> None:
    if not re.fullmatch(r"[0-9a-f-]+", rec_id):        # 空だと全部消えるので、番号の形だけ通す
        raise ValueError("記録の番号が正しくありません")
    store.delete(f"{path}/{rec_id}")


# ---------------------------------------------------------------- ユーザー
def clean_name(name: str, users: list[dict], own_id: str | None = None) -> str:
    """名前を整える。空・長すぎ・ほかの人と同じ名前は ValueError。"""
    n = " ".join(unicodedata.normalize("NFKC", name or "").split())
    if not n:
        raise ValueError("名前を入れてください。")
    if len(n) > NAME_MAX:
        raise ValueError(f"名前は{NAME_MAX}文字までにしてください。")
    if any(u["name"] == n and u["id"] != own_id for u in users):
        raise ValueError(f"「{n}」はもう登録されています。")
    return n


def new_user(name: str, users: list[dict]) -> dict:
    return {"id": uuid.uuid4().hex[:12], "name": clean_name(name, users),
            "created_at": dt.datetime.now(JST).isoformat(timespec="seconds")}


def load_users(store) -> list[dict]:
    d = store.get(USERS) or {}
    return sorted((u for u in d.values() if isinstance(u, dict) and u.get("name")), key=lambda u: u.get("created_at", ""))


def save_user(store, user: dict) -> None:
    store.put(f"{USERS}/{user['id']}", user)


def delete_user(store, user_id: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{12}", user_id):
        raise ValueError("ユーザーの番号が正しくありません")
    store.delete(f"{USERS}/{user_id}")
