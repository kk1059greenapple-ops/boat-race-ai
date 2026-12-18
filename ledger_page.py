"""収支ページ（2026-12-18 持ち主の指示）。app.py から呼ぶ。計算と保存は boatrace_ai/ledger.py。
ユーザー選び・答え合わせ・一覧は、シミュレーションページ（sim_page.py）も使う。"""
from __future__ import annotations

import datetime as dt
import html
import logging
import time

import pandas as pd
import streamlit as st

from boatrace_ai import ledger as L
from boatrace_ai import nightly as N
from boatrace_ai import results_boaters as RBS
from boatrace_ai.codes import STADIUMS

FIRST_DAY = dt.date(2024, 1, 1)
RELOAD_SEC = 60          # ほかの端末で入れた記録を取り込む間隔
LIST_MAX = 50
ALL = "全"                # 艇番の「全部」
RACE = ("date", "stadium", "race_number")     # 的中率の数え方：同じレースは1つに数える
LIVE_FROM = 8 * 60       # 締切から何秒たったら boaters に結果を見に行くか（払戻は約10分後に載る）
LIVE_EVERY = 2 * 60      # 同じレースを見に行く間隔（締切から1時間まで）
LIVE_LATER = 30 * 60     # それより後の間隔
LIVE_MAX = 5             # 1回に見るレースの数（2秒以上あけて1つずつ行くので、待たせすぎないため）

log = logging.getLogger("boatrace_ai.ledger_page")

TABLE = '<div style="overflow-x:auto"><table class="t" style="font-size:0.85rem; white-space:nowrap">'


@st.cache_data(ttl=300, max_entries=40, show_spinner=False)
def _results(date: str) -> dict | None:
    return N.open_api_json("results", date)


@st.cache_data(ttl=600, max_entries=40, show_spinner=False)
def _races(date: str) -> set | None:
    """その日に開催がある (場, R)。データが無い日は None。"""
    j = N.open_api_json("programs", date)
    return {(int(x["race_stadium_number"]), int(x["race_number"])) for x in j["programs"]} if j else None


def _today() -> dt.date:
    return dt.datetime.now(L.JST).date()


STATE = {L.PATH: "lg_records", L.SIMS: "sm_records"}      # 保存場所 → 画面で持つ名前


def _records(store, path: str = L.PATH) -> list[dict]:
    s = st.session_state
    if store is not None and time.time() - s.get("lg_at", 0) > RELOAD_SEC:
        s.lg_records, s.sm_records, s.lg_users = L.load_all(store), L.load_all(store, L.SIMS), L.load_users(store)
        s.lg_at = time.time()
    s.setdefault("lg_users", [])
    return s.setdefault(STATE[path], [])


def _attach_results(store, records: list[dict], path: str = L.PATH) -> None:
    """結果がまだの記録に結果を付ける。付いたら保存して、次からは取りに行かない。"""
    wait = [r for r in records if L.waiting(r) and r["date"] <= _today().isoformat()]
    for date in sorted({r["date"] for r in wait}):
        try:
            day = _results(date)
        except Exception:  # noqa: BLE001  取れない時は「結果待ち」のまま
            continue
        for r in (x for x in wait if x["date"] == date):
            res = L.find_result(day, r, _today())
            if res:
                r["result"] = res
                if store is not None:
                    L.save(store, r, path)


@st.cache_data(ttl=600, max_entries=10, show_spinner=False)
def _closed(date: str) -> dict:
    """(場, R) → 締切の時刻（秒）。"""
    j = N.open_api_json("programs", date)
    return {(int(x["race_stadium_number"]), int(x["race_number"])):
            dt.datetime.strptime(x["race_closed_at"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=L.JST).timestamp()
            for x in (j or {}).get("programs", []) if x.get("race_closed_at")}


@st.cache_data(ttl=LIVE_LATER, max_entries=500, show_spinner=False)
def _live(date: str, stadium: int, race_number: int, slot: int):
    """boaters の結果。slot（時間の区切り）が同じ間は、誰が何回開いても取り直さない。"""
    try:
        return RBS.fetch_live(date, stadium, race_number)
    except Exception as e:  # noqa: BLE001  取れない時も、次の区切りまで取り直さない
        log.warning("%s %s-%s: %s", date, stadium, race_number, e)
        return None


def _live_update(store, records: list[dict], now: float, path: str) -> bool:
    """締切を過ぎた結果待ち・速報の記録に、boaters の結果を付ける。変わったら True。昨日より前は Open API に任せる。"""
    first = (_today() - dt.timedelta(days=1)).isoformat()
    races: dict[tuple, list[dict]] = {}
    for r in records:
        if L.waiting(r) and first <= r["date"] <= _today().isoformat():
            races.setdefault((r["date"], r["stadium"], r["race_number"]), []).append(r)
    due = []
    for k in races:
        try:
            at = _closed(k[0]).get(k[1:])
        except Exception:  # noqa: BLE001
            at = None
        if at and now >= at + LIVE_FROM:
            due.append((at, k))
    changed = False
    # 終わったばかりのレースから
    for at, k in sorted(due, reverse=True)[:LIVE_MAX]:
        live = _live(*k, int(now // (LIVE_EVERY if now - at < 3600 else LIVE_LATER)))
        for r in races[k]:
            res = L.live_result(live, r, _today())
            if res and res != r.get("result"):
                r["result"], changed = res, True
                if store is not None:
                    L.save(store, r, path)
    return changed


@st.fragment(run_every=60)
def _watch(store, records: list[dict], path: str) -> None:
    """開いている間、1分ごとに結果待ちのレースを見る。結果が付いたらページ全体を出し直す。"""
    try:
        changed = _live_update(store, records, time.time(), path)
    except Exception as e:  # noqa: BLE001
        st.caption(f"結果を保存できませんでした。1分後にやり直します。（{type(e).__name__}）")
        return
    if changed:
        st.rerun()
    st.markdown("<div class='small'>結果待ちのレースは、締切の約10分後から自動で確かめます（このページを開いている間）。</div>", unsafe_allow_html=True)


def _live_section(store, records: list[dict], path: str) -> None:
    """当日（と昨日）の結果待ちを見張る所と、速報の説明。"""
    wait = [r for r in records if L.waiting(r) and r["date"] >= (_today() - dt.timedelta(days=1)).isoformat()]
    if wait:
        _watch(store, wait, path)
    if any(r.get("result") and L.waiting(r) for r in records):
        st.markdown("<div class='small'>（速報）…払戻が出たばかりのレースです。フライングや欠場の返還は、着順が出てから直します。</div>",
                    unsafe_allow_html=True)


def _amount_key(k: tuple[str, str]) -> str:
    return f"lg_a_{k[0]}_{k[1]}"


def _cart() -> dict[tuple[str, str], int | None]:
    """これから記録する買い目。(買い方, 目) → 金額。入力欄の今の値を反映する（ほかのページへ行っても残るように、欄とは別に持つ）。"""
    s = st.session_state
    cart = s.setdefault("lg_cart", {})
    for k in cart:
        if _amount_key(k) in s:
            cart[k] = s[_amount_key(k)]
    return cart


def _picked() -> list[str]:
    """選んだ艇番の組み合わせ。まだ足りない・同じ艇だけの時は空。"""
    s = st.session_state
    n = L.BET_TYPES[s.lg_type][1]
    cols = [s.get(f"lg_p{i}") or [] for i in range(n)]
    if not all(cols):
        return []
    try:
        text = "-".join("123456" if ALL in c else "".join(map(str, sorted(c))) for c in cols)
        return [x["combo"] for x in L.parse_bets(text, s.lg_type)]
    except ValueError:
        return []


def _on_pick() -> None:
    """選んだ目を一覧に足す。もう一覧にある目は、入れた金額のまま残す。"""
    s = st.session_state
    cart = _cart()
    for c in _picked():
        cart.setdefault((s.lg_type, c), s.lg_unit)
    for i in range(3):
        s[f"lg_p{i}"] = []


def _on_same_amount() -> None:
    s = st.session_state
    for k in _cart():
        s.lg_cart[k] = s[_amount_key(k)] = s.lg_unit


def _on_clear() -> None:
    st.session_state.lg_cart = {}


def _on_add(store, user: str) -> None:
    s = st.session_state
    cart = _cart()
    try:
        by_type: dict[str, list[dict]] = {}
        for (t, c), a in cart.items():
            if a == 0:                                   # 0円の目は買わない
                continue
            try:
                L.check_amount(a)
            except ValueError as e:
                raise ValueError(f"{t} {c}：{e}") from None
            by_type.setdefault(t, []).append({"combo": c, "amount": int(a)} if a else {"combo": c})
        if not by_type:
            raise ValueError("金額を入れた買い目がありません。")
        date = s.lg_date.isoformat()
        try:
            races = _races(date)
        except Exception:  # noqa: BLE001
            races = None
        if races is not None and (s.lg_stadium, s.lg_race) not in races:
            raise ValueError(f"{date} の{STADIUMS[s.lg_stadium][0]} {s.lg_race}R は開催が見つかりません。日付と場を確かめてください。")
        for t, lines in by_type.items():                 # 1件＝1つの買い方
            rec = L.new_record(date, s.lg_stadium, s.lg_race, t, lines, user)
            if store is not None:
                L.save(store, rec)
            s.setdefault("lg_records", []).append(rec)
            for k in [k for k in cart if k[0] == t]:     # 途中で失敗して押し直しても、同じ目が2件にならないように
                del cart[k]
        s.lg_cart = {}
        s.lg_msg = ("ok", f"{STADIUMS[s.lg_stadium][0]} {s.lg_race}R "
                          f"{'・'.join(f'{t} {len(x)}点' for t, x in by_type.items())}を記録しました。")
    except ValueError as e:
        s.lg_msg = ("error", str(e))
    except Exception as e:  # noqa: BLE001
        s.lg_msg = ("error", f"保存できませんでした。保存できていない買い目は残っているので、もう一度押してください。（{type(e).__name__}）")


def _failed(what: str, e: Exception) -> tuple[str, str]:
    return ("error", str(e) if isinstance(e, ValueError) else f"{what}できませんでした。もう一度試してください。（{type(e).__name__}）")


def _on_add_user(store) -> None:
    s = st.session_state
    try:
        u = L.new_user(s.lg_new_name, s.lg_users)
        if store is not None:
            L.save_user(store, u)
        s.lg_users = s.lg_users + [u]
        s.lg_user, s.lg_new_name = u["id"], ""
        s.lg_msg = ("ok", f"「{u['name']}」を追加しました。")
    except Exception as e:  # noqa: BLE001
        s.lg_msg = _failed("追加", e)


def _on_rename(store, user: dict) -> None:
    s = st.session_state
    try:
        u = dict(user, name=L.clean_name(s[f"lg_name_{user['id']}"], s.lg_users, user["id"]))
        if store is not None:
            L.save_user(store, u)
        s.lg_users = [u if x["id"] == u["id"] else x for x in s.lg_users]
        s.lg_msg = ("ok", f"名前を「{u['name']}」に変えました。")
    except Exception as e:  # noqa: BLE001
        s.lg_msg = _failed("変更", e)


def _on_delete_user(store, user: dict) -> None:
    s = st.session_state
    try:
        if store is not None:
            if any(r.get("user") == user["id"] for p in STATE for r in L.load_all(store, p)):   # ほかの端末で入れた記録が残っていないか
                s.lg_at = 0
                raise ValueError("この人の記録が残っているので削除できません。先に収支とシミュレーションの記録を削除してください。")
            L.delete_user(store, user["id"])
        s.lg_users = [x for x in s.lg_users if x["id"] != user["id"]]
        s.lg_msg = ("ok", f"「{user['name']}」を削除しました。")
    except Exception as e:  # noqa: BLE001
        s.lg_msg = _failed("削除", e)


def _pick_user(store, records: list[dict], label: str = "誰の収支？") -> str | None:
    """誰の記録かを選ぶ。選んだ人は URL（?user=番号）に残し、開き直しても同じ人のままにする。"""
    s = st.session_state
    names = {u["id"]: u["name"] for u in s.lg_users}
    if any(r.get("user", L.NO_USER) not in names for r in records):
        names[L.NO_USER] = "名前なし"
    ids = list(names)
    if s.get("lg_user") not in ids:
        s.pop("lg_user", None)
        if ids:
            q = st.query_params.get("user")
            s.lg_user = q if q in ids else ids[0]
    user = st.selectbox(label, ids, format_func=names.get, key="lg_user", filter_mode=None) if ids else None
    if user and st.query_params.get("user") != user:
        st.query_params["user"] = user
    with st.expander("👤 ユーザーを追加・変更する", expanded=not ids):
        st.text_input("追加する人の名前", key="lg_new_name", max_chars=L.NAME_MAX)
        st.button("ユーザーを追加", on_click=_on_add_user, args=(store,), width="stretch")
        me = next((u for u in s.lg_users if u["id"] == user), None)
        if me:
            st.text_input(f"「{me['name']}」の名前を変える", value=me["name"], key=f"lg_name_{me['id']}", max_chars=L.NAME_MAX)
            st.button("名前を変更", on_click=_on_rename, args=(store, me), width="stretch")
            if not any(r.get("user") == me["id"] for p in STATE for r in _records(store, p)):
                st.button(f"「{me['name']}」を削除（記録が無い人だけ）", on_click=_on_delete_user, args=(store, me), width="stretch")
    return user


def _of_user(records: list[dict], user: str) -> list[dict]:
    known = {u["id"] for u in st.session_state.lg_users}
    return [r for r in records if (r.get("user") if r.get("user") in known else L.NO_USER) == user]


def _on_delete(store, rec_id: str, path: str) -> None:
    s = st.session_state
    try:
        if store is not None:
            L.delete(store, rec_id, path)
        s[STATE[path]] = [r for r in s[STATE[path]] if r["id"] != rec_id]
        s.lg_msg = ("ok", "記録を削除しました。")
    except Exception as e:  # noqa: BLE001
        s.lg_msg = ("error", f"削除できませんでした。もう一度試してください。（{type(e).__name__}）")


def _on_refresh() -> None:
    _results.clear()
    st.session_state.lg_at = 0


def _pct(x) -> str:
    return "−" if x is None else f"{100 * x:.1f}%"


def _signed(v: int) -> str:
    return f"<span class='{'good' if v > 0 else ''}'>{v:+,}円</span>" if v else "0円"


def _group_table(d: pd.DataFrame, col: str, label: str, by: tuple = RACE, unit: str = "レース") -> str:
    h = (f"{TABLE}<tr><th>{label}</th><th class='num'>{unit}</th><th class='num'>的中率</th><th class='num'>回収率</th>"
         "<th class='num'>投資</th><th class='num'>払戻</th><th class='num'>収支</th></tr>")
    rows = [(k, L.summarize(g, by)) for k, g in d.groupby(col)]
    rows = sorted(rows, key=lambda x: x[0], reverse=True) if col == "month" else sorted(rows, key=lambda x: -x[1]["stake"])
    for k, s in rows:
        if s["races"]:
            h += (f"<tr><td>{html.escape(str(k))}</td><td class='num'>{s['races']:,}</td><td class='num'>{_pct(s['hit_rate'])}</td>"
                  f"<td class='num'>{_pct(s['roi'])}</td><td class='num'>{s['stake']:,}</td><td class='num'>{s['payout']:,}</td>"
                  f"<td class='num'>{_signed(s['profit'])}</td></tr>")
    return h + "</table></div>"


def _form(store, user: str) -> None:
    s = st.session_state
    s.setdefault("lg_date", _today())
    c1, c2 = st.columns(2)
    c1.date_input("日付（過去の日も選べます）", key="lg_date", min_value=FIRST_DAY, max_value=_today() + dt.timedelta(days=1))
    c2.selectbox("レース", list(range(1, 13)), format_func=lambda r: f"{r}R", key="lg_race", filter_mode=None)
    c1, c2 = st.columns(2)
    c1.selectbox("場", list(STADIUMS), format_func=lambda x: f"{x:02d} {STADIUMS[x][0]}", key="lg_stadium", filter_mode=None)
    c2.selectbox("買い方", list(L.BET_TYPES), key="lg_type", filter_mode=None)
    _, n, ordered = L.BET_TYPES[s.lg_type]
    for i in range(n):
        st.pills("艇番" if n == 1 else f"{i + 1}着" if ordered else f"{i + 1}艇目", [1, 2, 3, 4, 5, 6, ALL], selection_mode="multi",
                 key=f"lg_p{i}")
    s.setdefault("lg_unit", L.ASSUMED)
    st.number_input("1点の金額（円・追加した後で目ごとに変えられます）", key="lg_unit", min_value=100, step=100)
    m = len(_picked())
    st.button(f"＋ {m}点を追加" if m else "＋ 艇番を選んでください", key="lg_pick", on_click=_on_pick, disabled=not m, width="stretch")
    cart = _cart()
    if not cart:
        return
    st.markdown("**記録する買い目**")
    for t in dict.fromkeys(t for t, _ in cart):
        st.markdown(f"<div class='small'>{t}</div>", unsafe_allow_html=True)
        with st.container(horizontal=True):              # スマホでも2つずつ横に並ぶ
            for k in [k for k in cart if k[0] == t]:
                s.setdefault(_amount_key(k), cart[k])
                st.number_input(k[1], key=_amount_key(k), min_value=0, step=100, width=145)
    st.caption("金額は目ごとに変えられます。0円にした目は記録しません。")
    if any(a != s.lg_unit for a in cart.values()):
        st.button(f"全部 {s.lg_unit or L.ASSUMED:,}円にそろえる", on_click=_on_same_amount, width="stretch")
    st.button("買い目を全部消す", on_click=_on_clear, width="stretch")
    live = [a or L.ASSUMED for a in cart.values() if a != 0]
    st.markdown(f"<div><b>{STADIUMS[s.lg_stadium][0]} {s.lg_race}R　{len(live)}点・合計 {sum(live):,}円</b></div>", unsafe_allow_html=True)
    st.button("記録する", type="primary", width="stretch", on_click=_on_add, args=(store, user))


def _summary(d: pd.DataFrame, by: tuple = RACE, unit: str = "レース") -> None:
    s = L.summarize(d, by)
    wait = int((~d.settled).sum())
    st.markdown(f"""<div class='card'><div class='label'>回収率</div><div class='big'>{_pct(s['roi'])}</div>
<div>投資 {s['stake']:,}円 ／ 払戻 {s['payout']:,}円 ／ 収支 {_signed(s['profit'])}</div></div>
<div class='card'><div class='label'>的中率（{unit}単位）</div><div class='big'>{_pct(s['hit_rate'])}</div>
<div>{s['races']:,}{unit}中 {s['hit_races']:,}{unit}的中（買い目では {s['points']:,}点中 {s['hit_points']:,}点）</div></div>""", unsafe_allow_html=True)
    notes = ["返還された分は、投資にも払戻にも入れていません。"]
    if wait:
        notes.append(f"結果待ちの{wait}件は、まだ計算に入れていません。")
    if d.assumed.any():
        notes.append(f"金額を入れていない買い目は、1点{L.ASSUMED}円として計算しています。")
    st.markdown(f"<div class='small'>{' '.join(notes)}</div>", unsafe_allow_html=True)


def _at(ln: dict) -> str:
    return f"・{ln['odds']:,.1f}倍" if ln.get("odds") else ""


def _status(r, rec: dict) -> str:
    if not r.settled:
        return "結果待ち"
    if not r.stake:
        return "返還"
    return f"{'🎯 的中' if r.hit else '不的中'} {r.payout - r.stake:+,}円{'（速報）' if L.waiting(rec) else ''}"


def _list(store, d: pd.DataFrame, records: list[dict], path: str = L.PATH, extra=None) -> None:
    """extra(store, 記録)：1件ごとの中に足す部品（シミュレーションの「買った」ボタン）。"""
    by_id = {r["id"]: r for r in records}
    for r in d.head(LIST_MAX).itertuples():
        rec = by_id[r.id]
        with st.expander(f"{r.date[5:].replace('-', '/')} {r.place} {r.race_number}R {rec.get('set_name') or r.bet_type} {r.points}点　{_status(r, rec)}"):
            pays = ((rec.get("result") or {}).get("payouts") or {}).get(r.bet_type) or {}
            tx = "　".join(f"{ln['combo']}（{ln['amount']:,}円{_at(ln)}）" if ln.get("amount") else ln["combo"] for ln in rec["lines"])
            st.markdown(f"<div>{html.escape(tx)}</div><div class='small'>購入 {r.total:,}円{'（金額なしは100円で計算）' if r.assumed else ''}"
                        f"{f' ／ 返還 {r.refund:,}円' if r.refund else ''}{f' ／ 払戻 {r.payout:,}円' if r.settled else ''}</div>"
                        + (f"<div class='small'>配分：{html.escape(rec['method'])}</div>" if rec.get("method") else "")
                        + (f"<div class='small'>結果：{'、'.join(f'{html.escape(k)}（{int(v):,}円）' for k, v in pays.items())}</div>" if pays else ""),
                        unsafe_allow_html=True)
            if extra:
                extra(store, rec)
            if st.checkbox("この記録を削除する", key=f"lg_c_{r.id}"):
                st.button("削除（元に戻せません）", key=f"lg_d_{r.id}", on_click=_on_delete, args=(store, r.id, path))
    if len(d) > LIST_MAX:
        st.caption(f"新しい{LIST_MAX}件だけ表示しています（計算には{len(d):,}件全部が入っています）。")


def render(store) -> None:
    st.markdown("#### 収支")
    if store is None:
        st.error("保存先（Firebase）がまだ設定されていません。今入れた記録は、アプリを閉じると消えます。")
    try:
        records = _records(store)
    except Exception as e:  # noqa: BLE001
        st.error(f"保存した記録を読み込めませんでした。時間をおいて開き直してください。（{type(e).__name__}）")
        return                                          # 読めないまま入力させない（記録が無いように見えるため）
    user = _pick_user(store, records)
    if user:
        with st.expander("✏️ 買い目を記録する", expanded=True):
            _form(store, user)
    if "lg_msg" in st.session_state:
        kind, text = st.session_state.pop("lg_msg")
        (st.error if kind == "error" else st.success)(text)
    if not user:
        st.markdown("<div class='small'>名前を入れて「ユーザーを追加」を押すと、その人の収支を記録できます。</div>", unsafe_allow_html=True)
        return
    records = _of_user(records, user)
    if not records:
        st.markdown("<div class='small'>この人の記録はまだありません。</div>", unsafe_allow_html=True)
        return
    try:
        _attach_results(store, records)
    except Exception as e:  # noqa: BLE001
        st.warning(f"結果は計算できましたが、保存できませんでした。次に開いた時にやり直します。（{type(e).__name__}）")
    _live_section(store, records, L.PATH)
    d = L.table(records)
    months = sorted(d.month.unique(), reverse=True)
    c1, c2 = st.columns(2)
    m = c1.selectbox("期間", ["全期間"] + months, key="lg_f_month", filter_mode=None)
    t = c2.selectbox("買い方で絞る", ["全部"] + [x for x in L.BET_TYPES if x in set(d.bet_type)], key="lg_f_type", filter_mode=None)
    d = d[((m == "全期間") | (d.month == m)) & ((t == "全部") | (d.bet_type == t))]
    if d.empty:
        st.markdown("<div class='small'>この条件の記録はありません。</div>", unsafe_allow_html=True)
        return
    _summary(d)
    if L.summarize(d)["races"]:
        for tab, (col, label) in zip(st.tabs(["月ごと", "場ごと", "買い方ごと"]), (("month", "月"), ("place", "場"), ("bet_type", "買い方"))):
            tab.markdown(_group_table(d, col, label), unsafe_allow_html=True)
    st.markdown("##### 記録")
    st.button("最新の結果を確認", on_click=_on_refresh, width="stretch")
    _list(store, d, records)
