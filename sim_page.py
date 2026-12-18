"""シミュレーション（2026-12-18 持ち主の指示）。実際には買わずに、買い目と資金配分を保存して、結果が出たら回収を計算する。
- panel：予想ページの買い目の下に出す「シミュレーション」ボタンと、配分を決める所
- render：保存したシミュレーションの成績ページ
答え合わせ・ユーザー選び・一覧は収支ページ（ledger_page.py）のものを使う。"""
from __future__ import annotations

import datetime as dt
import logging
import time

import numpy as np
import streamlit as st

import ledger_page as LP
from boatrace_ai import ledger as L
from boatrace_ai import results_boaters as RBS
from boatrace_ai import simulation as S
from boatrace_ai.boat_colors import combo_html

SET_NAMES = {"ai": "AIのおすすめ", "honmei": "本命", "chuana": "中穴", "manshu": "万舟"}
ONE = ("id",)            # 的中率の数え方：同じレースでも、保存した1件ごとに数える
BUDGET = 10000
LIVE_FROM = 8 * 60       # 締切から何秒たったら boaters に結果を見に行くか（払戻は約10分後に載る）
LIVE_EVERY = 2 * 60      # 同じレースを見に行く間隔（締切から1時間まで）
LIVE_LATER = 30 * 60     # それより後の間隔
LIVE_MAX = 5             # 1回に見るレースの数（2秒以上あけて1つずつ行くので、待たせすぎないため）

log = logging.getLogger("boatrace_ai.sim_page")


@st.cache_data(ttl=600, max_entries=10, show_spinner=False)
def _closed(date: str) -> dict:
    """(場, R) → 締切の時刻（秒）。"""
    j = LP.N.open_api_json("programs", date)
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


def _live_update(store, records: list[dict], now: float) -> bool:
    """締切を過ぎた結果待ち・速報の記録に、boaters の結果を付ける。変わったら True。昨日より前は Open API に任せる。"""
    first = (LP._today() - dt.timedelta(days=1)).isoformat()
    races: dict[tuple, list[dict]] = {}
    for r in records:
        if L.waiting(r) and first <= r["date"] <= LP._today().isoformat():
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
            res = L.live_result(live, r, LP._today())
            if res and res != r.get("result"):
                r["result"], changed = res, True
                if store is not None:
                    L.save(store, r, L.SIMS)
    return changed


@st.fragment(run_every=60)
def _watch(store, records: list[dict]) -> None:
    """開いている間、1分ごとに結果待ちのレースを見る。結果が付いたらページ全体を出し直す。"""
    try:
        changed = _live_update(store, records, time.time())
    except Exception as e:  # noqa: BLE001
        st.caption(f"結果を保存できませんでした。1分後にやり直します。（{type(e).__name__}）")
        return
    if changed:
        st.rerun()
    st.markdown("<div class='small'>結果待ちのレースは、締切の約10分後から自動で確かめます（このページを開いている間）。</div>", unsafe_allow_html=True)


def _toggle(k: str) -> None:
    st.session_state[k] = not st.session_state.get(k, False)
    st.session_state.pop("sm_msg", None)


def _amounts(race, s, rows) -> tuple[str, list[int]]:
    """今の入力欄の値から、配分のしかたと目ごとの金額。"""
    ss, at = st.session_state, f"{race}_{s.key}"
    method = ss[f"sm_w_{at}"]
    if method == S.MANUAL:
        return method, [int(ss.get(f"sm_a_{at}_{c}", S.UNIT) or 0) for c in rows.combo]
    low = len(rows) * S.UNIT
    return method, S.allocate(method, rows.p, rows.odds, ss.get(f"sm_y_{at}_{low}", max(BUDGET, low)) or 0)


def _on_save(store, race, s, rows, k) -> None:
    ss = st.session_state
    try:
        method, amounts = _amounts(race, s, rows)       # 金額を入れてすぐ押しても、押した時の値で保存する
        user = ss.get(f"sm_u_{race}_{s.key}", L.NO_USER)
        rec = S.new_sim(race, SET_NAMES[s.key], method, rows, amounts, user)
        if store is not None:
            L.save(store, rec, L.SIMS)
        ss.setdefault("sm_records", []).append(rec)
        ss[k] = False                                   # 閉じて、2回押して2件になるのを防ぐ
        ss.sm_msg = (k, "ok", f"{len(rec['lines'])}点・{sum(x['amount'] for x in rec['lines']):,}円で保存しました。"
                              "結果は「シミュレーション」ページで見られます。")
    except Exception as e:  # noqa: BLE001
        ss.sm_msg = (k, *LP._failed("保存", e))


def panel(store, race: tuple[str, int, int], s) -> None:
    """s：recommend.BetSet。"""
    ss = st.session_state
    k = f"sm_open_{race}_{s.key}"
    st.button("閉じる" if ss.get(k) else "🧮 シミュレーション", key=f"sm_b_{race}_{s.key}", on_click=_toggle, args=(k,), width="stretch")
    if ss.get("sm_msg") and ss.sm_msg[0] == k:
        (st.error if ss.sm_msg[1] == "error" else st.success)(ss.sm_msg[2])
    if not ss.get(k):
        return
    if store is None:
        st.error("保存先（Firebase）がまだ設定されていません。保存しても、アプリを閉じると消えます。")
    try:
        LP._records(store, L.SIMS)
    except Exception as e:  # noqa: BLE001
        st.error(f"保存先につながりません。時間をおいて試してください。（{type(e).__name__}）")
        return
    rows = s.rows.sort_values("combo")
    has_odds = bool((rows.odds > 0).all())
    if ss.lg_users:
        names = {u["id"]: u["name"] for u in ss.lg_users}
        ids = list(names)
        q = st.query_params.get("user")
        st.selectbox("誰のシミュレーション？", ids, index=ids.index(q) if q in ids else 0, format_func=names.get,
                     key=f"sm_u_{race}_{s.key}", filter_mode=None)
    method = st.selectbox("資金の配分", S.METHODS if has_odds else S.METHODS[1:], key=f"sm_w_{race}_{s.key}", filter_mode=None)
    low = len(rows) * S.UNIT
    if method == S.MANUAL:
        st.caption("目ごとに金額を入れてください（100円単位。0円の目は買いません）。")
        for i, c in enumerate(rows.combo):
            if i % 2 == 0:
                cols = st.columns(2)                    # 1段ずつ作る（スマホで縦に並んでも買い目の順のまま）
            cols[i % 2].number_input(c, min_value=0, step=S.UNIT, value=S.UNIT, key=f"sm_a_{race}_{s.key}_{c}")
    else:
        st.number_input(f"使う金額（円・{len(rows)}点なので{low:,}円以上）", min_value=low, step=S.UNIT, value=max(BUDGET, low),
                        key=f"sm_y_{race}_{s.key}_{low}")
    try:
        _, amounts = _amounts(race, s, rows)
    except ValueError as e:
        st.error(str(e))
        return
    total = sum(amounts)
    trs = ""
    for r, a in zip(rows.itertuples(), amounts):
        back = a * r.odds
        trs += (f"<tr><td>{combo_html(r.combo)}</td><td class='num'>{a:,}円</td>"
                + (f"<td class='num'>{back:,.0f}円</td><td class='num'>{LP._signed(int(round(back)) - total)}</td></tr>" if r.odds > 0 and a
                   else "<td class='num'>−</td><td class='num'>−</td></tr>"))
    st.markdown(f"<table class='t'><tr><th>買い目</th><th class='num'>金額</th><th class='num'>当たると</th><th class='num'>収支</th></tr>{trs}</table>"
                f"<div><b>合計 {total:,}円</b></div><div class='small'>「当たると」は今のオッズでの目安です。保存した後の計算には、確定した払戻を使います。</div>",
                unsafe_allow_html=True)
    st.button("この配分で保存", type="primary", key=f"sm_s_{race}_{s.key}", on_click=_on_save, width="stretch",
              args=(store, race, s, rows, k))


def render(store) -> None:
    st.markdown("#### シミュレーション")
    st.markdown("<div class='small'>「予想」で買い目を出し、買い目の下の「🧮 シミュレーション」を押すと、ここに記録がたまります。実際の購入（収支ページ）とは別に計算します。</div>",
                unsafe_allow_html=True)
    if store is None:
        st.error("保存先（Firebase）がまだ設定されていません。保存したシミュレーションは、アプリを閉じると消えます。")
    try:
        records = LP._records(store, L.SIMS)
    except Exception as e:  # noqa: BLE001
        st.error(f"保存したシミュレーションを読み込めませんでした。時間をおいて開き直してください。（{type(e).__name__}）")
        return
    user = LP._pick_user(store, records, "誰のシミュレーション？")
    if "lg_msg" in st.session_state:
        kind, text = st.session_state.pop("lg_msg")
        (st.error if kind == "error" else st.success)(text)
    records = LP._of_user(records, user) if user else []
    if not records:
        st.markdown("<div class='small'>シミュレーションはまだありません。</div>", unsafe_allow_html=True)
        return
    try:
        LP._attach_results(store, records, L.SIMS)
    except Exception as e:  # noqa: BLE001
        st.warning(f"結果は計算できましたが、保存できませんでした。次に開いた時にやり直します。（{type(e).__name__}）")
    today_wait = [r for r in records if L.waiting(r) and r["date"] >= (LP._today() - dt.timedelta(days=1)).isoformat()]
    if today_wait:
        _watch(store, today_wait)
    if any(r.get("result") and L.waiting(r) for r in records):
        st.markdown("<div class='small'>（速報）…払戻が出たばかりのレースです。フライングや欠場の返還は、着順が出てから直します。</div>",
                    unsafe_allow_html=True)
    d = L.table(records, ("set_name", "method"))
    d["count"] = d.points.astype(str) + "点"
    c1, c2 = st.columns(2)
    m = c1.selectbox("期間", ["全期間"] + sorted(d.month.unique(), reverse=True), key="sm_f_month", filter_mode=None)
    t = c2.selectbox("買い目の種類", ["全部"] + [x for x in SET_NAMES.values() if x in set(d.set_name)], key="sm_f_set", filter_mode=None)
    d = d[np.logical_and((m == "全期間") | (d.month == m), (t == "全部") | (d.set_name == t))]
    if d.empty:
        st.markdown("<div class='small'>この条件のシミュレーションはありません。</div>", unsafe_allow_html=True)
        return
    LP._summary(d, ONE, "件")
    if L.summarize(d, ONE)["races"]:
        groups = (("set_name", "種類"), ("count", "点数"), ("method", "配分"), ("month", "月"), ("place", "場"))
        for tab, (col, label) in zip(st.tabs([f"{x}ごと" for _, x in groups]), groups):
            tab.markdown(LP._group_table(d, col, label, ONE, "件数"), unsafe_allow_html=True)
    st.markdown("##### 記録")
    st.button("最新の結果を確認", on_click=LP._on_refresh, width="stretch")
    LP._list(store, d, records, L.SIMS)
