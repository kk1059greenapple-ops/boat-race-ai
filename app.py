"""ボートレース予想AI（新版）の画面。ログイン機能はなし（README の共有設定を参照）。"""
from __future__ import annotations

import datetime as dt
import html
import os

import numpy as np
import pandas as pd
import streamlit as st

from boatrace_ai import fetch, predict as P, recommend as RC
from boatrace_ai.boat_colors import badge, combo_html
from boatrace_ai import manshu_odds as MO
from boatrace_ai import notify_backup as NB
from boatrace_ai.codes import STADIUMS, WIND_DIRECTION
from boatrace_ai.race_state import RaceState
from boatrace_ai.storage import FirebaseStore

st.set_page_config(page_title="ボートレース予想AI", page_icon="🚤", layout="centered")
JST = dt.timezone(dt.timedelta(hours=9))

st.markdown("""
<style>
.block-container {padding-top: 1.2rem; padding-left: 0.8rem; padding-right: 0.8rem; max-width: 720px;}
.stButton>button {width: 100%; min-height: 3.2rem; font-size: 1.05rem; font-weight: 700;}
.card {border: 1px solid #ddd; border-radius: 10px; padding: 0.7rem 0.9rem; margin: 0.4rem 0;}
.big {font-size: 1.6rem; font-weight: 800;}
.label {color: #666; font-size: 0.85rem;}
.badge {display:inline-block; padding: 0.1rem 0.55rem; border-radius: 999px; font-weight:700; font-size:0.9rem; margin-left:0.3rem;}
.warn {background:#fff4e5; color:#3b2a00; border-left: 5px solid #f59e0b; padding: 0.5rem 0.8rem; border-radius: 6px; margin: 0.4rem 0;}
table.t {width:100%; border-collapse: collapse; font-size: 0.95rem;}
table.t th {text-align:left; color:#666; font-weight:600; border-bottom:1px solid #ddd; padding:0.25rem 0.2rem;}
table.t td {border-bottom:1px solid #eee; padding:0.3rem 0.2rem;}
td.num, th.num {text-align:right;}
.good {color:#0a7d32; font-weight:700;}
.small {font-size: 0.8rem; color:#777;}
</style>
""", unsafe_allow_html=True)

TIER_COLOR = {"鉄板": "#1d4ed8", "堅め": "#3b82f6", "普通": "#6b7280", "荒れ気味": "#f97316", "大荒れ": "#dc2626"}
SET_LABEL = {"ai": "AIのおすすめ", "honmei": "本命モード（40倍未満）", "chuana": "中穴モード（30倍以上）", "manshu": "万舟モード（100倍以上）"}


# ------------------------------------------------------------------ 共有のもの
@st.cache_resource
def _assets(version: tuple):
    return P.load_assets()


def assets():
    """モデル・過去成績のファイルが毎晩・毎月の処理で更新されたら読み直す。"""
    files = ["phase3_model.pkl", "history_snapshot.pkl", "stadium_ex_mean.json"]
    extra = [os.path.join(P.ROOT, "config", "settings.json"), os.path.join(P.MODELS, "original_adjust.json"),
             os.path.join(P.MODELS, "stadium_adjust.json")]
    return _assets(tuple(os.path.getmtime(os.path.join(P.MODELS, f)) for f in files)
                   + tuple(os.path.getmtime(f) if os.path.exists(f) else 0 for f in extra))


@st.cache_resource
def _manshu_odds_model(version: float):
    return MO.load()


def manshu_odds_model():
    """万舟確率特化（オッズ込み）のモデル。ファイルが更新されたら読み直す。"""
    return _manshu_odds_model(os.path.getmtime(MO.PATH) if os.path.exists(MO.PATH) else 0)


def manshu_with_odds(pred, odds: dict):
    """万舟確率特化（オッズ込み）、当てはまった条件（A・B）、材料。オッズが無い・モデルが無い時は (None, [], None)。"""
    if not odds:
        return None, [], None
    c = pred.combos
    w = (rd.exhibition.weather if rd.exhibition else {}) or {}
    f = MO.race_features(c.b1.values, c.p.values, c.combo.map(odds).astype(float).values, pred.manshu, stadium, race_no,
                         rd.program.grade if rd.program else None, w.get("pv_wind"), w.get("pv_wave"))
    mo = MO.predict(manshu_odds_model(), f)
    if mo is None:
        return None, [], None
    f["mo"] = mo
    return mo, MO.matched_conditions(f), f


@st.cache_resource
def program_cache() -> dict:
    return {}


def firebase():
    try:
        fb = st.secrets["firebase"]
        if "<" in fb["url"] or "<" in fb["secret"]:   # 見本のまま（未設定）なら保存しない
            return None
        return FirebaseStore(fb["url"], fb["secret"])
    except Exception:  # noqa: BLE001  secrets が無い時は保存しない
        return None


def discord_url() -> str | None:
    try:
        return st.secrets["discord"]["webhook_url"]
    except Exception:  # noqa: BLE001
        return None


NB.start(firebase(), discord_url())        # Mac が止まっている時だけ、代わりに通知の見回りをする

if "rs" not in st.session_state:
    st.session_state.rs = RaceState(program_cache(), firebase())
    st.session_state.results = {}   # key -> {"pred":..., "calc_odds":...}
    st.session_state.edited = set()
rs: RaceState = st.session_state.rs


def pct(x, d=1):
    return "−" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.{d}f}%"


def odds_txt(x):
    return "−" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:,.1f}倍"


# ------------------------------------------------------------------ 1. レースを選ぶ
st.markdown("### 🚤 ボートレース予想AI")
page = st.radio("ページ", ["予想", "成績", "収支", "シミュレーション"], horizontal=True, label_visibility="collapsed")
if page == "成績":
    import perf_page
    st.markdown(f"<div class='small'>{html.escape(NB.status_text())}</div>", unsafe_allow_html=True)
    perf_page.render()
    st.stop()
if page == "収支":
    import ledger_page
    ledger_page.render(firebase())
    st.stop()
if page == "シミュレーション":
    import sim_page
    sim_page.render(firebase())
    st.stop()
c1, c2 = st.columns([1, 1])
date = c1.date_input("日付", value=dt.datetime.now(JST).date())
race_no = c2.selectbox("レース", list(range(1, 13)), format_func=lambda r: f"{r}R", filter_mode=None)
stadium = st.selectbox("場", list(STADIUMS), format_func=lambda s: f"{s:02d} {STADIUMS[s][0]}", filter_mode=None)
key = (date.isoformat(), stadium, race_no)
rd = rs.get(*key)
n_boats = len([r for r in rd.program.racers if not r.get("absent")]) if rd.program else 6
boats = [r["boat"] for r in rd.program.racers if not r.get("absent")] if rd.program else list(range(1, 7))


def waku(bs) -> dict:
    """枠なり。欠場がいる時は内から詰める（5艇なら1〜5コース）。"""
    return {b: i + 1 for i, b in enumerate(bs)}


def ckey(b):
    return f"course_{key}_{b}"


def set_entry(entry: dict):
    for b, c in entry.items():
        st.session_state[ckey(b)] = c


def current_entry() -> dict:
    return {b: st.session_state.get(ckey(b), c) for b, c in waku(boats).items()}


def guarded(fn):
    try:
        return fn()
    except FileNotFoundError:
        st.session_state.msg = ("error", "このレースのページが見つかりませんでした（開催がない日・場の可能性があります）。")
    except fetch.FetchStopped as e:
        st.session_state.msg = ("error", f"サイトの読み込みでエラーが続いたため止めました。時間をおいて試してください。（{e}）")
    except Exception as e:  # noqa: BLE001
        st.session_state.msg = ("error", f"データの取得または計算でエラーが起きました：{e}")
    return None


def apply_exhibition_entry(r):
    """展示を取った時、進入コースを自分で変えていなければ、展示の進入にそろえる。"""
    if r.program and key not in st.session_state.edited:
        set_entry(P.default_entry(r.program, r.exhibition))


def on_search():
    def run():
        r = rs.search(*key)
        if r.program is None:
            st.session_state.msg = ("error", "この日・この場・このレースの開催が見つかりませんでした。")
            return
        apply_exhibition_entry(r)
        bs = [x["boat"] for x in r.program.racers if not x.get("absent")]
        entry = {b: st.session_state.get(ckey(b), c) for b, c in waku(bs).items()}
        if sorted(entry.values()) != list(range(1, len(entry) + 1)) and key not in st.session_state.edited:
            entry = P.default_entry(r.program, r.exhibition)   # 欠場が分かって艇数が変わった時など
            set_entry(entry)
        if sorted(entry.values()) != list(range(1, len(entry) + 1)):
            st.session_state.msg = ("error", "進入コースが重なっています。1艇ずつ違うコースにしてください。")
            return
        pred = P.predict(assets(), r.program, r.exhibition, entry)
        st.session_state.results[key] = {"pred": pred, "calc_odds": dict(r.odds)}
        st.session_state.msg = ("ok", "買い目を計算しました。")
    guarded(run)


def on_update_exhibition():
    def run():
        r = rs.update_exhibition(*key)
        if r.program is None:
            st.session_state.msg = ("error", "開催が見つかりませんでした。")
            return
        apply_exhibition_entry(r)
        st.session_state.msg = ("ok", "展示は確定中のため取りに行きませんでした。" if r.confirmed else "展示を更新しました（買い目は「買い目を検索」で計算し直します）。")
    guarded(run)


def on_update_odds():
    def run():
        rs.update_odds(*key)
        st.session_state.msg = ("ok", "オッズを更新しました（買い目は「買い目を検索」を押すまで変わりません）。")
    guarded(run)


def on_confirm():
    def run():
        rs.confirm(*key)
        st.session_state.msg = ("ok", "展示を確定しました。" + ("（Firebase に保存）" if rs.store else "（保存先の設定が無いため、この画面の中だけで確定）"))
    guarded(run)


def on_unconfirm():
    guarded(lambda: rs.unconfirm(*key))
    st.session_state.msg = ("ok", "確定を解除しました。")


def on_reset_entry():
    set_entry(waku(boats))
    st.session_state.edited.add(key)


def on_course_change():
    st.session_state.edited.add(key)


# ------------------------------------------------------------------ 2. 進入コース
with st.expander("進入コース（初期値は展示の進入）", expanded=False):
    st.caption("コースを変えて「買い目を検索」を押すと、その選手のそのコースの成績で計算し直します。")
    names = {r["boat"]: r["racer_name"] for r in rd.program.racers} if rd.program else {}
    for i, b in enumerate(boats):
        if i % 2 == 0:
            cols = st.columns(2)
        if st.session_state.get(ckey(b)) not in range(1, n_boats + 1):
            st.session_state[ckey(b)] = waku(boats)[b]
        cols[i % 2].selectbox(f"{b}号艇 {names.get(b, '')}", list(range(1, n_boats + 1)), key=ckey(b),
                              format_func=lambda c: f"{c}コース", on_change=on_course_change, filter_mode=None)
    st.button("枠なりに戻す", on_click=on_reset_entry, width="stretch")

# ------------------------------------------------------------------ 3. ボタン
st.button("🔍 買い目を検索", on_click=on_search, type="primary", width="stretch")
b1, b2 = st.columns(2)
b1.button("展示を更新", on_click=on_update_exhibition, width="stretch")
b2.button("オッズを更新", on_click=on_update_odds, width="stretch")
if rd.confirmed:
    st.button("確定を解除", on_click=on_unconfirm, width="stretch")
else:
    st.button("展示を確定", on_click=on_confirm, disabled=rd.exhibition is None, width="stretch")

state = "確定済み 🔒" if rd.confirmed else ("取得済み（未確定）" if rd.exhibition else "まだ取得していません")
odds_at = dt.datetime.fromtimestamp(rd.odds_at, JST).strftime("%H:%M:%S") if rd.odds_at else "−"
st.markdown(f"<div class='small'>展示：{state}　／　オッズ：{odds_at} 取得</div>", unsafe_allow_html=True)
if "msg" in st.session_state:
    kind, text = st.session_state.pop("msg")
    (st.error if kind == "error" else st.success)(text)

with st.expander("取得の記録", expanded=False):
    st.write(rd.log or "まだありません")

res = st.session_state.results.get(key)

# ------------------------------------------------------------------ 4. 予想の表示
if res:
    pred: P.Prediction = res["pred"]
    calc_odds = res["calc_odds"]
    latest = rd.odds or calc_odds
    d = RC.with_odds(pred.combos, latest)
    if pred.entry != current_entry():
        st.markdown("<div class='warn'>進入コースが変わっています。「買い目を検索」を押すと、新しいコースで計算し直します。</div>", unsafe_allow_html=True)
    if latest is not calc_odds and latest != calc_odds:
        st.markdown("<div class='small'>※ オッズは最新の値を表示しています。どの目を選ぶかは「買い目を検索」した時のオッズで決めています。</div>", unsafe_allow_html=True)

    # 4-1. 3つの数字（狙い目度は保留中のため出さない）
    win1 = float(pred.win.get(1, 0.0))
    color = TIER_COLOR.get(pred.manshu_tier, "#6b7280")
    st.markdown(f"""
<div class='card'>
  <div class='label'>1号艇が逃げる確率（参考）<span class='small'>…1号艇が1着になる確率</span></div>
  <div class='big'>{pct(win1)}</div>
</div>
<div class='card'>
  <div class='label'>万舟確率 <span class='small'>…3連単の払戻が1万円以上になる確率（オッズは使わずAIの予想から計算）</span></div>
  <div class='big'>{pct(pred.manshu)}<span class='badge' style='background:{color};color:white'>{pred.manshu_tier}</span></div>
</div>
""", unsafe_allow_html=True)
    mo, conds, mf = manshu_with_odds(pred, latest)
    if mo is not None and conds:
        # 条件A・Bに当てはまる時は、過去にその条件のレースで実際に万舟が出た割合を出す（2026-12-07 持ち主の指示）
        top = max(conds, key=lambda k: MO.CONDITION_STATS[k]["manshu_rate"])
        lines = "".join(
            f"<div style='margin-top:6px'>🎯 <b>条件{k}に当てはまります</b></div>"
            f"<div class='small'>条件{k}は、次の3つが全部そろったレースです。</div>"
            "<ul class='small' style='margin:2px 0 2px 1.2em; padding:0'>"
            + "".join(f"<li>✅ {html.escape(t)}</li>" for t in MO.describe_condition(k, mf))
            + "</ul>"
            f"<div class='small'>過去にこの条件のレースで万舟が出た割合 {pct(MO.CONDITION_STATS[k]['manshu_rate'])}"
            f"（2026年・{MO.CONDITION_STATS[k]['races']}レース）</div>" for k in conds)
        st.markdown(f"""
<div class='card'>
  <div class='label'>万舟確率（特化・オッズ込み） <span class='small'>…条件{top}に当てはまったレースの、過去の実際の万舟率。
  買い目・5段階の表示には使っていません。締切までにオッズが動くと変わります</span></div>
  <div class='big'>{pct(MO.CONDITION_STATS[top]["manshu_rate"])}</div>
  {lines}
  <div class='small'>AIの予想とオッズから計算した確率は {pct(mo)}</div>
</div>
""", unsafe_allow_html=True)
    elif mo is not None:
        st.markdown(f"""
<div class='card'>
  <div class='label'>万舟確率（特化・オッズ込み） <span class='small'>…AIの予想と今のオッズの両方から計算した参考の数字。
  買い目・5段階の表示には使っていません。締切までにオッズが動くと変わります</span></div>
  <div class='big'>{pct(mo)}</div>
  <div class='small'>条件A・Bには当てはまりません</div>
</div>
""", unsafe_allow_html=True)
    st.markdown("<div class='small'>" + ("✅ オリジナル展示（1周・回り足・直線など）を確率に反映しています（途中経過版）"
                if getattr(pred, "original_used", False) else "オリジナル展示が無いので、反映していません")
                + "</div>", unsafe_allow_html=True)
    if getattr(pred, "stadium_adjust", 0.0):
        st.markdown("<div class='small'>✅ この場は1号艇の1着率が実際とずれやすいので、最近の結果に合わせて"
                    + ("下げて" if pred.stadium_adjust < 0 else "上げて") + "あります</div>", unsafe_allow_html=True)

    # 4-2. 本命
    fav = pred.favorite
    pop = RC.popular_favorite(latest)
    st.markdown(f"<div class='card'><div class='label'>本命（AIの1着確率が一番高い艇）</div>"
                f"<div class='big'>{fav}号艇 <span style='font-size:1rem'>1着確率 {pct(pred.win[fav])}</span></div></div>",
                unsafe_allow_html=True)
    if pop is not None and pop != fav:
        st.markdown(f"<div class='warn'>⚠️ AIと人気がズレています（人気の1番は {pop}号艇）</div>", unsafe_allow_html=True)

    # 4-3. 何点まで出すか
    st.markdown("#### 買い目")
    has_odds = bool(latest)
    if not has_odds:
        st.markdown("<div class='warn'>オッズがまだ出ていません（発売前など）。AIのおすすめを「点数」で出しています（実際のオッズ・合成オッズは空欄）。"
                    "合成オッズのラインと、オッズで分ける本命・中穴・万舟モードは、オッズが出てから「オッズを更新」か「買い目を検索」を押してください。</div>",
                    unsafe_allow_html=True)
    if has_odds:
        mode = st.radio("何点まで出すか", ["合成オッズのライン", "点数"], horizontal=True, key=f"mode_{key}")
    else:   # オッズが無いとラインは計算できないので、点数で出す
        mode = st.radio("何点まで出すか", ["合成オッズのライン", "点数"], index=1, horizontal=True, disabled=True,
                        key=f"mode_noodds_{key}")
    if mode == "点数":
        n = st.selectbox("点数", RC.COUNTS, index=1, format_func=lambda x: f"{x}点", key=f"count_{key}", filter_mode=None)
        sets = RC.make_sets(d, "count", n, member_odds=calc_odds)
        tab = RC.count_table(d)
        rows = "".join(f"<tr><td>{int(r['点数'])}点</td><td class='num'>{pct(r['当たる確率'])}</td><td class='num'>{odds_txt(r['合成オッズ'])}</td></tr>"
                       for _, r in tab.iterrows())
        st.markdown(f"<div class='label'>点数ごとの当たる確率と合成オッズ（AIのおすすめ）</div>"
                    f"<table class='t'><tr><th>点数</th><th class='num'>当たる確率</th><th class='num'>合成オッズ</th></tr>{rows}</table>",
                    unsafe_allow_html=True)
    else:
        line = st.selectbox("合成オッズのライン", RC.LINES, index=1, format_func=lambda x: f"{x}倍", key=f"line_{key}", filter_mode=None)
        sets = RC.make_sets(d, "line", line, member_odds=calc_odds)
    st.markdown("<div class='small'>確率…AIの当たる確率（答え合わせで補正済み）。適正…適正オッズ＝1 ÷ 確率（損も得もしない境目）。実際…実際のオッズ。"
                "合成オッズ…買い目全体を1つの賭けと見た時のオッズ（1 ÷ Σ 1/各目のオッズ）。"
                "中穴モード…30倍以上の目（100倍以上も含む）から確率の高い順。"
                "</div>", unsafe_allow_html=True)

    # 4-4. おすすめマークとブレーキ
    mark = RC.recommend_mark(sets[0], member_odds=calc_odds)
    if RC.brake(mark, float(pred.win[fav]), assets().settings["brake_favorite_win_prob"]):
        st.markdown(f"<div class='warn'>🛑 本命の{fav}号艇の1着確率が {pct(pred.win[fav])} と高い堅いレースです。今回は無理しない方がいいかも。</div>",
                    unsafe_allow_html=True)

    def set_html(s: RC.BetSet) -> str:
        if not has_odds and (s.skipped or s.key != "ai"):
            return "<div class='card'>オッズがまだ無いので出せません</div>"
        if s.skipped:
            return "<div class='card'>見送り（1点目だけで合成オッズがラインを下回ります）</div>"
        if s.rows.empty:
            return "<div class='card'>条件に合う目がありません</div>"
        trs = []
        for _, r in s.rows.sort_values("combo").iterrows():   # 選ぶのは確率の高い順、並べるのは数字順（1-2-3, 1-2-4 …）
            fair = r.fair
            fair_txt = f"{fair:,.1f}倍" + ("<span class='small'>（目安）</span>" if r.p < RC.SMALL_PROB else "")
            good = (not np.isnan(r.odds)) and r.odds > fair
            o = odds_txt(r.odds) + (" <span class='good'>お得</span>" if good else "")
            trs.append(f"<tr><td>{combo_html(r.combo)}</td><td class='num'>{pct(r.p)}</td><td class='num'>{fair_txt}</td><td class='num'>{o}</td></tr>")
        head = (f"<div class='small'>{len(s.rows)}点　合計の当たる確率 <b>{pct(s.total_p)}</b>　合成オッズ <b>{odds_txt(s.syn_odds)}</b>"
                f"　セットの適正オッズ <b>{odds_txt(s.fair)}</b></div>")
        return head + ("<table class='t'><tr><th>買い目</th><th class='num'>確率</th><th class='num'>適正</th>"
                       "<th class='num'>実際</th></tr>" + "".join(trs) + "</table>")

    for s in sets:
        title = SET_LABEL[s.key] + (" ⭐おすすめ" if s.key == mark else "")
        with st.expander(title, expanded=(s.key == "ai")):
            st.markdown(set_html(s), unsafe_allow_html=True)
            if not s.skipped and len(s.rows) and (has_odds or s.key == "ai"):
                import sim_page
                sim_page.panel(firebase(), key, s)
    if any(r.p < RC.SMALL_PROB for s in sets for _, r in s.rows.iterrows()):
        st.markdown("<div class='small'>（目安）…確率がとても小さい目は、少しのズレで適正オッズが大きく変わります。</div>", unsafe_allow_html=True)

# ------------------------------------------------------------------ 4-5. 各艇の1着率・3連対率（AI）
if res:
    bp = RC.boat_probs(res["pred"].combos)
    nm_of = {r["boat"]: (r["racer_name"], r.get("class_raw")) for r in rd.program.racers} if rd.program else {}
    rk_w = bp.win.rank(ascending=False, method="min").astype(int).tolist()
    rk_t = bp.top3.rank(ascending=False, method="min").astype(int).tolist()
    trs = "".join(
        f"<tr><td>{badge(r.boat)} {html.escape(nm_of.get(r.boat, ('', ''))[0] or '')}"
        f"<span class='small'> {nm_of.get(r.boat, ('', ''))[1] or ''}</span></td>"
        f"<td class='num'>{pct(r.win)}<span class='small'>({rk_w[i]})</span></td>"
        f"<td class='num'>{pct(r.top3)}<span class='small'>({rk_t[i]})</span></td></tr>"
        for i, r in enumerate(bp.itertuples()))
    st.markdown("#### 各艇の1着率・3連対率")
    st.markdown("<table class='t'><tr><th>艇・選手</th><th class='num'>1着率</th><th class='num'>3連対率</th></tr>" + trs + "</table>"
                "<div class='small'>AIの予想（オッズは使っていない）から出した、このレースで1着になる確率と3着以内に入る確率。（ ）内は順位。</div>",
                unsafe_allow_html=True)

# ------------------------------------------------------------------ 5. 気象と展示
if rd.exhibition:
    ex = rd.exhibition
    show_tables = ex.has_exhibition
    w = ex.weather
    st.markdown("#### 気象と展示")
    wd = WIND_DIRECTION.get(w.get("pv_wind_dir"), "−")

    def u(v, unit):
        return "−" if v is None else f"{v}{unit}"
    if not ex.has_exhibition:
        st.info("展示はまだ発表されていません（発表後に「展示を更新」か「買い目を検索」を押してください）。")
    st.markdown(
        f"<div class='card small'>天候 {w.get('weather_raw') or '−'}　風 {wd} {u(w.get('pv_wind'), 'm')}　波 {u(w.get('pv_wave'), 'cm')}　"
        f"気温 {u(w.get('pv_temp'), '℃')}　水温 {u(w.get('pv_water_temp'), '℃')}" + ("　安定板使用" if w.get("anteiban") else "") + "</div>",
        unsafe_allow_html=True)
    if not show_tables:
        st.stop()

    def ranks(vals, key_fn=lambda v: v):
        """値がある艇どうしだけで順位をつける（無い艇は順位なし）。"""
        have = [(i, key_fn(v)) for i, v in enumerate(vals) if v is not None]
        out = [None] * len(vals)
        for i, v in have:
            out[i] = 1 + sum(1 for _, u in have if u < v)
        return out

    bs = ex.boats if show_tables else []
    names = {r["boat"]: (r["racer_name"], r.get("class_raw")) for r in rd.program.racers} if rd.program else {}

    def cell(v, rk, fmt="{:.2f}"):
        if v is None:
            return "−"
        return fmt.format(v) + (f"<span class='small'>({rk})</span>" if rk else "")

    ext = [b.get("ex_time") for b in bs]
    stv = [b.get("ex_st") for b in bs]
    rt, rst = ranks(ext), ranks(stv, key_fn=abs)
    trs = []
    for i, b in enumerate(bs):
        nm, cl = names.get(b["boat"], ("", ""))
        stx = "−" if stv[i] is None else (("F" if stv[i] < 0 else "") + f"{abs(stv[i]):.2f}".lstrip("0") + (f"<span class='small'>({rst[i]})</span>" if rst[i] else ""))
        trs.append(f"<tr><td>{b['boat']} {html.escape(nm or '')}<span class='small'> {cl or ''}</span></td>"
                   f"<td class='num'>{b.get('ex_course') or '−'}</td><td class='num'>{cell(ext[i], rt[i])}</td>"
                   f"<td class='num'>{stx}</td><td class='num'>{'−' if b.get('tilt') is None else b['tilt']}</td></tr>")
    st.markdown("<table class='t'><tr><th>艇・選手</th><th class='num'>進入</th><th class='num'>展示</th>"
                "<th class='num'>ST</th><th class='num'>チルト</th></tr>" + "".join(trs) + "</table>"
                "<div class='small'>進入…展示の進入コース、展示…展示タイム、ST…スタート展示（F はフライング）。（ ）内は6艇中の順位。</div>", unsafe_allow_html=True)

    # オリジナル展示（欠けは「−」、半周ははっきり書く）
    lap_key = "ot_hanshu" if any(b.get("ot_hanshu") is not None for b in bs) and not any(b.get("ot_isshu") is not None for b in bs) else "ot_isshu"
    lap_label = "半周" if lap_key == "ot_hanshu" else "1周"
    items = [(lap_key, lap_label), ("ot_mawariashi", "回り足"), ("ot_chokusen", "直線")]
    rks = {k: ranks([b.get(k) for b in bs]) for k, _ in items}
    trs = []
    for i, b in enumerate(bs):
        tds = "".join(f"<td class='num'>{cell(b.get(k), rks[k][i])}</td>" for k, _ in items)
        trs.append(f"<tr><td>{b['boat']}</td>{tds}</tr>")
    st.markdown(f"<div class='label' style='margin-top:0.6rem'>オリジナル展示：<b>{ex.original_status}</b>"
                + ("　<b style='color:#dc2626'>※半周タイム</b>" if lap_key == "ot_hanshu" else "") + "</div>"
                "<table class='t'><tr><th>艇</th>" + "".join(f"<th class='num'>{l}</th>" for _, l in items) + "</tr>" + "".join(trs) + "</table>"
                "<div class='small'>オリジナル展示は、他の艇より速いほど当たる確率を少し上げる形で予想に入れています（集まった約3か月分（2026-08-30〜12-06の99日）のデータで決めた途中経過版。1年分たまったら決め直します）。空の項目は「−」、値がある艇どうしで順位をつけています。</div>",
                unsafe_allow_html=True)

