"""成績ページ（指示書 第9章・第14章）。app.py から呼ぶ。"""
from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from boatrace_ai import performance as PF
from boatrace_ai.boat_colors import combo_html
from boatrace_ai.codes import STADIUMS
from boatrace_ai import recommend as RC
from boatrace_ai.nightly import MANSHU_MIN, MARK_BASES


@st.cache_resource(max_entries=1)       # コピーを作らず、古い版は捨てる（メモリ節約。中身は書き換えない）
def _bets(version: float) -> pd.DataFrame:
    return PF.load_bets()


RACE_ROWS_MAX = 300      # レースごとの表に出す上限（全期間だと5万行になり、アプリが落ちた。2026-12-09）
SHORT = {"AIのおすすめ 10点": "AI 10点", "AIのおすすめ 20点": "AI 20点", "AIのおすすめ 30点": "AI 30点",
         "本命モード 6点": "本命 6点", "中穴モード 20点": "中穴 20点", "万舟モード 10点": "万舟 10点", "万舟モード 20点": "万舟 20点",
         "万舟モード 30点": "万舟 30点", "万舟モード 40点": "万舟 40点",
         "AIのおすすめ 合成2倍": "AI 合成2倍", "AIのおすすめ 合成3倍": "AI 合成3倍",
         "万舟モード 条件A 10点": "万舟A 10点", "万舟モード 条件A 20点": "万舟A 20点", "万舟モード 条件A 30点": "万舟A 30点",
         "万舟モード 条件B 10点": "万舟B 10点", "万舟モード 条件B 20点": "万舟B 20点", "万舟モード 条件B 30点": "万舟B 30点"}
# 買い方ごとの「どのレースで買うか・どの目を買うか」（2026-12-09 持ち主の指示：条件を表示する）
_LO = {k: (lo, hi) for k, _, lo, hi in RC.SETS}
_MAN = f"{MANSHU_MIN:.0%}"
RULES = [
    ("AI 10・20・30点", "全レース", "AIの確率が高い順に10・20・30点（オッズの区切りなし）"),
    ("本命 6点", "全レース", f"{_LO['honmei'][1]:g}倍未満の目から、確率が高い順に6点（{_LO['honmei'][1]:g}倍未満の目が6つ無いレースは少なくなる）"),
    ("中穴 20点", "全レース", f"{_LO['chuana'][0]:g}倍以上の目（上限なし）から、確率が高い順に20点"),
    ("万舟 10〜40点", f"万舟確率{_MAN}以上のレースだけ", f"{_LO['manshu'][0]:g}倍以上の目から、確率が高い順に10・20・30・40点"),
    ("万舟A 10〜30点", "万舟確率特化（オッズ込み）25%以上・1号艇の人気上の1着率40%未満・G3以上のレースだけ",
     f"{_LO['manshu'][0]:g}倍以上の目から、確率が高い順"),
    ("万舟B 10〜30点", "特化20%以上・AIの1着本命と人気の1着本命が違う・100倍以上の目をAIが人気ほど来ると見ていないレースだけ",
     f"{_LO['manshu'][0]:g}倍以上の目から、確率が高い順"),
    ("AI 合成2倍・3倍", "全レース（1点目から合成オッズが2倍・3倍を下回るレースは見送り）",
     "確率が高い順に足していき、次を足すと合成オッズが2倍・3倍を下回る所で止める"),
]
RULES_NOTE = ("どの買い方も、締切時点（確定）のオッズがある目から選びます。表の「レース」は、その買い方で1点以上買ったレースの数です。"
              "万舟A・Bは2026年の過去レースから探した候補で、これからの成績で確かめるためのもの（12-07分から記録）。")


def _rules_html() -> str:
    h = f'{TABLE}<tr><th>買い方</th><th>買うレース（条件）</th><th>買う目</th></tr>'
    for name, race, combos in RULES:
        h += (f"<tr><td>{html.escape(name)}</td><td style='white-space:normal'>{html.escape(race)}</td>"
              f"<td style='white-space:normal'>{html.escape(combos)}</td></tr>")
    return h + f'</table></div><div class="small">{html.escape(RULES_NOTE)}</div>'


WEEKDAY = "月火水木金土日"
TABLE = '<div style="overflow-x:auto"><table class="t" style="font-size:0.85rem; white-space:nowrap">'


def _yen(v) -> str:
    return f"{int(v):,}"


def _signed(v) -> str:
    v = int(v)
    cls = "good" if v > 0 else ""
    return f'<span class="{cls}">{"+" if v > 0 else ""}{v:,}</span>'


def _table(s: pd.DataFrame, first: str = "pattern", first_label: str = "パターン") -> str:
    if s.empty:
        return '<p class="small">該当するレースがありません。</p>'
    if len(rr) > RACE_ROWS_MAX:
        st.markdown(f'<p class="small">{len(rr):,}レースあるので、新しい{RACE_ROWS_MAX}レースだけ出しています。'
                    '日付・場で絞ると全部出ます。</p>', unsafe_allow_html=True)
        rr = rr.tail(RACE_ROWS_MAX)
    h = (f'{TABLE}<tr><th>{first_label}</th>'
         '<th class="num">レース</th><th class="num">的中率</th><th class="num">回収率</th>'
         '<th class="num">的中金額</th><th class="num">投資額</th><th class="num">収支</th></tr>')
    for _, r in s.iterrows():
        h += (f"<tr><td>{html.escape(SHORT.get(str(r[first]), str(r[first])))}</td><td class='num'>{int(r.races):,}</td>"
              f"<td class='num'>{100 * r.hit_rate:.1f}%</td><td class='num'>{100 * r.roi:.1f}%</td>"
              f"<td class='num'>{_yen(r.payout)}</td><td class='num'>{_yen(r.investment)}</td>"
              f"<td class='num'>{_signed(r.profit)}</td></tr>")
    return h + "</table></div>"


def render() -> None:
    st.markdown("#### 成績")
    st.markdown('<div class="small">1レース1万円を、どの目が当たっても払戻がほぼ同じになるよう100円単位で振り分けた場合の計算です。'
                '金額の単位は円。オッズは締切時点（確定）のオッズ、進入は展示の進入で予想しています。'
                '実際に買う時のオッズとは少しズレることがあります。F・L・欠場で返還された分は投資額に入れていません。</div>',
                unsafe_allow_html=True)
    d = _bets(PF.data_version())
    if d.empty:
        st.info("まだ記録がありません。毎晩の自動処理が答え合わせをすると、ここに出ます。")
        return

    unit = st.radio("期間", ["日別", "週", "月", "全期間"], horizontal=True, index=0)
    value = None
    if unit == "日別":
        days = sorted(d.race_date.dt.date.unique(), reverse=True)
        value = st.selectbox("日付", days, format_func=lambda x: f"{x:%Y-%m-%d}（{WEEKDAY[x.weekday()]}）")
    elif unit == "週":
        weeks = sorted((d.race_date - pd.to_timedelta(d.race_date.dt.weekday, unit="D")).dt.date.unique(), reverse=True)
        value = st.selectbox("週（月曜〜日曜）", weeks,
                             format_func=lambda x: f"{x:%Y-%m-%d} 〜 {(pd.Timestamp(x) + pd.Timedelta(days=6)):%m-%d}")
    elif unit == "月":
        value = st.selectbox("月", sorted(d.race_date.dt.strftime("%Y-%m").unique(), reverse=True))
    stadiums = sorted(d.stadium.unique())
    st_sel = st.selectbox("場", [0] + stadiums, format_func=lambda s: "全場" if s == 0 else f"{s:02d} {STADIUMS[s][0]}")
    key = {"日別": "day", "週": "week", "月": "month", "全期間": "all"}[unit]
    x = PF.filter_period(d, key, value, st_sel or None)
    n_races = x.drop_duplicates(["race_date", "stadium", "race_number"]).shape[0]
    st.markdown(f'<div class="label">対象のレース：{n_races:,}</div>', unsafe_allow_html=True)

    st.markdown("##### パターンごと")
    st.markdown(_table(PF.summarize(x)), unsafe_allow_html=True)
    with st.expander("買い方ごとの条件（どのレースで、どの目を買うか）", expanded=True):
        st.markdown(_rules_html(), unsafe_allow_html=True)

    st.markdown("##### おすすめマーク別")
    base = st.radio("マークを付ける基準（AIのおすすめの点数）", MARK_BASES, horizontal=True, index=0,
                    format_func=lambda n: f"{n}点")
    m = PF.by_mark(x, base)
    for label in PF.MARK_LABEL.values():
        g = m[m.mark == label]
        nr = x[x[f"mark{base}"].map(PF.MARK_LABEL) == label].drop_duplicates(["race_date", "stadium", "race_number"]).shape[0]
        st.markdown(f"**おすすめが「{label}」のレース**（{nr:,}レース）")
        st.markdown(_table(g), unsafe_allow_html=True)

    pat = st.selectbox("くわしく見るパターン（場ごと・レースごと）", PF.PATTERN_NAMES)
    if not st_sel and len(stadiums) > 1:
        st.markdown("##### 場ごと")
        s = PF.summarize(x[x.pattern == pat], ["stadium"])
        s["stadium"] = s.stadium.map(lambda v: STADIUMS[int(v)][0])
        st.markdown(_table(s, "stadium", "場"), unsafe_allow_html=True)

    st.markdown("##### レースごと")
    only = st.checkbox("当たったレースだけ", value=False)
    rr = PF.race_rows(x, pat, only)
    if rr.empty:
        st.markdown('<p class="small">該当するレースがありません。</p>', unsafe_allow_html=True)
        return
    if len(rr) > RACE_ROWS_MAX:
        st.markdown(f'<p class="small">{len(rr):,}レースあるので、新しい{RACE_ROWS_MAX}レースだけ出しています。'
                    '日付・場で絞ると全部出ます。</p>', unsafe_allow_html=True)
        rr = rr.tail(RACE_ROWS_MAX)
    h = (f'{TABLE}<tr><th>レース</th><th class="num">合成オッズ</th><th>結果</th><th class="num">払戻</th><th>買い目</th></tr>')
    for _, r in rr.iterrows():
        mark = "◎" if r.hit else ""
        combos = " ".join(combo_html(c) for c in sorted(r.combos.split(","))) if r.combos else ""
        result = " ".join(combo_html(c) for c in str(r.result_combo).split(",")) if r.result_combo else "中止"
        h += (f"<tr><td>{r.race_date:%m/%d}<br>{STADIUMS[int(r.stadium)][0]} {int(r.race_number)}R</td>"
              f"<td class='num'>{r.syn_odds:.2f}倍</td><td style='white-space:nowrap'>{mark} {result}</td>"
              f"<td class='num'>{_yen(r.payout)}</td>"
              f"<td style='white-space:normal; min-width:14rem'><span class='small'>{int(r.n)}点：{combos}</span></td></tr>")
    st.markdown(h + "</table></div>", unsafe_allow_html=True)
