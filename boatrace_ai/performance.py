"""成績ページの集計（指示書 第9章・第14章）。毎晩の処理が data/nightly/ に書いた bets.parquet を読む。"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

from .dataset import KEY
from .nightly import NIGHTLY, PATTERNS, MARK_BASES

PATTERN_NAMES = [p[0] for p in PATTERNS]
MARK_LABEL = {"honmei": "本命", "chuana": "中穴", "manshu": "万舟"}


def data_version() -> float:
    """キャッシュの鍵：一番新しい bets.parquet の更新時刻。"""
    fs = glob.glob(os.path.join(NIGHTLY, "*", "*", "bets.parquet"))
    return max((os.path.getmtime(f) for f in fs), default=0.0)


DROP = ["stakes", "odds", "stake_total", "settled"]   # 成績ページでは使わない列


def load_bets(root: str = NIGHTLY) -> pd.DataFrame:
    """答え合わせ済みのレース×パターン。おすすめマーク・万舟の段階などのレースの情報を付ける。"""
    out = []
    for f in sorted(glob.glob(os.path.join(root, "*", "*", "bets.parquet"))):
        b = pd.read_parquet(f)
        if b.empty or "settled" not in b:
            continue
        rf = os.path.join(os.path.dirname(f), "races.parquet")
        r = pd.read_parquet(rf).reindex(columns=KEY + [f"mark{n}" for n in MARK_BASES] + ["manshu_tier", "favorite", "favorite_win"])
        b = b[b.settled.astype(bool)].drop(columns=[c for c in DROP if c in b])
        out.append(b.merge(r, on=KEY, how="left"))
    if not out:
        return pd.DataFrame()
    d = pd.concat(out, ignore_index=True)
    d["race_date"] = pd.to_datetime(d.race_date)
    d["bought"] = d.investment > 0
    # 1年分で約90万行になるので、メモリを小さく（Streamlit Cloud で落ちないように。2026-12-09）
    for c in ["pattern", "result_combo", "manshu_tier"] + [f"mark{n}" for n in MARK_BASES]:
        if c in d:
            d[c] = d[c].astype("category")
    for c in ["stadium", "race_number", "n"]:
        if c in d:
            d[c] = d[c].astype("int16")
    for c in ["payout", "refund", "investment"]:
        if c in d:
            d[c] = d[c].astype("int32")
    for c in ["p_total", "syn_odds", "favorite", "favorite_win"]:
        if c in d:
            d[c] = d[c].astype("float32")
    return d


def filter_period(d: pd.DataFrame, unit: str, value=None, stadium: int | None = None) -> pd.DataFrame:
    """unit: day（value=日付）/ week（value=週の月曜日）/ month（value="YYYY-MM"）/ all。"""
    if d.empty:
        return d
    if unit == "day":
        d = d[d.race_date == pd.Timestamp(value)]
    elif unit == "week":
        s = pd.Timestamp(value)
        d = d[(d.race_date >= s) & (d.race_date < s + pd.Timedelta(days=7))]
    elif unit == "month":
        d = d[d.race_date.dt.strftime("%Y-%m") == value]
    if stadium:
        d = d[d.stadium == stadium]
    return d


def summarize(d: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    """パターンごとの レース数・的中数・的中率・回収率・的中金額・投資額・収支。
    レース数は、そのパターンで1点以上買ったレース（例：中穴の目が1つも無いレースは数えない）。"""
    by = (by or []) + ["pattern"]
    x = d[d.bought] if len(d) else d
    if x.empty:
        return pd.DataFrame(columns=by + ["races", "hits", "hit_rate", "roi", "payout", "investment", "profit"])
    g = x.groupby(by, observed=True)
    s = pd.DataFrame({"races": g.size(), "hits": g.hit.sum(), "payout": g.payout.sum(), "investment": g.investment.sum()})
    s["hit_rate"] = s.hits / s.races
    s["roi"] = s.payout / s.investment
    s["profit"] = s.payout - s.investment
    s = s.reset_index()
    s["pattern"] = pd.Categorical(s.pattern, PATTERN_NAMES, ordered=True)
    return s.sort_values(by).reset_index(drop=True)[by + ["races", "hits", "hit_rate", "roi", "payout", "investment", "profit"]]


def by_mark(d: pd.DataFrame, base: int) -> pd.DataFrame:
    """第14章：おすすめマーク（AIのおすすめ base 点で付けたもの）が本命・中穴・万舟だったレースごとに、6パターンの成績。"""
    if d.empty:
        return summarize(d, ["mark"])
    x = d.assign(mark=d[f"mark{base}"].map(MARK_LABEL))
    x = x[x.mark.notna()]
    x["mark"] = pd.Categorical(x.mark, list(MARK_LABEL.values()), ordered=True)
    return summarize(x, ["mark"])


def race_rows(d: pd.DataFrame, pattern: str, only_hits: bool = False) -> pd.DataFrame:
    """レースごと：買い目・合成オッズ・当たったか・払戻。"""
    x = d[(d.pattern == pattern) & d.bought]
    if only_hits:
        x = x[x.hit]
    return x.sort_values(KEY)[KEY + ["combos", "n", "syn_odds", "investment", "hit", "payout", "result_combo"]]
