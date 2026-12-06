"""フェーズ3：答え合わせ・補正・5段階の区切り・狙い目度・6パターンの成績。

使い方: .venv/bin/python scripts/phase3_evaluate.py > reports/phase3_tables.md
補正の期間 2026-01-01〜06-06 / 検証の期間 2026-06-07〜12-06（どちらもモデルの学習に使っていない）
"""
import json
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from boatrace_ai.betting import allocate_equal_payout, synthetic_odds  # noqa: E402
from boatrace_ai.dataset import KEY, load_odds  # noqa: E402

T3 = pd.Timestamp("2026-06-07")
C = pd.read_parquet(os.path.join(ROOT, "data/features/pred_combos.parquet"))
X = pd.read_parquet(os.path.join(ROOT, "data/features/boats_features.parquet"))
X = X[X.race_date >= pd.Timestamp("2026-01-01")]
out = []
w = out.append


def pct(x, d=1):
    return "-" if pd.isna(x) else f"{100 * x:.{d}f}%"


# ---------------------------------------------------------------- 実際の着順
act = X[X.place <= 3].pivot_table(index=KEY, columns="place", values="boat", aggfunc="first").dropna()
act.columns = ["a1", "a2", "a3"]
act = act.astype(int).reset_index()
races = X.drop_duplicates(KEY)[KEY + ["trifecta_payout", "payouts_json"]]
C = C.merge(act, on=KEY, how="inner")
C["hit"] = ((C.b1 == C.a1) & (C.b2 == C.a2) & (C.b3 == C.a3)).astype(int)
C["period"] = np.where(C.race_date >= T3, "test", "calib")
C["combo"] = C.b1.astype(str) + "-" + C.b2.astype(str) + "-" + C.b3.astype(str)
C["rid"] = C.groupby(KEY).ngroup()
assert np.allclose(C.groupby("rid").prob.sum(), 1.0)


# ---------------------------------------------------------------- 120通りの補正
def power_norm(df, a):
    p = df.prob.values ** a
    return p / pd.Series(p).groupby(df.rid.values).transform("sum").values


def ll_actual(df, p):
    return -np.log(np.clip(p[df.hit.values == 1], 1e-12, 1)).mean()


cal = C[C.period == "calib"]
half = cal.race_date < pd.Timestamp("2026-03-20")
c1, c2 = cal[half], cal[~half]
a1 = minimize_scalar(lambda a: ll_actual(c1, power_norm(c1, a)), bounds=(0.5, 2), method="bounded").x
iso1 = IsotonicRegression(out_of_bounds="clip", y_min=1e-6).fit(c1.prob, c1.hit)


def iso_norm(df, iso):
    p = iso.predict(df.prob.values)
    p = np.maximum(p, 1e-7)
    return p / pd.Series(p).groupby(df.rid.values).transform("sum").values


cand = {"補正なし": ll_actual(c2, c2.prob.values), f"べき乗（a={a1:.3f}）": ll_actual(c2, power_norm(c2, a1)),
        "isotonic＋合計1に戻す": ll_actual(c2, iso_norm(c2, iso1))}
a_all = minimize_scalar(lambda a: ll_actual(cal, power_norm(cal, a)), bounds=(0.5, 2), method="bounded").x
method = min(cand, key=cand.get)
if method.startswith("べき乗"):
    C["p"] = power_norm(C, a_all)
    calib_desc = f"べき乗補正 p^{a_all:.3f}（レースごとに合計1に戻す）"
elif method.startswith("isotonic"):
    iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-6).fit(cal.prob, cal.hit)
    C["p"] = iso_norm(C, iso)
    calib_desc = "isotonic 回帰（レースごとに合計1に戻す）"
else:
    C["p"] = C.prob
    calib_desc = "補正なし"

w("# フェーズ3 予想モデルの答え合わせ（表）\n")
w(f"- 補正の期間：2026-01-01〜06-06（{C[C.period == 'calib'].rid.nunique():,}レース）、"
  f"検証の期間：2026-06-07〜12-06（{C[C.period == 'test'].rid.nunique():,}レース）。どちらもモデルの学習には使っていない。\n")
w("## 1. 120通りの補正方法の選び方\n")
w("補正の期間を前半・後半に分け、前半で補正を作って後半で当たり具合（実際に来た目の確率の −log の平均。小さいほど良い）を比べた。\n")
w("| 方法 | 後半での値 |\n|---|---|")
for k, v in cand.items():
    w(f"| {k} | {v:.4f} |")
w(f"\n→ 採用：**{calib_desc}**（補正の期間全体で作り直したもの）\n")

T = C[C.period == "test"]
n_test = T.rid.nunique()

# ---------------------------------------------------------------- 1着
win = C.groupby(["period", "rid", "b1"]).agg(p=("p", "sum"), praw=("prob", "sum"), a1=("a1", "first")).reset_index()
win["y"] = (win.b1 == win.a1).astype(int)
wt = win[win.period == "test"]
top = wt.loc[wt.groupby("rid").p.idxmax()]
w("## 2. 1着の予想（検証の期間）\n")
w(f"- AIの1着確率が一番高い艇（本命）が1着になった割合：**{pct(top.y.mean())}**")
b1top = (top.b1 == 1).mean()
w(f"  - 本命が1号艇だったレース：{pct(b1top)}。参考：いつも1号艇を本命にした場合の的中率 {pct(wt[wt.b1 == 1].y.mean())}")
w(f"  - 本命が1号艇以外のレース（{(top.b1 != 1).sum():,}件）での的中率：{pct(top[top.b1 != 1].y.mean())}")
llw = -np.log(np.clip(wt[wt.y == 1].p, 1e-9, 1)).mean()
w(f"- 1着の当たり具合（実際の1着艇の確率の −log の平均）：{llw:.4f}（6艇同じ確率なら {np.log(6):.4f}）")
w("\n### 2-1. 1着確率の帯ごとの予想と実際（検証の期間）\n")
bins = [0, .02, .05, .1, .15, .2, .3, .4, .5, .6, .7, .8, .9, 1.01]
wt["band"] = pd.cut(wt.p, bins)
t = wt.groupby("band", observed=True).agg(n=("y", "size"), pred=("p", "mean"), real=("y", "mean"))
w("| 1着確率の帯 | 件数 | 予想の平均 | 実際の1着率 |\n|---|---|---|---|")
for k, r in t.iterrows():
    w(f"| {k.left * 100:.0f}〜{min(k.right, 1) * 100:.0f}% | {int(r.n):,} | {pct(r.pred)} | {pct(r.real)} |")

w("\n### 2-2. 1号艇が1着になる確率（「1号艇が逃げる確率（参考）」）\n")
b1 = wt[wt.b1 == 1].copy()
b1["q"] = pd.qcut(b1.p, 5, labels=["一番低い2割", "2", "3", "4", "一番高い2割"])
t = b1.groupby("q", observed=True).agg(pred=("p", "mean"), real=("y", "mean"), n=("y", "size"))
w("| 予想の5等分 | 予想の平均 | 実際 | 件数 |\n|---|---|---|---|")
for k, r in t.iterrows():
    w(f"| {k} | {pct(r.pred)} | {pct(r.real)} | {int(r.n):,} |")

# ---------------------------------------------------------------- 120通り
w("\n## 3. 120通りの確率（検証の期間）\n")
llc = ll_actual(T, T.p.values)
w(f"- 当たり具合（実際に来た目の確率の −log の平均）：AI {llc:.4f}（補正前 {ll_actual(T, T.prob.values):.4f}）。120通り同じ確率なら {np.log(120):.4f}")
T = T.copy()
T["rank"] = T.groupby("rid").p.rank(ascending=False, method="first")
hit_rank = T[T.hit == 1]["rank"]
w("\n### 3-1. 確率が高い順に N 点買った時に当たる割合（予想した的中確率との比較）\n")
w("| 点数 | 予想した的中確率（平均） | 実際の的中率 |\n|---|---|---|")
for n in [1, 3, 6, 10, 15, 20, 30, 40]:
    pred = T[T["rank"] <= n].groupby("rid").p.sum().mean()
    w(f"| {n} | {pct(pred)} | {pct((hit_rank <= n).sum() / n_test)} |")
w("\n### 3-2. 1つの目の確率の帯ごとの予想と実際\n")
cb = [0, .002, .005, .01, .02, .03, .05, .075, .1, .15, .2, .3, 1.01]
T["band"] = pd.cut(T.p, cb)
t = T.groupby("band", observed=True).agg(n=("hit", "size"), pred=("p", "mean"), real=("hit", "mean"))
w("| 目の確率の帯 | 目の数 | 予想の平均 | 実際に来た割合 |\n|---|---|---|---|")
for k, r in t.iterrows():
    w(f"| {k.left * 100:.1f}〜{min(k.right, 1) * 100:.1f}% | {int(r.n):,} | {pct(r.pred, 2)} | {pct(r.real, 2)} |")

# ---------------------------------------------------------------- 万舟確率
w("\n## 4. 万舟確率\n")
C["pq"] = C.p * C.q
M = C.groupby(["period", "rid"] + KEY).agg(man_raw=("pq", "sum")).reset_index().merge(races, on=KEY)
M = M[M.trifecta_payout.notna()]
M["y"] = (M.trifecta_payout >= 10000).astype(int)
mc = M[M.period == "calib"]
def _logit(x):
    x = np.clip(np.asarray(x, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(x / (1 - x)).reshape(-1, 1)


# isotonic は階段状になり、上位3%などの区切りが同じ値で潰れるため、ロジスティック補正（順位を保つ）にする
iso_m = LogisticRegression(C=1e6).fit(_logit(mc.man_raw), mc.y)
M["man"] = iso_m.predict_proba(_logit(M.man_raw))[:, 1]
mt = M[M.period == "test"].copy()
w(f"万舟確率 ＝ Σ（その目の確率 × その目で決まった時に1万円以上になる確率）。補正の期間でロジスティック補正"
  f"（logit(補正後) = {iso_m.coef_[0][0]:.3f}×logit(補正前) {iso_m.intercept_[0]:+.3f}）。\n")
w("### 4-1. 万舟確率の帯ごとの予想と実際（検証の期間）\n")
mt["band"] = pd.cut(mt.man, [0, .08, .1, .12, .14, .16, .18, .2, .22, .25, .3, 1])
t = mt.groupby("band", observed=True).agg(n=("y", "size"), pred=("man", "mean"), real=("y", "mean"))
w("| 万舟確率の帯 | 件数 | 予想の平均 | 実際の万舟率 |\n|---|---|---|---|")
for k, r in t.iterrows():
    w(f"| {k.left * 100:.0f}〜{k.right * 100:.0f}% | {int(r.n):,} | {pct(r.pred)} | {pct(r.real)} |")
mt["dec"] = pd.qcut(mt.man.rank(method="first"), 10, labels=range(1, 11))
t = mt.groupby("dec", observed=True).agg(pred=("man", "mean"), real=("y", "mean"))
w("\n10等分（1＝一番堅そう、10＝一番荒れそう）: " + " / ".join(f"{k}:{pct(r.real)}" for k, r in t.iterrows()))


# ---------------------------------------------------------------- 5段階の区切り
def tier_cuts(score, y, lo=0.03, hi=0.97, min_share=0.15):
    """一番下・一番上は 3%。真ん中3段階の区切り（分位点）は、段階ごとの実際の値の差が一番はっきりする所を探す。
    ただし真ん中の各段階は全体の min_share 以上にする（1つの段階に偏らないように）。"""
    s = np.asarray(score)
    qs = np.arange(0.10, 0.91, 0.025)
    best = None
    lo_v, hi_v = np.quantile(s, lo), np.quantile(s, hi)
    mid = (s > lo_v) & (s <= hi_v)
    sm, ym = s[mid], np.asarray(y)[mid]
    overall = ym.mean()
    for i, q1 in enumerate(qs):
        for q2 in qs[i + 2:]:
            c1_, c2_ = np.quantile(s, q1), np.quantile(s, q2)
            g = np.digitize(sm, [c1_, c2_])
            ss = 0
            ok = True
            for k in range(3):
                yy = ym[g == k]
                if len(yy) < min_share * len(s):
                    ok = False
                ss += len(yy) * (yy.mean() - overall) ** 2 if len(yy) else 0
            if ok and (best is None or ss > best[0]):
                best = (ss, c1_, c2_, q1, q2)
    return [lo_v, best[1], best[2], hi_v], (lo, best[3], best[4], hi)


MAN_LABELS = ["鉄板", "堅め", "普通", "荒れ気味", "大荒れ"]
cuts, qq = tier_cuts(M[M.period == "calib"].man.values, M[M.period == "calib"].y.values)
M["tier"] = np.digitize(M.man, cuts, right=True)
w("\n### 4-2. 万舟確率の5段階（区切りは補正の期間で決め、検証の期間で確認）\n")
w("区切り（万舟確率）：" + " / ".join(f"{MAN_LABELS[i]}｜{MAN_LABELS[i + 1]} = {pct(c)}" for i, c in enumerate(cuts))
  + f"（分位点 {', '.join(f'{x:.3f}' for x in qq)}）\n")
w("| 段階 | 補正の期間：割合 / 実際の万舟率 | 検証の期間：割合 / 実際の万舟率 |\n|---|---|---|")
for k in range(5):
    a = M[(M.period == "calib") & (M.tier == k)]
    b = M[(M.period == "test") & (M.tier == k)]
    w(f"| {MAN_LABELS[k]} | {pct(len(a) / (M.period == 'calib').sum())} / {pct(a.y.mean())} | "
      f"{pct(len(b) / (M.period == 'test').sum())} / {pct(b.y.mean())} |")

# ---------------------------------------------------------------- オッズを付ける（ここから後だけ）
O = load_odds()
O["combo"] = O.combo
C = C.merge(O[KEY + ["combo", "odds"]], on=KEY + ["combo"], how="left")
has_odds = C.groupby("rid").odds.apply(lambda s: s.notna().mean() > 0.9)
C = C[C.rid.map(has_odds)]
races_pay = races.set_index(KEY)


def hits_and_payouts(row_key):
    pj = json.loads(races_pay.loc[row_key, "payouts_json"])
    return {t["combination"]: t["payout"] for t in pj.get("trifecta", []) if t.get("combination")}


PATTERNS = [("AIのおすすめ 10点", "ai", 10), ("AIのおすすめ 20点", "ai", 20), ("AIのおすすめ 30点", "ai", 30),
            ("本命モード 6点", "honmei", 6), ("中穴モード 20点", "chuana", 20), ("万舟モード 30点", "manshu", 30)]
BAND = {"ai": (0, np.inf), "honmei": (0, 40), "chuana": (40, 100), "manshu": (100, np.inf)}

rows = []
for rid, d in C.groupby("rid"):
    d = d.sort_values("p", ascending=False)
    key = tuple(d.iloc[0][KEY])
    pays = hits_and_payouts(key)
    d = d[d.odds.notna() & (d.odds > 0)]
    rec = {"rid": rid, "race_date": key[0], "stadium": key[1], "race_number": key[2], "period": d.period.iloc[0]}
    # 狙い目度の材料：AIのおすすめ10点の期待回収率
    s10 = d.head(10)
    rec["p10"] = s10.p.sum()
    rec["syn10"] = synthetic_odds(s10.odds)
    rec["ev10"] = rec["p10"] * rec["syn10"]
    m = (1 / d.odds) / (1 / d.odds).sum()           # 人気（オッズ）の確率
    r_ = d.p / m                                     # AIの確率 ÷ 人気の確率
    rec["kl"] = float((d.p * np.log(d.p / m)).sum())                  # AIと人気のズレの大きさ
    rec["pv"] = float((s10.p * np.log(r_.head(10))).sum())            # AIの推す10点の割安さ
    rec["maxr10"] = float(r_.head(10).max())                         # 推す10点の中で一番割安な目
    rec["ent_p"] = float(-(d.p * np.log(d.p)).sum())                 # AIから見た混戦度（荒れやすさ）
    # AIの本命と人気の本命
    rec["ai_fav"] = d.groupby("b1").p.sum().idxmax()
    rec["pop_fav"] = d.assign(io=1 / d.odds).groupby("b1").io.sum().idxmax()
    for name, band, n in PATTERNS:
        lo, hi = BAND[band]
        s = d[(d.odds >= lo) & (d.odds < hi)].head(n)
        if len(s) == 0:
            rec[f"{name}|bet"] = 0
            rec[f"{name}|ret"] = 0
            rec[f"{name}|hit"] = 0
            continue
        stake = allocate_equal_payout(s.odds.values)
        ret = sum(st / 100 * pays[c] for st, c in zip(stake, s.combo) if c in pays)
        rec[f"{name}|bet"] = stake.sum()
        rec[f"{name}|ret"] = ret
        rec[f"{name}|hit"] = int(ret > 0)
        rec[f"{name}|syn"] = synthetic_odds(s.odds)
        rec[f"{name}|n"] = len(s)
    rows.append(rec)
P = pd.DataFrame(rows).merge(M[["rid", "man", "y"]], on="rid", how="left")

w("\n## 5. AIの本命と人気の本命\n")
pt = P[P.period == "test"]
w(f"検証の期間で、AIの本命と人気（3連単オッズから頭ごとに集計）の本命がズレたレース：{pct((pt.ai_fav != pt.pop_fav).mean())}")

# ---------------------------------------------------------------- 狙い目度
w("\n## 6. 狙い目度の候補の検証\n")
w("評価：候補の値でレースを5等分し、それぞれで「AIのおすすめ10点を1万円振り分けで買った時の実際の回収率」を見る。"
  "1つの欄の誤差の目安は ±1.1〜1.2pt（標準誤差）。\n")
P["roi10"] = P["AIのおすすめ 10点|ret"] / P["AIのおすすめ 10点|bet"].replace(0, np.nan)
ref = P[P.period == "calib"]


def prank(v, refv):
    refv = np.sort(np.asarray(refv))
    return np.searchsorted(refv, v, side="right") / len(refv)


P["s_mix"] = 0.5 * prank(P.ev10, ref.ev10) + 0.5 * prank(P.man, ref.man)
CANDS = [("ev10", "A：AIのおすすめ10点の期待回収率（当たる確率×合成オッズ）"),
         ("s_mix", "B：Aと万舟確率を半々"),
         ("kl", "C：120通り全体でのAIと人気のズレの大きさ"),
         ("pv", "D：AIの推す10点の割安さ（確率で重みをつけた log(AIの確率÷人気の確率)）"),
         ("maxr10", "E：AIの推す10点の中で一番割安な目の AI÷人気"),
         ("man", "F：万舟確率"),
         ("ent_p", "G：AIから見た混戦度（120通りの確率の散らばり）")]
w("| 候補 | 補正の期間：5等分の回収率（低い→高い） | 検証の期間：5等分の回収率（低い→高い） |\n|---|---|---|")
for sc, label in CANDS:
    cells = []
    for per in ["calib", "test"]:
        d = P[P.period == per].copy()
        d["q"] = pd.qcut(d[sc].rank(method="first"), 5, labels=False)
        g = d.groupby("q").apply(lambda x: x["AIのおすすめ 10点|ret"].sum() / x["AIのおすすめ 10点|bet"].sum())
        cells.append(" / ".join(pct(v) for v in g))
    w(f"| {label} | " + " | ".join(cells) + " |")

w("\n### 6-1. 1つ1つの目で見た「AIと人気のズレ」（同じオッズ帯の中で、AI÷人気の確率で5等分。100円ずつ買った時の回収率）\n")
CC = C[C.odds.notna() & (C.odds > 0)].copy()
CC["m"] = (1 / CC.odds) / (1 / CC.odds).groupby(CC.rid).transform("sum")
CC["r"] = CC.p / CC.m
CC["ob"] = pd.cut(CC.odds, [0, 10, 40, 100, 300, 1e6], labels=["10倍以下", "10〜40倍", "40〜100倍", "100〜300倍", "300倍超"])
w("| オッズ帯 | 補正の期間（AIが人気より低く見る→高く見る） | 検証の期間 |\n|---|---|---|")
for ob in CC.ob.cat.categories:
    cells = []
    for per in ["calib", "test"]:
        g = CC[(CC.ob == ob) & (CC.period == per)].copy()
        g["q"] = pd.qcut(g.r.rank(method="first"), 5, labels=False)
        cells.append(" / ".join(pct(v) for v in g.groupby("q").apply(lambda x: (x.hit * x.odds).sum() / len(x))))
    w(f"| {ob} | " + " | ".join(cells) + " |")
choice = {}

# ---------------------------------------------------------------- 6パターン
w("\n## 7. 6パターンの成績（1レース1万円をオッズに合わせて振り分け、確定オッズで計算）\n")
w("振り分け方：各目に最低100円を置き、残りの100円玉を「その目が当たった時の払戻が一番少ない目」に1枚ずつ足す（合計ちょうど1万円）。"
  "条件に合う目が足りないレースは出せる分だけ買う。0点のレースは買わない。\n")
for per, label in [("calib", "補正の期間 2026-01-01〜06-06"), ("test", "検証の期間 2026-06-07〜12-05")]:
    d = P[P.period == per]
    w(f"\n**{label}**（{len(d):,}レース。オッズの無い 2026-12-01 は除く）\n")
    w("| パターン | 買ったレース | 的中率 | 回収率 | 投資額 | 払戻合計 | 収支 | 合成オッズの平均 |\n|---|---|---|---|---|---|---|---|")
    for name, _, _ in PATTERNS:
        bet = d[f"{name}|bet"]
        ret = d[f"{name}|ret"]
        b = bet > 0
        w(f"| {name} | {b.sum():,} | {pct(d.loc[b, f'{name}|hit'].mean())} | {pct(ret.sum() / bet.sum())} | "
          f"{bet.sum():,.0f}円 | {ret.sum():,.0f}円 | {ret.sum() - bet.sum():+,.0f}円 | {d.loc[b, f'{name}|syn'].median():.2f}倍（中央値） |")

# ---------------------------------------------------------------- 第14章：おすすめマーク別
w("\n## 8. おすすめマーク別の成績（第14章の試算）\n")
w("マークのつけ方（6.5）：AIのおすすめ（N点）を 40倍未満・40〜99倍・100倍以上に分け、当たる確率の合計が一番大きい価格帯のモード。"
  "画面では点数を選べるので、N＝10・20・30点のそれぞれでマークを決めた場合を全部出す。\n")
CB = C[C.odds.notna() & (C.odds > 0) & C.rid.isin(P.rid)].sort_values(["rid", "p"], ascending=[True, False])
CB["rk"] = CB.groupby("rid").cumcount() + 1
CB["band"] = np.select([CB.odds < 40, CB.odds < 100], ["本命", "中穴"], "万舟")
for N in [10, 20, 30]:
    P[f"mark{N}"] = P.rid.map(CB[CB.rk <= N].groupby(["rid", "band"]).p.sum().unstack(fill_value=0).idxmax(axis=1))
    for per, label in [("calib", "補正の期間"), ("test", "検証の期間")]:
        d = P[P.period == per]
        w(f"\n**マークをおすすめ{N}点で決めた場合・{label}**\n")
        w("| マーク | レース数 | " + " | ".join(n for n, _, _ in PATTERNS) + " |\n|---|---|" + "---|" * len(PATTERNS))
        for mk in ["本命", "中穴", "万舟"]:
            x = d[d[f"mark{N}"] == mk]
            cells = []
            for name, _, _ in PATTERNS:
                bet, ret = x[f"{name}|bet"].sum(), x[f"{name}|ret"].sum()
                hit = x.loc[x[f"{name}|bet"] > 0, f"{name}|hit"].mean()
                cells.append("-" if bet == 0 else f"{pct(hit)} / {pct(ret / bet)}")
            w(f"| {mk} | {len(x):,} | " + " | ".join(cells) + " |")
w("\n（各欄：的中率 / 回収率）")

P.to_parquet(os.path.join(ROOT, "data/features/phase3_race_eval.parquet"), index=False)
pickle.dump({"calib_method": method, "power_a": a_all, "iso_man": iso_m, "man_cuts": cuts, "nerai": choice},
            open(os.path.join(ROOT, "models/phase3_calibration.pkl"), "wb"))
print("\n".join(out))
