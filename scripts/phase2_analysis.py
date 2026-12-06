"""フェーズ2 分析レポート。

使い方: .venv/bin/python scripts/phase2_analysis.py > reports/phase2_tables.md
天候・風は予想の時点で使える「直前情報」（pv_*）で集計する。
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from boatrace_ai.codes import STADIUMS, TECHNIQUE, WIND_DIRECTION  # noqa: E402
from boatrace_ai.dataset import KEY, load_clean  # noqa: E402

R, B = load_clean()
B = B.merge(R[KEY + ["technique", "pv_wind", "pv_wind_dir", "pv_wave", "trifecta_payout", "grade", "subtitle"]], on=KEY)
SPLIT = pd.Timestamp("2026-06-07")  # 最近の半年（検証用）の始まり
out = []
w = out.append


def pct(x, d=1):
    return "-" if pd.isna(x) else f"{100 * x:.{d}f}%"


def sname(s):
    return STADIUMS[int(s)][0]


def section(title):
    w(f"\n## {title}\n")


# ---------------------------------------------------------------- 1. 決まり手
section("1. 決まり手別の着順の出方")
win = B[B.place == 1][KEY + ["course", "technique"]].rename(columns={"course": "c1"})
sec = B[B.place == 2][KEY + ["course"]].rename(columns={"course": "c2"})
thr = B[B.place == 3][KEY + ["course"]].rename(columns={"course": "c3"})
W = win.merge(sec, on=KEY, how="left").merge(thr, on=KEY, how="left")
W = W.dropna(subset=["technique"])
W["tech"] = W.technique.astype(int)

w("### 1-1. コースごとの決まり手（そのコースが1着の時の内訳）\n")
w("| 1着のコース | 件数 | " + " | ".join(TECHNIQUE.values()) + " |\n|---|---|" + "---|" * len(TECHNIQUE))
for c in range(1, 7):
    d = W[W.c1 == c]
    v = d.tech.value_counts(normalize=True)
    w(f"| {c} | {len(d):,} | " + " | ".join(pct(v.get(t, 0)) for t in TECHNIQUE) + " |")

w("\n### 1-2. 1着（コース×決まり手）ごとの2着・3着のコース\n")
w("同じコースが1着でも、決まり手で2着・3着の出方が大きく変わる → 2着・3着は「1着の艇×決まり手」を条件にして予想する根拠。\n")
w("| 1着 | 件数 | 2着のコース（1〜6） | 3着のコース（1〜6） |\n|---|---|---|---|")
combos = W.groupby(["c1", "tech"]).size()
for (c, t), n in combos.items():
    if n < 300:
        continue
    d = W[(W.c1 == c) & (W.tech == t)]
    v2 = d.c2.value_counts(normalize=True)
    v3 = d.c3.value_counts(normalize=True)
    f2 = " / ".join("—" if k == c else pct(v2.get(k, 0), 0) for k in range(1, 7))
    f3 = " / ".join("—" if k == c else pct(v3.get(k, 0), 0) for k in range(1, 7))
    w(f"| {int(c)}コース{TECHNIQUE[t]} | {n:,} | {f2} | {f3} |")

w("\n### 1-3. 万舟率（1着の決まり手別）\n")
Wm = W.merge(R[KEY + ["trifecta_payout"]], on=KEY)
w("| 1着 | 件数 | 万舟率 | 3連単払戻の中央値 |\n|---|---|---|---|")
for (c, t), n in combos.items():
    if n < 300:
        continue
    d = Wm[(Wm.c1 == c) & (Wm.tech == t)]
    w(f"| {int(c)}コース{TECHNIQUE[t]} | {n:,} | {pct((d.trifecta_payout >= 10000).mean())} | {d.trifecta_payout.median():,.0f}円 |")

w("\n### 1-4. 場によって「1コース逃げのときの2着」がどう変わるか（2コース2着率）\n")
d = W[(W.c1 == 1) & (W.tech == 1)]
s = d.groupby("stadium").apply(lambda x: pd.Series({"n": len(x), "c2": (x.c2 == 2).mean(), "c3": (x.c2 == 3).mean(), "c4": (x.c2 == 4).mean()}))
s = s.sort_values("c2")
w("| 場 | 件数 | 2コース | 3コース | 4コース |\n|---|---|---|---|---|")
for st, r in s.iterrows():
    w(f"| {sname(st)} | {int(r.n):,} | {pct(r.c2)} | {pct(r.c3)} | {pct(r.c4)} |")

# ---------------------------------------------------------------- 2. 風
section("2. 場×風向き×風速の影響（1コース1着率）")
c1 = B[B.course == 1].copy()
w("風向きは16方位（北が基準）なので、同じ「北風」でも場によって追い風・向かい風が違う。場ごとに見る。\n")
w("### 2-1. 場ごとの風向き別1コース1着率（100件以上ある風向きだけ。5m以上の風に限らない）\n")
w("| 場 | 全体 | 最も低い風向き | 最も高い風向き | 差 |\n|---|---|---|---|---|")
rows = []
for st, d in c1.groupby("stadium"):
    g = d.groupby("pv_wind_dir").win.agg(["mean", "size"])
    g = g[g["size"] >= 100]
    lo, hi = g["mean"].idxmin(), g["mean"].idxmax()
    rows.append((st, d.win.mean(), lo, g.loc[lo], hi, g.loc[hi], g.loc[hi, "mean"] - g.loc[lo, "mean"]))
for st, m, lo, glo, hi, ghi, diff in sorted(rows, key=lambda x: -x[-1]):
    w(f"| {sname(st)} | {pct(m)} | {WIND_DIRECTION[int(lo)]} {pct(glo['mean'])}（{int(glo['size'])}件） | "
      f"{WIND_DIRECTION[int(hi)]} {pct(ghi['mean'])}（{int(ghi['size'])}件） | {100 * diff:.1f}pt |")

w("\n### 2-2. 風速別1コース1着率（場ごと）\n")
bins = [-0.1, 2, 4, 6, 100]
labels = ["0〜2m", "3〜4m", "5〜6m", "7m以上"]
c1["wbin"] = pd.cut(c1.pv_wind, bins, labels=labels)
t = c1.pivot_table(index="stadium", columns="wbin", values="win", aggfunc="mean", observed=False)
n = c1.pivot_table(index="stadium", columns="wbin", values="win", aggfunc="size", observed=False)
w("| 場 | " + " | ".join(labels) + " |\n|---|" + "---|" * len(labels))
w("| 全国 | " + " | ".join(pct(c1[c1.wbin == l].win.mean()) for l in labels) + " |")
for st in t.index:
    w(f"| {sname(st)} | " + " | ".join(f"{pct(t.loc[st, l])}（{int(n.loc[st, l])}）" if n.loc[st, l] >= 50 else "-" for l in labels) + " |")

w("\n### 2-3. 強い風（5m以上）× 風向き：1コース1着率が大きく動く例（各80件以上）\n")
strong = c1[c1.pv_wind >= 5]
g = strong.groupby(["stadium", "pv_wind_dir"]).win.agg(["mean", "size"]).reset_index()
g = g[g["size"] >= 80]
base = c1.groupby("stadium").win.mean()
g["diff"] = g["mean"] - g.stadium.map(base)
w("| 場 | 風向き | 件数 | 1コース1着率 | 場の平均との差 |\n|---|---|---|---|---|")
for _, r in pd.concat([g.nsmallest(8, "diff"), g.nlargest(5, "diff")]).iterrows():
    w(f"| {sname(r.stadium)} | {WIND_DIRECTION[int(r.pv_wind_dir)]} | {int(r['size'])} | {pct(r['mean'])} | {100 * r['diff']:+.1f}pt |")

w("\n### 2-4. 波高・風速と万舟率\n")
rr = R.copy()
rr["wbin"] = pd.cut(rr.pv_wind, bins, labels=labels)
rr["wvbin"] = pd.cut(rr.pv_wave, [-1, 2, 5, 10, 1000], labels=["0〜2cm", "3〜5cm", "6〜10cm", "11cm以上"])
rr = rr[rr.trifecta_payout.notna()]
w("| 風速 | 万舟率 | 件数 |\n|---|---|---|")
for l in labels:
    d = rr[rr.wbin == l]
    w(f"| {l} | {pct((d.trifecta_payout >= 10000).mean())} | {len(d):,} |")
w("\n| 波高 | 万舟率 | 件数 |\n|---|---|---|")
for l in ["0〜2cm", "3〜5cm", "6〜10cm", "11cm以上"]:
    d = rr[rr.wvbin == l]
    w(f"| {l} | {pct((d.trifecta_payout >= 10000).mean())} | {len(d):,} |")

# ---------------------------------------------------------------- 3. 展示
section("3. 展示タイム・スタート展示の影響")
E = B.merge(R[R.ex_time_ok][KEY], on=KEY).copy()
g = E.groupby(KEY)
E["ex_rank"] = g.ex_time.rank(method="min")
E["ex_gap_best"] = E.ex_time - g.ex_time.transform("min")          # 1位との差
E["ex_dev_race"] = E.ex_time - g.ex_time.transform("mean")          # 6艇平均との差
# 場の平均との差：同じ場・同じ月の平均展示タイム
E["ym"] = E.race_date.dt.to_period("M")
E["ex_dev_stadium"] = E.ex_time - E.groupby(["stadium", "ym"]).ex_time.transform("mean")

w("### 3-1. コース別：展示タイム順位ごとの1着率（展示の進入コースで分類）\n")
w("| コース | " + " | ".join(f"{k}位" for k in range(1, 7)) + " |\n|---|" + "---|" * 6)
for c in range(1, 7):
    d = E[E.entry_course == c]
    v = d.groupby("ex_rank").win.mean()
    w(f"| {c} | " + " | ".join(pct(v.get(k)) for k in range(1, 7)) + " |")

w("\n### 3-2. 6艇平均との差（秒）ごとの1着率・3連対率（コース別）\n")
w("マイナス＝6艇平均より速い。\n")
eb = [-1, -0.1, -0.05, -0.02, 0.02, 0.05, 0.1, 5]
el = ["−0.10以下", "−0.10〜−0.05", "−0.05〜−0.02", "±0.02", "+0.02〜+0.05", "+0.05〜+0.10", "+0.10以上"]
E["devbin"] = pd.cut(E.ex_dev_race, eb, labels=el)
for metric, name in [("win", "1着率"), ("top3", "3連対率")]:
    w(f"\n**{name}**\n")
    w("| コース | " + " | ".join(el) + " |\n|---|" + "---|" * len(el))
    for c in range(1, 7):
        d = E[E.entry_course == c]
        v = d.groupby("devbin", observed=False)[metric].mean()
        w(f"| {c} | " + " | ".join(pct(v.get(l)) for l in el) + " |")
w("\n件数: " + ", ".join(f"{l} {int((E.devbin == l).sum()):,}" for l in el))

w("\n### 3-3. 1位の艇が「2位とどれだけ離れているか」と、その艇の1着率\n")
top = E[E.ex_rank == 1].copy()
second = E[E.ex_rank <= 2].groupby(KEY).ex_time.apply(lambda s: np.sort(s.values)[1] if len(s) > 1 else np.nan).rename("t2")
top = top.merge(second.reset_index(), on=KEY)
top["lead"] = top.t2 - top.ex_time
top["leadbin"] = pd.cut(top.lead, [-0.001, 0.0, 0.02, 0.05, 0.1, 5], labels=["同タイム", "0.01〜0.02", "0.03〜0.05", "0.06〜0.10", "0.11以上"])
t = top.pivot_table(index="leadbin", columns="entry_course", values="win", aggfunc="mean", observed=False)
w("| 2位との差 | " + " | ".join(f"{c}コース" for c in range(1, 7)) + " | 件数 |\n|---|" + "---|" * 7)
for l in t.index:
    w(f"| {l} | " + " | ".join(pct(t.loc[l, c]) for c in range(1, 7)) + f" | {int((top.leadbin == l).sum()):,} |")

w("\n### 3-4. 場の平均（同じ場・同じ月）と比べた速さ\n")
w("6艇の中の順位とは別に、そのレース全体が速い・遅いかも見る。1号艇（1コース）について、6艇平均との差を固定して場平均との差で分けた1着率。\n")
d = E[(E.entry_course == 1) & (E.ex_dev_race.abs() <= 0.02)].copy()
d["sbin"] = pd.qcut(d.ex_dev_stadium, 5, labels=["速い", "やや速い", "普通", "やや遅い", "遅い"])
v = d.groupby("sbin", observed=False).win.agg(["mean", "size"])
w("| 場平均との比較（5等分） | 1コース1着率 | 件数 |\n|---|---|---|")
for k, r in v.iterrows():
    w(f"| {k} | {pct(r['mean'])} | {int(r['size']):,} |")

w("\n### 3-5. スタート展示の順位と1着率（コース別）\n")
S = B[B.ex_st.notna()].copy()
S["st_abs"] = S.ex_st.abs()       # フライングはマイナス表記。速さとしては絶対値で比べる
S["st_rank"] = S.groupby(KEY).st_abs.rank(method="min")
w("| コース | " + " | ".join(f"{k}位" for k in range(1, 7)) + " |\n|---|" + "---|" * 6)
for c in range(1, 7):
    v = S[S.entry_course == c].groupby("st_rank").win.mean()
    w(f"| {c} | " + " | ".join(pct(v.get(k)) for k in range(1, 7)) + " |")
w("\nスタート展示でフライング（マイナス）だった艇の1着率: "
  + pct(S[S.ex_st < 0].win.mean()) + f"（{int((S.ex_st < 0).sum()):,}艇） / そうでない艇: " + pct(S[S.ex_st >= 0].win.mean()))

w("\n### 3-6. チルト\n")
t = B.groupby(pd.cut(B.tilt, [-1, -0.5, 0, 0.5, 1, 4], labels=["−0.5", "0", "+0.5", "+1.0", "+1.5以上"]), observed=False)
w("| チルト | 件数 | 1着率 | 3連対率 |\n|---|---|---|---|")
for k, d in t:
    w(f"| {k} | {len(d):,} | {pct(d.win.mean())} | {pct(d.top3.mean())} |")
w("\n（チルトを上げる選手は外のコースが多いので、コースの影響を含んだ数字。モデルではコースと合わせて学習させる）")

# ---------------------------------------------------------------- 4. 選手×コース
section("4. 選手×コース別の成績")
OLD = B[B.race_date < SPLIT]
NEW = B[B.race_date >= SPLIT]

w("### 4-1. 指示書の参考の再現：過去1年半の「2コース1着率」で4グループ → 最近半年の2コース1着率\n")
o = OLD[OLD.course == 2].groupby("racer_number").win.agg(["mean", "size"])
o = o[o["size"] >= 10]
o["grp"] = pd.qcut(o["mean"], 4, labels=["下位", "中下", "中上", "上位"])
nn = NEW[NEW.course == 2].merge(o[["grp"]], left_on="racer_number", right_index=True)
v = nn.groupby("grp", observed=False).win.agg(["mean", "size"])
w("指示書: 7.4% / 11.7% / 16.2% / 20.1%（グループの作り方は推定。過去に10回以上2コースに入った選手で4等分）\n")
w("| グループ | 過去の平均 | 最近半年の実際 | 件数 |\n|---|---|---|---|")
for k, r in v.iterrows():
    w(f"| {k} | {pct(o[o.grp == k]['mean'].mean())} | {pct(r['mean'])} | {int(r['size']):,} |")

w("\n### 4-2. 少ない件数をどこまで信用するか（縮小推定の強さを検証）\n")
w("推定値 ＝（そのコースでの1着数 ＋ k × 事前の値）÷（そのコースの出走数 ＋ k）。\n"
  "事前の値は「そのコースの全国平均 × その選手の全体の強さ（全コースでの1着数÷期待1着数）」。"
  "過去1年半で推定し、最近半年の1着を当てる対数損失が一番小さくなる k を選ぶ。\n")
nat = OLD.groupby("course").win.mean()
for metric in ["win", "top2", "top3"]:
    natm = OLD.groupby("course")[metric].mean()
    exp_ = OLD.course.map(natm)
    strength = (OLD[metric].groupby(OLD.racer_number).sum() + 20 * 1) / (exp_.groupby(OLD.racer_number).sum() + 20)
    rc = OLD.groupby(["racer_number", "course"])[metric].agg(["sum", "size"]).reset_index()
    T = NEW[NEW.course.notna()][["racer_number", "course", metric]].merge(rc, on=["racer_number", "course"], how="left")
    T["sum"] = T["sum"].fillna(0)
    T["size"] = T["size"].fillna(0)
    T["prior"] = (T.course.map(natm) * T.racer_number.map(strength).fillna(1)).clip(0.001, 0.999)
    res = []
    for k in [0.5, 1, 2, 5, 10, 20, 30, 50, 100, 200]:
        p = ((T["sum"] + k * T.prior) / (T["size"] + k)).clip(1e-4, 1 - 1e-4)
        ll = -(T[metric] * np.log(p) + (1 - T[metric]) * np.log(1 - p)).mean()
        res.append((k, ll))
    pn = T.course.map(natm)
    ll_nat = -(T[metric] * np.log(pn) + (1 - T[metric]) * np.log(1 - pn)).mean()
    pp = T.prior
    ll_prior = -(T[metric] * np.log(pp) + (1 - T[metric]) * np.log(1 - pp)).mean()
    best = min(res, key=lambda x: x[1])
    name = {"win": "1着率", "top2": "2連対率", "top3": "3連対率"}[metric]
    w(f"\n**{name}**: 一番良い k = {best[0]}（対数損失 {best[1]:.4f}）。比較：コースの全国平均だけ {ll_nat:.4f}、"
      f"全国平均×選手の強さ {ll_prior:.4f}\n")
    w("| k | " + " | ".join(str(k) for k, _ in res) + " |\n|---|" + "---|" * len(res))
    w("| 対数損失 | " + " | ".join(f"{ll:.4f}" for _, ll in res) + " |")
    if metric == "win":
        kbest = best[0]
        Tw = T.copy()

w(f"\n→ 1着率では k={kbest}：そのコースの出走が {kbest} 回あると、選手自身の成績と事前の値を半々で信用する、という意味。")

w("\n### 4-3. 選手×コースの勝ち方（決まり手の傾向）が続くか\n")
w("過去1年半に3コースで5回以上勝った選手を「まくり型（まくり比率が高い）」と「まくり差し型」に分けて、最近半年の3コースでの勝ち方を比べる。\n")
o = OLD[(OLD.course == 3) & (OLD.win == 1) & OLD.technique.isin([3, 4])].groupby("racer_number").technique.agg(
    makuri=lambda s: (s == 3).mean(), n="size")
o = o[o.n >= 5]
o["type"] = np.where(o.makuri >= 0.6, "まくり型", np.where(o.makuri <= 0.4, "まくり差し型", "中間"))
nn = NEW[(NEW.course == 3) & (NEW.win == 1) & NEW.technique.isin([3, 4])].merge(o[["type"]], left_on="racer_number", right_index=True)
v = nn.groupby("type").technique.agg(makuri=lambda s: (s == 3).mean(), n="size")
w("| 過去の型 | 選手数 | 最近半年の3コース1着のうち、まくりの割合 | 件数 |\n|---|---|---|---|")
for k, r in v.iterrows():
    w(f"| {k} | {int((o.type == k).sum())} | {pct(r.makuri)} | {int(r.n)} |")

w("\n### 4-4. 選手×コースの「2着・3着に残る力」が続くか\n")
w("1コースで負けた時に2・3着に残った割合（過去）で選手を4等分 → 最近半年の同じ割合。\n")
lose = OLD[(OLD.course == 1) & (OLD.win == 0)]
o = lose.groupby("racer_number").top3.agg(["mean", "size"])
o = o[o["size"] >= 8]
o["grp"] = pd.qcut(o["mean"], 4, labels=["下位", "中下", "中上", "上位"])
nn = NEW[(NEW.course == 1) & (NEW.win == 0)].merge(o[["grp"]], left_on="racer_number", right_index=True)
v = nn.groupby("grp", observed=False).top3.agg(["mean", "size"])
w("| グループ | 過去 | 最近半年 | 件数 |\n|---|---|---|---|")
for k, r in v.iterrows():
    w(f"| {k} | {pct(o[o.grp == k]['mean'].mean())} | {pct(r['mean'])} | {int(r['size']):,} |")

# ---------------------------------------------------------------- 5. 進入
section("5. 進入の変化の影響")
P = B[B.ex_course.notna() & B.course.notna()].copy()
races_ok = P.groupby(KEY).size()
w("### 5-1. どのくらい進入が動くか\n")
rc = B.groupby(KEY).apply(lambda d: pd.Series({
    "ex_waku": (d.ex_course == d.boat).all() if d.ex_course.notna().all() else np.nan,
    "real_waku": (d.course == d.boat).all() if d.course.notna().all() else np.nan,
    "ex_eq_real": (d.ex_course == d.course).all() if (d.ex_course.notna().all() and d.course.notna().all()) else np.nan,
}))
w(f"- 展示が枠なりだったレース: {pct(rc.ex_waku.mean())}")
w(f"- 本番が枠なりだったレース: {pct(rc.real_waku.mean())}")
w(f"- 展示と本番の進入が完全に同じレース: {pct(rc.ex_eq_real.mean())}")
w(f"- 艇ごとに見て、展示と本番でコースが違った艇: {pct((P.ex_course != P.course).mean())}")
rc2 = rc.reset_index().merge(R[KEY], on=KEY)
v = rc2.groupby("stadium").ex_waku.mean().sort_values()
w("\n場ごとの「展示が枠なりでない」割合（多い順に5場）: " + "、".join(f"{sname(s)} {pct(1 - x)}" for s, x in v.head(5).items()))
w("\n場ごとの「展示と本番が違う」割合（多い順に5場）: " + "、".join(
    f"{sname(s)} {pct(1 - x)}" for s, x in rc2.groupby("stadium").ex_eq_real.mean().sort_values().head(5).items()))

w("\n### 5-2. 前づけ（枠より内のコースに入る）しやすい選手\n")
P["move"] = P.boat - P.course   # プラス＝枠より内に入った
mv = OLD.assign(mv=OLD.boat - OLD.course)
mv = mv[mv.course.notna() & (mv.boat >= 3)]
o = mv.groupby("racer_number").agg(n=("mv", "size"), inrate=("mv", lambda s: (s > 0).mean()))
o = o[o.n >= 30]
w(f"3〜6号艇の時に枠より内に入った割合（過去1年半、30回以上の選手 {len(o):,}人）: 中央値 {pct(o.inrate.median())}、"
  f"上位10% {pct(o.inrate.quantile(0.9))}、上位1% {pct(o.inrate.quantile(0.99))}\n")
o["grp"] = pd.qcut(o.inrate.rank(method="first"), 4, labels=["下位", "中下", "中上", "上位"])
nn = NEW.assign(mv=NEW.boat - NEW.course)
nn = nn[nn.course.notna() & (nn.boat >= 3)].merge(o[["grp", "inrate"]], left_on="racer_number", right_index=True)
v = nn.groupby("grp", observed=False).agg(past=("inrate", "mean"), now=("mv", lambda s: (s > 0).mean()), n=("mv", "size"))
w("| 過去の前づけ率で4等分 | 過去 | 最近半年 | 件数 |\n|---|---|---|---|")
for k, r in v.iterrows():
    w(f"| {k} | {pct(r.past)} | {pct(r.now)} | {int(r.n):,} |")

w("\n### 5-3. 動いた時に成績は上がるか下がるか（本番の進入で集計）\n")
w("同じ枠番で比べる。「枠なり」＝枠番どおりのコース、「内へ」＝枠より内に入った（前づけ）、「外へ」＝押し出されて外になった。\n")
P["mvtype"] = np.select([P.move > 0, P.move < 0], ["内へ", "外へ"], "枠なり")
w("| 枠番 | 枠なり 1着率 / 3連対率 | 内へ 1着率 / 3連対率（件数） | 外へ 1着率 / 3連対率（件数） |\n|---|---|---|---|")
for b in range(1, 7):
    d = P[P.boat == b]
    cells = []
    for t in ["枠なり", "内へ", "外へ"]:
        x = d[d.mvtype == t]
        cells.append("-" if len(x) < 50 else f"{pct(x.win.mean())} / {pct(x.top3.mean())}" + ("" if t == "枠なり" else f"（{len(x):,}）"))
    w(f"| {b} | " + " | ".join(cells) + " |")

w("\n同じコースで比べる（そのコースに枠なりで入った艇 と 外の枠から前づけしてきた艇 と 内の枠から押し出されてきた艇）。\n")
w("| コース | 枠なりで入った | 外の枠から前づけ（件数） | 内の枠から押し出され（件数） |\n|---|---|---|---|")
for c in range(1, 7):
    d = P[P.course == c]
    cells = []
    for t in ["枠なり", "内へ", "外へ"]:
        x = d[d.mvtype == t]
        cells.append("-" if len(x) < 50 else f"{pct(x.win.mean())} / {pct(x.top3.mean())}" + ("" if t == "枠なり" else f"（{len(x):,}）"))
    w(f"| {c} | " + " | ".join(cells) + " |")

w("\n### 5-4. 誰かが前づけしたレースの、他の艇への影響\n")
anyin = P.groupby(KEY).move.apply(lambda s: (s > 0).any()).rename("anyin")
P2 = P.merge(anyin.reset_index(), on=KEY)
w("| 枠番 | 前づけなしのレースで（枠なりの艇） | 前づけがあったレースで、自分は枠なり |\n|---|---|---|")
for b in range(1, 7):
    a = P2[(P2.boat == b) & ~P2.anyin & (P2.mvtype == "枠なり")]
    c_ = P2[(P2.boat == b) & P2.anyin & (P2.mvtype == "枠なり")]
    w(f"| {b} | {pct(a.win.mean())} / {pct(a.top3.mean())} | {pct(c_.win.mean())} / {pct(c_.top3.mean())}（{len(c_):,}） |")

w("\n### 5-5. 展示の進入は本番をどれくらい当てるか\n")
w(f"展示と本番のコースが一致した艇: {pct((P.ex_course == P.course).mean())}。"
  f"展示で枠なりでなかった艇だけに限ると: {pct((P[P.ex_course != P.boat].ex_course == P[P.ex_course != P.boat].course).mean())}")

print("\n".join(out))
