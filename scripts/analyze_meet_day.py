"""開催場ごと・節の何日目ごとの万舟率（2024-12〜2026-12-06）。何日目は、同じ場・同じタイトルの続いた日から数える。優勝戦の日は「最終日」。
使い方: .venv/bin/python scripts/analyze_meet_day.py
"""
import pandas as pd, numpy as np
R = pd.read_parquet("/Users/katokazuya/Documents/boat-race-ai/data/processed/races.parquet")
R = R[R.trifecta_payout.notna() & (R.race_date <= "2026-12-06")].copy()
R["man"] = R.trifecta_payout >= 10000
D = R.groupby(["stadium", "race_date"]).agg(title=("title", "first"), final=("subtitle", lambda s: s.str.contains("優勝戦", na=False).any())).reset_index()
D = D.sort_values(["stadium", "race_date"])
new = (D.stadium != D.stadium.shift()) | (D.title != D.title.shift()) | ((D.race_date - D.race_date.shift()).dt.days > 2)
D["meet"] = new.cumsum()
first, last = R.race_date.min(), R.race_date.max()
M = D.groupby("meet").agg(start=("race_date", "min"), end=("race_date", "max"), n=("race_date", "size"), fin=("final", "any"))
ok = M[(M.start > first) & M.fin].index   # データの最初で途中から始まる節・優勝戦が無い（途中まで）の節は除く
D = D[D.meet.isin(ok)].copy()
D["day"] = (D.race_date - D.meet.map(M.start)).dt.days + 1
D["len"] = D.meet.map(M.end - M.start).dt.days + 1
D["is_final"] = D.race_date == D.meet.map(M.end)
X = R.merge(D[["stadium", "race_date", "day", "len", "is_final"]], on=["stadium", "race_date"])
print("期間", X.race_date.min().date(), "〜", X.race_date.max().date(), "レース", len(X), "節", len(ok), "全体万舟率 %.1f%%" % (100 * X.man.mean()))
print("節の長さ", X.drop_duplicates(["stadium","race_date"]).groupby("len").size().to_dict())

# ---- 場ごと・何日目ごとの集計
from scipy.stats import chi2_contingency
NAME = "桐生 戸田 江戸川 平和島 多摩川 浜名湖 蒲郡 常滑 津 三国 びわこ 住之江 尼崎 鳴門 丸亀 児島 宮島 徳山 下関 若松 芦屋 福岡 唐津 大村".split()
X = X
X["d"] = np.where(X.is_final, "最終日", X.day.clip(upper=6).map(lambda v: "初日" if v == 1 else f"{v}日目"))
X.loc[X.is_final & (X.len <= 1), "d"] = "最終日"
order = ["初日", "2日目", "3日目", "4日目", "5日目", "6日目", "最終日"]
allr = X.groupby("d").man.agg(["mean", "size"]).reindex(order)
print("全場", " ".join(f"{d}:{r['mean']:.1%}({int(r['size'])})" for d, r in allr.iterrows()))
rk = X.groupby("stadium").man.agg(["mean", "size"]).sort_values("mean", ascending=False)
pay = X[X.man].groupby("stadium").trifecta_payout.median()
print("\nランキング")
for i, (s, r) in enumerate(rk.iterrows(), 1):
    print(i, NAME[s - 1], f"{r['mean']:.1%}", int(r["size"]))
print("\n場ごと（何日目）")
T = X.groupby(["stadium", "d"]).man.agg(["mean", "size"])
for s in rk.index:
    t = T.loc[s].reindex(order)
    g = X[X.stadium == s]
    p = chi2_contingency(pd.crosstab(g.d, g.man))[1]
    tt = t[t["size"] >= 100]
    best, worst = tt["mean"].idxmax(), tt["mean"].idxmin()
    print(NAME[s - 1], " ".join(f"{d}:{r['mean']:.1%}" if r['size'] >= 100 else f"{d}:-" for d, r in t.iterrows()),
          f"| 最多 {best} {tt.loc[best,'mean']:.1%} 最少 {worst} {tt.loc[worst,'mean']:.1%} p={p:.3f}")
