"""指示書 3.6 の「確認用の数字」を取り込んだデータで再現する。

使い方: .venv/bin/python scripts/check_numbers.py > reports/phase1_check_numbers.md
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from boatrace_ai.codes import STADIUMS, TECHNIQUE  # noqa: E402

P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "processed")
R = pd.read_parquet(os.path.join(P, "races.parquet"))
B = pd.read_parquet(os.path.join(P, "boats.parquet"))
O = pd.read_parquet(os.path.join(P, "odds_trifecta.parquet"))
K = ["race_date", "stadium", "race_number"]


def pct(x):
    return f"{100 * x:.1f}%"


out = []
w = out.append

w("# フェーズ1 確認用の数字（指示書 3.6 との比較）\n")
w(f"期間: {R.race_date.min().date()} 〜 {R.race_date.max().date()}\n")
w("| 項目 | 指示書 | 今回 |\n|---|---|---|")
w(f"| 結果のあるレース（記録数） | 約 113,880 | {len(R):,} |")
w(f"| うち着順のあるレース（中止を除く） | - | {(R.n_finished > 0).sum():,} |")
w(f"| 3連単払戻があるレース | 約 112,310 | {R.trifecta_payout.notna().sum():,} |")

# 1着艇（同着は1着が2艇。どちらも数える）
win = B[B.place == 1].merge(R[K + ["technique", "wind"]], on=K)
races_w = win[K].drop_duplicates().shape[0]

w("\n## 進入コース別1着率（全国）\n")
exp = {1: 55.2, 2: 13.4, 3: 12.9, 4: 10.4, 5: 6.1, 6: 1.9}
w("| コース | 指示書 | 今回 |\n|---|---|---|")
cr = win.course.value_counts() / races_w
for c in range(1, 7):
    w(f"| {c} | {exp[c]}% | {pct(cr.get(c, 0))} |")

w("\n## 1コース1着率（場別）\n")
c1 = B[(B.course == 1)].merge(R[K + ["n_place1"]], on=K)
c1 = c1[c1.n_place1 > 0]
s = c1.groupby("stadium").apply(lambda d: (d.place == 1).mean()).sort_values()
w("指示書: 最低 戸田 42.6%、最高 徳山 62.1%\n")
w(f"今回: 最低 {STADIUMS[s.index[0]][0]} {pct(s.iloc[0])}、最高 {STADIUMS[s.index[-1]][0]} {pct(s.iloc[-1])}\n")
w("| 場 | 1コース1着率 |\n|---|---|")
for st, v in s.items():
    w(f"| {STADIUMS[st][0]} | {pct(v)} |")

w("\n## 万舟率（3連単1万円以上）\n")
rp = R[R.trifecta_payout.notna()]
man = rp.trifecta_payout >= 10000
ms = rp.assign(m=man).groupby("stadium").m.mean().sort_values()
w(f"指示書: 全国 16.5%、場別 福岡 14.3%〜鳴門 19.6%\n")
w(f"今回: 全国 {pct(man.mean())}、場別 {STADIUMS[ms.index[0]][0]} {pct(ms.iloc[0])}〜{STADIUMS[ms.index[-1]][0]} {pct(ms.iloc[-1])}\n")

w("\n## 1号艇の展示タイム順位 → 1号艇1着率\n")
okr = R[R.ex_time_ok & (R.n_place1 > 0)][K]
bb = B.merge(okr, on=K)
bb["ex_rank"] = bb.groupby(K).ex_time.rank(method="min")
b1 = bb[bb.boat == 1]
t = b1.groupby("ex_rank").apply(lambda d: (d.place == 1).mean())
w("指示書: 1位→62.1%、6位→43.2%（同タイムは上の順位にそろえた）\n")
w("| 順位 | 1着率 | 件数 |\n|---|---|---|")
for k, v in t.items():
    w(f"| {int(k)} | {pct(v)} | {(b1.ex_rank == k).sum():,} |")

w("\n## 1号艇の勝率順位（6人中） → 1号艇1着率\n")
okr = R[R.n_place1 > 0][K]
bb = B.merge(okr, on=K)
bb["wr_rank"] = bb.groupby(K).nat_win_rate.rank(method="min", ascending=False)
b1 = bb[bb.boat == 1]
t = b1.groupby("wr_rank").apply(lambda d: (d.place == 1).mean())
w("指示書: 1位→73.3%、6位→32.4%\n")
w("| 順位 | 1着率 | 件数 |\n|---|---|---|")
for k, v in t.items():
    w(f"| {int(k)} | {pct(v)} | {(b1.wr_rank == k).sum():,} |")

w("\n## 1着の内訳（コース×決まり手、1着の出たレースに対する割合）\n")
ct = win.dropna(subset=["technique"]).groupby(["course", "technique"]).size() / races_w
ct = ct.sort_values(ascending=False).head(8)
w("指示書: 1コース逃げ 52.6%、2コース差し 8.3%、3コースまくり 5.3%、4コースまくり 4.9%、3コースまくり差し 4.8%\n")
w("| コース | 決まり手 | 割合 |\n|---|---|---|")
for (c, tq), v in ct.items():
    w(f"| {int(c)} | {TECHNIQUE[int(tq)]} | {pct(v)} |")

w("\n## 決まり手別の2着のコース\n")
sec = B[B.place == 2][K + ["course"]].rename(columns={"course": "c2"})
wc = win[K + ["course", "technique"]].rename(columns={"course": "c1"}).merge(sec, on=K)
w("| 1着 | 指示書 | 今回（2着のコース：割合） |\n|---|---|---|")
cases = [(1, 1, "2コース34% / 3コース29% / 4コース19%"), (2, 2, "1コース61%"),
         (2, 3, "1コース11%（3コース37%、4コース27%）"), (3, 4, "1コース63%"),
         (3, 3, "4コース28%（最多）"), (4, 3, "5コース34%（最多）")]
for c1_, tq, e in cases:
    d = wc[(wc.c1 == c1_) & (wc.technique == tq)]
    v = d.c2.value_counts(normalize=True)
    w(f"| {c1_}コース{TECHNIQUE[tq]}（{len(d):,}件） | {e} | " +
      " / ".join(f"{int(k)}コース{pct(x)}" for k, x in v.head(4).items()) + " |")

w("\n## 風速別の1コース逃げ率\n")
rr = R[R.n_place1 > 0].copy()
c1w = win[win.course == 1][K + ["technique"]].assign(nige=lambda d: d.technique == 1)
rr = rr.merge(c1w[K + ["nige"]], on=K, how="left")
rr["nige"] = rr.nige.fillna(False).astype(bool)
w("指示書: 0〜2m 54.3% → 7m以上 45.4%（直前情報の風速で集計すると一致する）\n")
w("| 風速 | 直前情報の風速で | 件数 | 結果の風速で | 件数 |\n|---|---|---|---|---|")
labels = ["0〜2m", "3〜4m", "5〜6m", "7m以上"]
ts = [rr.groupby(pd.cut(rr[c], [-0.1, 2, 4, 6, 100], labels=labels), observed=True).nige.agg(["mean", "size"])
      for c in ["pv_wind", "wind"]]
for k in labels:
    a, b = ts[0].loc[k], ts[1].loc[k]
    w(f"| {k} | {pct(a['mean'])} | {int(a['size']):,} | {pct(b['mean'])} | {int(b['size']):,} |")

w("\n## 3連単オッズの払戻率（turnmark、2026年）\n")
inv = O.assign(i=1 / O.odds.where(O.odds > 0)).groupby(K).i.sum()
w(f"指示書: 74.8%\n")
w(f"今回: レースごとの Σ(1/オッズ) の中央値 {inv.median():.4f} → 払戻率 {pct(1 / inv.median())}（{len(inv):,} レース）\n")

print("\n".join(out))
