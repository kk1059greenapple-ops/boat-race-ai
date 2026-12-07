"""オリジナル展示の分析（指示書 4.2・第13章）。集まった分（data/nightly/*/*/original.parquet）だけで集計する。

使い方: .venv/bin/python scripts/phase8_original_analysis.py > reports/phase8_original_tables.md
結果（着順・本番の進入・決まり手）は data/processed/（Boatrace Open API）から取る。
空の値は空のまま。順位・差・平均との差は、そのレースで値がある艇どうしだけで出す（第13章）。
"""
import glob
import itertools
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from boatrace_ai.codes import STADIUMS, TECHNIQUE  # noqa: E402
from boatrace_ai.dataset import KEY, load_clean  # noqa: E402

NIGHTLY = os.environ.get("BOATRACE_NIGHTLY_DIR", os.path.join(ROOT, "data", "nightly"))
ITEMS = [("ot_isshu", "1周"), ("ot_hanshu", "半周"), ("ot_mawariashi", "回り足"), ("ot_chokusen", "直線"), ("ex_time", "展示")]
NAME = dict(ITEMS)
out = []
w = out.append


def pct(x, d=1):
    return "-" if pd.isna(x) else f"{100 * x:.{d}f}%"


def pp(x, d=1):
    return "-" if pd.isna(x) else f"{100 * x:+.{d}f}pt"


def sname(s):
    return STADIUMS[int(s)][0]


# ---------------------------------------------------------------- データ
fs = sorted(glob.glob(os.path.join(NIGHTLY, "*", "*", "original.parquet")))
O = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
O["race_date"] = pd.to_datetime(O.race_date)
for c, _ in ITEMS:
    O[c] = pd.to_numeric(O[c], errors="coerce")
R, B = load_clean()
res = B[KEY + ["boat", "course", "place", "racer_number"]].merge(R[KEY + ["technique"]], on=KEY)
D = O.merge(res, on=KEY + ["boat"], how="inner")
D = D[D.place.notna() & D.course.notna()].copy()
D["course"] = D.course.astype(int)
D["win"] = (D.place == 1).astype(int)
D["top3"] = (D.place <= 3).astype(int)
races = D.drop_duplicates(KEY)
w("# オリジナル展示の分析（途中経過）\n")
w(f"- 対象：{D.race_date.min().date()}〜{D.race_date.max().date()} のうち、オリジナル展示を取れた日（{D.race_date.nunique()}日・"
  f"{len(races):,}レース・{len(D):,}艇）。結果は Boatrace Open API。")
w("- 1年分の一部だけの集計なので、場ごと・コースごとの数字は件数が少なく、ぶれが大きい。**傾向を見るための途中経過**で、予想への組み込みは1年分がそろってから決める。\n")

# ---------------------------------------------------------------- 第13章：場ごとのそろい具合
w("## 1. 場ごとのそろい具合（第13章）\n")
st = O.drop_duplicates(KEY).groupby("stadium").original_status.value_counts(normalize=True).unstack(fill_value=0)
cols = list(st.columns)
w("| 場 | レース数 | " + " | ".join(cols) + " |\n|---|---|" + "---|" * len(cols))
n_by = O.drop_duplicates(KEY).groupby("stadium").size()
for s, r in st.iterrows():
    w(f"| {sname(s)} | {n_by[s]:,} | " + " | ".join(pct(r[c], 0) for c in cols) + " |")

# ---------------------------------------------------------------- 特徴量（値がある艇どうしだけ）
g = D.groupby(KEY)
for c, nm in ITEMS:
    v = D[c]
    D[f"{c}_rank"] = g[c].rank(method="min")                                   # 小さい（速い）ほど1位
    D[f"{c}_dmean"] = v - g[c].transform("mean")                               # レースの平均との差（マイナス＝速い）
    best = g[c].transform("min")
    second = g[c].transform(lambda s: s.nsmallest(2).iloc[-1] if s.notna().sum() >= 2 else np.nan)
    D[f"{c}_gap"] = np.where(v == best, v - second, v - best)                  # 1位は2位との差（マイナス）、他は1位との差
    sm = D.groupby(["stadium"])[c].transform("mean")                           # 場ごと・項目ごとの平均
    D[f"{c}_dstad"] = v - sm
    # その選手の普段（同じ項目の「場の平均との差」の、このレース以外の平均）との比べ
    tot = D.groupby("racer_number")[f"{c}_dstad"].transform("sum")
    cnt = D.groupby("racer_number")[f"{c}_dstad"].transform("count")
    own = (tot - D[f"{c}_dstad"].fillna(0)) / (cnt - D[f"{c}_dstad"].notna().astype(int))
    D[f"{c}_dself"] = np.where(cnt - D[f"{c}_dstad"].notna().astype(int) >= 3, D[f"{c}_dstad"] - own, np.nan)

# ---------------------------------------------------------------- 4.2-1/2：項目ごとの効き方
w("\n## 2. 項目ごとの効き方（4.2 の1・2）\n")
w("### 2-1. 6艇の中の順位ごとの1着率・3連対率（値がある艇どうしの順位）\n")
w("| 項目 | 件数 | 1位 | 2位 | 3位 | 4位 | 5位 | 6位 | 3連対率 1位 / 6位 |\n|---|---|---|---|---|---|---|---|---|")
for c, nm in ITEMS:
    x = D[D[f"{c}_rank"].notna()]
    if len(x) < 100:
        continue
    t = x.groupby(f"{c}_rank").agg(win=("win", "mean"), top3=("top3", "mean"))
    cells = [pct(t.win.get(k)) for k in range(1, 7)]
    w(f"| {nm} | {len(x):,} | " + " | ".join(cells) + f" | {pct(t.top3.get(1))} / {pct(t.top3.get(6))} |")

w("\n### 2-2. 0.1秒速いと、1着率・3連対率がどれだけ上がるか\n")
w("コースの違いを除くため、「本番のコース」と一緒に入れたロジスティック回帰で、各指標が0.1秒速い（小さい）時の変化を、"
  "全体の平均の所で出した（平均限界効果）。展示タイムは参考。\n")
w("| 項目 | 指標 | 件数 | 1着率 | 3連対率 |\n|---|---|---|---|---|")
LABEL = {"dmean": "レースの平均との差", "dstad": "場の平均との差", "gap": "他艇との差（1位は2位との差）", "dself": "その選手の普段との差"}


def effect(x, col, y):
    X = pd.get_dummies(x.course.astype(str), prefix="c").astype(float)
    X["v"] = -x[col] / 0.1                     # 0.1秒速い＝+1
    m = LogisticRegression(C=1e4, max_iter=2000).fit(X, x[y])
    p = m.predict_proba(X)[:, 1]
    return float((p * (1 - p)).mean() * m.coef_[0][-1])


EFF = {}
for c, nm in ITEMS:
    for k in ["dmean", "dstad", "gap", "dself"]:
        x = D[D[f"{c}_{k}"].notna()]
        if len(x) < 300:
            continue
        e1, e3 = effect(x, f"{c}_{k}", "win"), effect(x, f"{c}_{k}", "top3")
        EFF[(c, k)] = (e1, e3)
        w(f"| {nm} | {LABEL[k]} | {len(x):,} | {pp(e1)} | {pp(e3)} |")

# ---------------------------------------------------------------- 4.2-3：場ごと・コースごとにどれが効くか
w("\n## 3. どの項目が一番効くか（4.2 の3）\n")
w("比べ方：1着を「コースだけ」で予想した時と、「コース＋その項目のレース平均との差」で予想した時の、予想の外れ具合（対数損失）の減り方。"
  "大きいほどよく効く。どの項目も値があるレースだけで比べる（直線なしの場は直線を除く）。\n")


def gain(x, col):
    X0 = pd.get_dummies(x.course.astype(str)).astype(float)
    m0 = LogisticRegression(C=1e4, max_iter=2000).fit(X0, x.win)
    X1 = X0.assign(v=x[col].values)
    m1 = LogisticRegression(C=1e4, max_iter=2000).fit(X1, x.win)
    return log_loss(x.win, m0.predict_proba(X0)[:, 1]) - log_loss(x.win, m1.predict_proba(X1)[:, 1])


main_items = [(c, nm) for c, nm in ITEMS if c != "ot_hanshu"]
w("### 3-1. 場ごと\n")
w("| 場 | レース数 | " + " | ".join(nm for _, nm in main_items) + " | 一番効く項目 |\n|---|---|" + "---|" * (len(main_items) + 1))
for s, x in D.groupby("stadium"):
    nr = x.drop_duplicates(KEY).shape[0]
    gs = {}
    for c, nm in main_items:
        y = x[x[f"{c}_dmean"].notna()]
        if y.drop_duplicates(KEY).shape[0] >= 30:
            gs[nm] = gain(y, f"{c}_dmean")
    best = max(gs, key=gs.get) if gs else "-"
    w(f"| {sname(s)} | {nr:,} | " + " | ".join(f"{1000 * gs[nm]:.1f}" if nm in gs else "−" for _, nm in main_items) + f" | {best} |")
w("\n（数字は対数損失の減り×1000。30レース未満の場・値が無い項目は「−」）\n")

w("### 3-2. コースごと（その項目で6艇中1位だった艇の1着率 ÷ そのコース全体の1着率）\n")
w("| コース | 全体の1着率 | " + " | ".join(f"{nm}1位" for _, nm in main_items) + " |\n|---|---|" + "---|" * len(main_items))
for k, x in D.groupby("course"):
    base = x.win.mean()
    cells = []
    for c, nm in main_items:
        y = x[x[f"{c}_rank"] == 1]
        cells.append(f"{pct(y.win.mean())}（×{y.win.mean() / base:.2f}）" if len(y) >= 50 else "−")
    w(f"| {k} | {pct(base)} | " + " | ".join(cells) + " |")

# ---------------------------------------------------------------- 4.2-4：決まり手
w("\n## 4. 決まり手との関係（4.2 の4）\n")
w("2〜6コースから1着になった艇について、その項目で6艇中1位だったかどうかで、決まり手の割合を比べる。\n")
wn = D[(D.win == 1) & (D.course >= 2) & D.technique.isin([2, 3, 4])]
tech_names = {2: "差し", 3: "まくり", 4: "まくり差し"}
w("| 項目 | 6艇中1位だった時（件数）：差し / まくり / まくり差し | それ以外（件数）：差し / まくり / まくり差し |\n|---|---|---|")
for c, nm in main_items:
    a, b = wn[wn[f"{c}_rank"] == 1], wn[wn[f"{c}_rank"] > 1]
    if len(a) < 30:
        continue
    fa = a.technique.value_counts(normalize=True)
    fb = b.technique.value_counts(normalize=True)
    w(f"| {nm} | ({len(a)}) " + " / ".join(pct(fa.get(t, 0)) for t in tech_names) +
      f" | ({len(b)}) " + " / ".join(pct(fb.get(t, 0)) for t in tech_names) + " |")

# ---------------------------------------------------------------- 4.2-5：SUM理論
w("\n## 5. SUM理論（4.2 の5）\n")
w("2項目を足した合算値を、そのレースの値がある艇の平均と比べた差（マイナス＝速い）。"
  "全6通りの組み合わせで、その差と着順の順位相関（スピアマン。プラスが大きいほど「速い艇ほど上の着順」。差がマイナス＝速い、着順は1が一番上なので、効く時はプラスになる）を出した。"
  "1周の無い場（半周の場）は1周の代わりに半周を使わず、その組み合わせを除く（1周と半周は混ぜない）。\n")
sum_items = [("ot_isshu", "1周"), ("ot_mawariashi", "回り足"), ("ot_chokusen", "直線"), ("ex_time", "展示")]
pairs = list(itertools.combinations(sum_items, 2))
for (a, an), (b, bn) in pairs:
    s = D[a] + D[b]
    D[f"sum_{a}_{b}"] = s - s.groupby([D[k] for k in KEY]).transform("mean")


def corr(x, col):
    y = x[[col, "place"]].dropna()
    return y[col].corr(y.place, method="spearman") if len(y) >= 60 else np.nan


hdr = " | ".join(f"{an}＋{bn}" for (a, an), (b, bn) in pairs)
w("### 5-1. 場ごと\n")
w(f"| 場 | {hdr} | 一番効く組み合わせ |\n|---|" + "---|" * (len(pairs) + 1))
for s, x in D.groupby("stadium"):
    cs = {f"{an}＋{bn}": corr(x, f"sum_{a}_{b}") for (a, an), (b, bn) in pairs}
    ok = {k: v for k, v in cs.items() if not pd.isna(v)}
    best = max(ok, key=ok.get) if ok else "-"
    w(f"| {sname(s)} | " + " | ".join("−" if pd.isna(v) else f"{v:.3f}" for v in cs.values()) + f" | {best} |")
w("\n### 5-2. 枠（艇番）ごと\n")
w(f"| 枠 | {hdr} | 一番効く組み合わせ |\n|---|" + "---|" * (len(pairs) + 1))
for k, x in D.groupby("boat"):
    cs = {f"{an}＋{bn}": corr(x, f"sum_{a}_{b}") for (a, an), (b, bn) in pairs}
    ok = {kk: v for kk, v in cs.items() if not pd.isna(v)}
    best = max(ok, key=ok.get) if ok else "-"
    w(f"| {k} | " + " | ".join("−" if pd.isna(v) else f"{v:.3f}" for v in cs.values()) + f" | {best} |")
fk = D[D.stadium == 22]
if len(fk):
    w("\n参考：福岡の枠ごと（舟券太郎氏「福岡は1号艇と4号艇が重要」）\n")
    w(f"| 枠 | {hdr} |\n|---|" + "---|" * len(pairs))
    for k, x in fk.groupby("boat"):
        w(f"| {k} | " + " | ".join("−" if pd.isna(v) else f"{v:.3f}" for v in
                                   [corr(x, f"sum_{a}_{b}") for (a, an), (b, bn) in pairs]) + " |")

# ---------------------------------------------------------------- 第13章：そろっている日と半周・欠けの日
w("\n## 6. そろっている日と、半周・欠けの日の違い（第13章）\n")
w("展示タイムで6艇中1位だった艇の1着率を、そのレースのオリジナル展示の状態ごとに比べる（強風で半周になった日は展示の信頼度が下がるのか）。\n")
w("| 状態 | レース数 | 展示1位の1着率 | 1周1位の1着率 | 半周1位の1着率 | 回り足1位の1着率 |\n|---|---|---|---|---|---|")
for s, x in D.groupby("original_status"):
    nr = x.drop_duplicates(KEY).shape[0]

    def r1(c):
        y = x[x[f"{c}_rank"] == 1]
        return pct(y.win.mean()) + f"（{len(y)}）" if len(y) >= 20 else "−"
    w(f"| {s} | {nr:,} | {r1('ex_time')} | {r1('ot_isshu')} | {r1('ot_hanshu')} | {r1('ot_mawariashi')} |")
w("\n（かっこ内は件数。20件未満は「−」）")
print("\n".join(out))
