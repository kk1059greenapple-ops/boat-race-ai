"""月に1回の再学習と、答え合わせ・補正のやり直し（指示書 4.4・第8章の4）。

前提：scripts/fetch_history.sh と python -m boatrace_ai.ingest で過去データを最新にしてある。
期間（フェーズ3と同じ考え方を、最新の日に合わせてずらす）：
  補正の期間     ＝ 最新の日までの直近6か月（学習に使わない）
  早期終了の確認 ＝ その前の2か月
  学習           ＝ それより前、2024-12-01 から
やること：
  1. 学習し直して models/phase3_model.pkl を置き換える
  2. 補正の期間で、120通りの補正（べき乗の a）と万舟確率の補正（ロジスティック）をやり直し、config/settings.json に書く
  3. 5段階の区切りは設定ファイルの固定の値のまま。補正の期間での各段階の割合と実際の万舟率を報告に書いて確認する
  4. 過去成績のスナップショットを作り直す（scripts/build_app_assets.py）
  5. 場ごとの1号艇の1着率の補正（models/stadium_adjust.json）を、新しいAIで決め直す（古いAIの補正を残すと二重に直してしまう）
  6. reports/monthly/YYYY-MM.md に結果を書く
使い方: .venv/bin/python scripts/monthly_retrain.py [--until YYYY-MM-DD]
"""
import argparse, datetime as dt, json, os, pickle, subprocess, sys, time
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from boatrace_ai.dataset import KEY  # noqa: E402
from boatrace_ai import stadium_adjust as SA  # noqa: E402
from boatrace_ai.model import RaceModel  # noqa: E402
from boatrace_ai.nightly import JST  # noqa: E402
from build_features import build_features  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--until", default=(dt.datetime.now(JST).date() - dt.timedelta(days=1)).isoformat())
until = pd.Timestamp(ap.parse_args().until)
T2 = until + pd.Timedelta(days=1) - pd.DateOffset(months=6)    # 補正の期間の始まり
T1 = T2 - pd.DateOffset(months=2)                               # 早期終了の確認の始まり
lines = []
w = lines.append
pct = lambda x: "-" if pd.isna(x) else f"{100 * x:.1f}%"   # noqa: E731

t0 = time.time()
X = build_features(until)
tr, va, ca = X[X.race_date < T1], X[(X.race_date >= T1) & (X.race_date < T2)], X[X.race_date >= T2]
w(f"# 月1回の再学習（{dt.datetime.now(JST):%Y-%m-%d}）\n")
w(f"- データの最終日：{until.date()}")
w(f"- 学習：〜{(T1 - pd.Timedelta(days=1)).date()}（{tr[KEY].drop_duplicates().shape[0]:,}レース）／"
  f"早期終了の確認：{T1.date()}〜{(T2 - pd.Timedelta(days=1)).date()}／補正の期間：{T2.date()}〜{until.date()}"
  f"（{ca[KEY].drop_duplicates().shape[0]:,}レース）\n")
m = RaceModel().fit(tr, va)

# 補正の期間に予想をかける
out = []
races = ca[KEY].drop_duplicates()
for i in range(0, len(races), 1500):
    Xi = ca.merge(races.iloc[i:i + 1500], on=KEY)
    c = m.predict_combos(Xi)
    c["q"] = m.predict_q(Xi, c)
    out.append(c)
C = pd.concat(out)
act = ca[ca.place <= 3].pivot_table(index=KEY, columns="place", values="boat", aggfunc="first").dropna()
act.columns = ["a1", "a2", "a3"]
C = C.merge(act.astype(int).reset_index(), on=KEY)
C["hit"] = ((C.b1 == C.a1) & (C.b2 == C.a2) & (C.b3 == C.a3)).astype(int)
C["rid"] = C.groupby(KEY).ngroup()


def power_norm(df, a):
    p = df.prob.values ** a
    return p / pd.Series(p).groupby(df.rid.values).transform("sum").values


def ll(df, p):
    return -np.log(np.clip(p[df.hit.values == 1], 1e-12, 1)).mean()


a = minimize_scalar(lambda a: ll(C, power_norm(C, a)), bounds=(0.5, 2), method="bounded").x
C["p"] = power_norm(C, a)
settings_path = os.path.join(ROOT, "config", "settings.json")
S = json.load(open(settings_path, encoding="utf-8"))
w("## 1. 120通りの確率の補正\n")
w(f"べき乗補正 a：{S['combo_calibration']['a']} → **{a:.4f}**（補正の期間の対数損失 補正なし {ll(C, C.prob.values):.4f} → 補正後 {ll(C, C.p.values):.4f}）\n")
cb = [0, .002, .005, .01, .02, .03, .05, .075, .1, .15, .2, .3, 1.01]
t = C.assign(band=pd.cut(C.p, cb)).groupby("band", observed=True).agg(n=("hit", "size"), pred=("p", "mean"), real=("hit", "mean"))
w("| 目の確率の帯 | 目の数 | 予想の平均 | 実際に来た割合 |\n|---|---|---|---|")
for k, r in t.iterrows():
    w(f"| {k.left * 100:.1f}〜{min(k.right, 1) * 100:.1f}% | {int(r.n):,} | {100 * r.pred:.2f}% | {100 * r.real:.2f}% |")
win = C.groupby(["rid", "b1"]).agg(p=("p", "sum"), y=("hit", "sum")).reset_index()
fav = win.loc[win.groupby("rid").p.idxmax()]
w(f"\n本命（1着確率が一番高い艇）の1着率：予想 {pct(fav.p.mean())} / 実際 {pct(fav.y.mean())}\n")

# 万舟確率
C["pq"] = C.p * C.q
M = C.groupby(KEY).pq.sum().rename("raw").reset_index().merge(ca.drop_duplicates(KEY)[KEY + ["trifecta_payout"]], on=KEY)
M = M[M.trifecta_payout.notna()]
M["y"] = (M.trifecta_payout >= 10000).astype(int)
lg = lambda x: np.log(np.clip(x, 1e-6, 1 - 1e-6) / (1 - np.clip(x, 1e-6, 1 - 1e-6))).values.reshape(-1, 1)  # noqa: E731
lr = LogisticRegression(C=1e6).fit(lg(M.raw), M.y)
M["man"] = lr.predict_proba(lg(M.raw))[:, 1]
w("## 2. 万舟確率の補正\n")
old = S["manshu_calibration"]
w(f"logit(補正後) = a×logit(補正前) + b：a {old['coef']} → **{lr.coef_[0][0]:.4f}**、b {old['intercept']} → **{lr.intercept_[0]:.4f}**\n")
M["dec"] = pd.qcut(M.man.rank(method="first"), 10, labels=range(1, 11))
t = M.groupby("dec", observed=True).agg(pred=("man", "mean"), real=("y", "mean"))
w("10等分（1＝一番堅そう）の予想 / 実際：" + " / ".join(f"{k}: {pct(r.pred)}/{pct(r.real)}" for k, r in t.iterrows()) + "\n")
w("## 3. 5段階の区切りの確認（区切りは固定のまま）\n")
tiers = S["manshu_tiers"]
M["tier"] = np.searchsorted(tiers["upper_bounds"], M.man.values, side="left")
w("| 段階 | 割合 | 実際の万舟率 |\n|---|---|---|")
for k, lab in enumerate(tiers["labels"]):
    g = M[M.tier == k]
    w(f"| {lab} | {pct(len(g) / len(M))} | {pct(g.y.mean())} |")
w("\n目安：一番上・一番下がそれぞれ3%くらい、段階が上がるほど実際の万舟率が上がっていれば、区切りはそのままでよい。"
  "大きくずれていたら持ち主に報告して、区切りを決め直すか相談する。\n")

# 場ごとの1号艇の1着率の補正（補正の期間の、新しいAIの予想と実際から）
one = win[win.b1 == 1].merge(C.drop_duplicates("rid")[["rid"] + KEY], on="rid")
sa_from = until - pd.Timedelta(days=SA.DAYS - 1)
sa = SA.fit(one[one.race_date >= sa_from])
w("## 4. 場ごとの1号艇の1着率の補正\n")
w("| 場 | レース数 | AI | 実際 | 直すか |\n|---|---|---|---|---|")
for k, v in sa.items():
    w(f"| {k} | {v['races']:,} | {pct(v['predicted'])} | {pct(v['actual'])} | {'直す' if v['use'] else '-'} |")

# 書き出し
SA.save(sa, str(max(sa_from, T2).date()), str(until.date()), dt.datetime.now(JST).isoformat(timespec="seconds"))
pickle.dump(m, open(os.path.join(ROOT, "models/phase3_model.pkl"), "wb"))
S["combo_calibration"]["a"] = round(float(a), 4)
S["manshu_calibration"]["coef"] = round(float(lr.coef_[0][0]), 4)
S["manshu_calibration"]["intercept"] = round(float(lr.intercept_[0]), 4)
S["_更新"] = f"{dt.datetime.now(JST):%Y-%m-%d} の月1回の再学習（補正の期間 {T2.date()}〜{until.date()}）。5段階の区切りはフェーズ3の値のまま"
json.dump(S, open(settings_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
subprocess.run([sys.executable, os.path.join(ROOT, "scripts/build_app_assets.py"), "--until", str(until.date())], check=True)
w(f"\nかかった時間：{(time.time() - t0) / 60:.0f}分")
os.makedirs(os.path.join(ROOT, "reports/monthly"), exist_ok=True)
rp = os.path.join(ROOT, f"reports/monthly/{dt.datetime.now(JST):%Y-%m}.md")
open(rp, "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
