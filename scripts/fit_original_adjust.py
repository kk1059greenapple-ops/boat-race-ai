"""フェーズ8：オリジナル展示で120通りの確率を直す係数を決め、前後を比べる。

使い方:
  BOATRACE_NIGHTLY_DIR=<original.parquet があるフォルダ> .venv/bin/python scripts/fit_original_adjust.py [--split 2026-11-16] [--save]
  - 比べる時：--split の日より前で係数を決め、その日以降で「今のAI」と「直したAI」を比べる（答えは混ぜない）
  - --save：集まった全部の日で係数を決め直して models/original_adjust.json に保存する
今のAIの予想は data/features/pred_combos.parquet（フェーズ3の、学習に使っていない期間の予想）。オッズは成績の計算だけに使う。
"""
import argparse
import datetime as dt
import glob
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from boatrace_ai import nightly as N  # noqa: E402
from boatrace_ai import original_adjust as OA  # noqa: E402
from boatrace_ai.dataset import KEY  # noqa: E402

NIGHTLY = os.environ.get("BOATRACE_NIGHTLY_DIR", os.path.join(ROOT, "data", "nightly"))
SETTINGS = json.load(open(os.path.join(ROOT, "config", "settings.json"), encoding="utf-8"))
L2 = 1.0
NF = 3 * len(OA.ITEMS)


def load_original() -> pd.DataFrame:
    fs = sorted(glob.glob(os.path.join(NIGHTLY, "*", "*", "original.parquet")))
    O = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    O["race_date"] = pd.to_datetime(O.race_date)
    return O


def stadium_sd(D: pd.DataFrame) -> dict:
    sd = {}
    for it in OA.ITEMS:
        c = f"d_{it}"
        g = D.groupby("stadium")[c].agg(["std", "count"])
        g = g[g["count"] >= 100]
        sd[it] = {"all": float(D[c].std()) if D[c].notna().sum() else 1.0,
                  "by_stadium": {str(int(s)): round(float(v), 5) for s, v in g["std"].items()}}
    return sd


def design(C: pd.DataFrame, D: pd.DataFrame, sd: dict) -> np.ndarray:
    Z = OA.z_scores(D, D.stadium, sd)
    zt = D[KEY + ["boat"]].copy()
    cols = []
    for p in (1, 2, 3):
        t = zt.rename(columns={"boat": f"b{p}"}).copy()
        for j, it in enumerate(OA.ITEMS):
            t[f"z{p}_{it}"] = Z[:, j]
            cols.append(f"z{p}_{it}")
        C = C.merge(t, on=KEY + [f"b{p}"], how="left")
    return C, cols


class Fit:
    """条件付きロジット（レースごとに120通りの中から実際の目を当てる）。今のAIの確率を土台（オフセット）にする。"""

    def __init__(self, C: pd.DataFrame, cols: list[str]):
        C = C.sort_values(["rid", "b1", "b2", "b3"]).reset_index(drop=True)
        self.X = np.nan_to_num(C[cols].values.astype(float))
        self.off = np.log(np.clip(C.p.values, 1e-12, 1))
        self.hit = C.hit.values.astype(bool)
        self.starts = np.flatnonzero(np.r_[True, C.rid.values[1:] != C.rid.values[:-1]])
        self.n_race = len(self.starts)

    def nll(self, beta):
        s = self.off + self.X @ beta
        m = np.maximum.reduceat(s, self.starts)
        rep = np.repeat(m, np.diff(np.r_[self.starts, len(s)]))
        e = np.exp(s - rep)
        Z = np.add.reduceat(e, self.starts)
        lse = m + np.log(Z)
        w = e / np.repeat(Z, np.diff(np.r_[self.starts, len(s)]))
        f = lse.sum() - s[self.hit].sum() + L2 * beta @ beta
        g = np.add.reduceat(w[:, None] * self.X, self.starts).sum(0) - self.X[self.hit].sum(0) + 2 * L2 * beta
        return f, g

    def solve(self):
        r = minimize(self.nll, np.zeros(self.X.shape[1]), jac=True, method="L-BFGS-B")
        return r.x


def build(O: pd.DataFrame):
    """集まった日のレースについて：今のAIの120通り（補正後）、実際の目、オリジナル展示の差。"""
    D = OA.raw_diffs(O, KEY)
    D = D.merge(O.drop_duplicates(KEY)[KEY], on=KEY)
    days = sorted(O.race_date.unique())
    C = pd.read_parquet(os.path.join(ROOT, "data/features/pred_combos.parquet"),
                        filters=[("race_date", ">=", days[0]), ("race_date", "<=", days[-1])])
    X = pd.read_parquet(os.path.join(ROOT, "data/features/boats_features.parquet"),
                        columns=KEY + ["boat", "place", "trifecta_payout"],
                        filters=[("race_date", ">=", days[0]), ("race_date", "<=", days[-1])])
    act = X[X.place <= 3].pivot_table(index=KEY, columns="place", values="boat", aggfunc="first").dropna()
    act.columns = ["a1", "a2", "a3"]
    act = act.astype(int).reset_index().merge(X.drop_duplicates(KEY)[KEY + ["trifecta_payout"]], on=KEY)
    races = O.drop_duplicates(KEY)[KEY + ["original_status"]]
    C = C.merge(races, on=KEY).merge(act, on=KEY)
    a = SETTINGS["combo_calibration"]["a"]
    C["p"] = C.prob ** a
    C["p"] = C.p / C.groupby(KEY).p.transform("sum")
    C["hit"] = (C.b1 == C.a1) & (C.b2 == C.a2) & (C.b3 == C.a3)
    C["rid"] = C.groupby(KEY).ngroup()
    C = C[C.groupby("rid").hit.transform("any")]
    D["stadium"] = D.stadium.astype(int)
    return C, D


def adjusted_p(C, beta, cols):
    s = np.nan_to_num(C[cols].values.astype(float)) @ beta
    p = C.p.values * np.exp(s)
    return p / pd.Series(p).groupby(C.rid.values).transform("sum").values


def metrics(C, p, label):
    """3連単の対数損失、1着の対数損失、一番確率が高い目の的中率。"""
    C = C.assign(q=p)
    ll3 = -np.log(np.clip(C.q[C.hit], 1e-12, 1)).mean()
    W = C.groupby(["rid", "b1"]).q.sum().reset_index().merge(C.drop_duplicates("rid")[["rid", "a1"]], on="rid")
    ll1 = -np.log(np.clip(W.q[W.b1 == W.a1], 1e-12, 1)).mean()
    top = C.loc[C.groupby("rid").q.idxmax()]
    return {"label": label, "races": int(C.rid.nunique()), "ll3": ll3, "ll1": ll1,
            "top_hit": float(top.hit.mean()), "win_top": float((W.loc[W.groupby("rid").q.idxmax()].b1 ==
                                                                W.loc[W.groupby("rid").q.idxmax()].a1).mean())}


def bet_sim(C, p, odds):
    """6パターン（第9章）の成績。毎晩の処理と同じ買い目の作り方。返還は考えない（両方同じ条件）。"""
    C = C.assign(q=p, combo=C.b1.astype(str) + "-" + C.b2.astype(str) + "-" + C.b3.astype(str))
    C = C.merge(odds, on=KEY + ["combo"], how="left")
    rows = []
    for k, d in C.groupby(KEY):
        if d.odds.notna().sum() == 0:
            continue
        a = d.iloc[0]
        actual = f"{a.a1}-{a.a2}-{a.a3}"
        _, bets = N.make_bets(d.rename(columns={"p": "p0"}).rename(columns={"q": "p"})[["combo", "p", "odds"]],
                              dict(zip(KEY, k)))
        for b in bets:
            combos = b["combos"].split(",") if b["combos"] else []
            stakes = [int(x) for x in b["stakes"].split(",")] if b["stakes"] else []
            pay = sum(s // 100 * a.trifecta_payout for c, s in zip(combos, stakes) if c == actual)
            rows.append({"pattern": b["pattern"], "inv": sum(stakes), "pay": pay, "hit": pay > 0, "bought": bool(stakes)})
    R = pd.DataFrame(rows)
    g = R[R.bought].groupby("pattern", sort=False).agg(races=("inv", "size"), hits=("hit", "sum"), inv=("inv", "sum"),
                                                        pay=("pay", "sum"))
    g["roi"] = g.pay / g.inv
    g["hit_rate"] = g.hits / g.races
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="2026-11-16")
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    O = load_original()
    C, D = build(O)
    split = pd.Timestamp(a.split)
    days = sorted(C.race_date.unique())
    print(f"# 対象：{pd.Timestamp(days[0]).date()}〜{pd.Timestamp(days[-1]).date()}（{len(days)}日・{C.rid.nunique():,}レース）\n")

    # ---- 前後の比較（split より前で決めて、後で確かめる）
    tr, te = C[C.race_date < split], C[C.race_date >= split]
    sd = stadium_sd(D[D.race_date < split])
    Ctr, cols = design(tr, D, sd)
    Cte, _ = design(te, D, sd)
    beta = Fit(Ctr, cols).solve()
    print(f"## 前後の比較：係数は {pd.Timestamp(days[0]).date()}〜{(split - pd.Timedelta(days=1)).date()}"
          f"（{tr.rid.nunique():,}レース）で決め、{split.date()}〜{pd.Timestamp(days[-1]).date()}"
          f"（{te.rid.nunique():,}レース）で確かめた\n")
    m0, m1 = metrics(Cte, Cte.p.values, "今のAI"), metrics(Cte, adjusted_p(Cte, beta, cols), "オリジナル展示で直したAI")
    print("| | レース数 | 3連単の外れ具合（対数損失） | 1着の外れ具合 | 1番手の目の的中率 | 1着予想の的中率 |\n|---|---|---|---|---|---|")
    for m in (m0, m1):
        print(f"| {m['label']} | {m['races']:,} | {m['ll3']:.4f} | {m['ll1']:.4f} | {100 * m['top_hit']:.2f}% | {100 * m['win_top']:.1f}% |")
    odds = pd.read_parquet(os.path.join(ROOT, "data/processed/odds_trifecta.parquet"),
                           filters=[("race_date", ">=", split), ("race_date", "<=", days[-1])])
    g0, g1 = bet_sim(Cte, Cte.p.values, odds), bet_sim(Cte, adjusted_p(Cte, beta, cols), odds)
    print("\n### 6パターンの成績（同じ期間・確定オッズ・1レース1万円）\n")
    print("| パターン | 今のAI：的中率 / 回収率 | 直したAI：的中率 / 回収率 |\n|---|---|---|")
    for pt in g0.index:
        print(f"| {pt} | {100 * g0.hit_rate[pt]:.1f}% / {100 * g0.roi[pt]:.1f}% | {100 * g1.hit_rate[pt]:.1f}% / {100 * g1.roi[pt]:.1f}% |")
    tot0, tot1 = g0.pay.sum() / g0.inv.sum(), g1.pay.sum() / g1.inv.sum()
    print(f"| 6パターン合計 | 回収率 {100 * tot0:.1f}% | 回収率 {100 * tot1:.1f}% |")

    def beta_table(b):
        B = np.array(b).reshape(3, len(OA.ITEMS))
        print("| | " + " | ".join(OA.ITEM_LABEL[i] for i in OA.ITEMS) + " |\n|---|" + "---|" * len(OA.ITEMS))
        for i, nm in enumerate(["1着", "2着", "3着"]):
            print(f"| {nm} | " + " | ".join(f"{x:+.3f}" for x in B[i]) + " |")

    # 係数の並び：cols は z1_*, z2_*, z3_* の順
    print("\n### 係数（マイナス＝速い艇ほどその着になりやすい）\n")
    beta_table(beta)

    if a.save:
        sd_all = stadium_sd(D)
        Call, cols = design(C, D, sd_all)
        b_all = Fit(Call, cols).solve()
        out = {"_説明": "オリジナル展示で120通りの確率を直す係数（フェーズ8：過去1年分のオリジナル展示で決める）。scripts/fit_original_adjust.py で作る",
               "fit_from": str(pd.Timestamp(days[0]).date()), "fit_to": str(pd.Timestamp(days[-1]).date()),
               "fit_days": len(days), "fit_races": int(C.rid.nunique()),
               "made_at": dt.datetime.now().isoformat(timespec="seconds"),
               "items": OA.ITEMS, "min_boats": OA.MIN_BOATS, "clip": OA.CLIP,
               "beta": np.array(b_all).reshape(3, len(OA.ITEMS)).round(5).tolist(), "sd": sd_all,
               "check": {"split": str(split.date()), "ll3_before": round(m0["ll3"], 5), "ll3_after": round(m1["ll3"], 5),
                         "roi_before": round(float(tot0), 4), "roi_after": round(float(tot1), 4)}}
        json.dump(out, open(OA.PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"\n## 保存した係数（{out['fit_from']}〜{out['fit_to']}・{out['fit_races']:,}レースで決め直し）\n")
        beta_table(b_all)


if __name__ == "__main__":
    main()
