"""万舟確率特化（オッズ込み）のモデルを作り、今の万舟確率（オッズなし）と比べる。

使い方: .venv/bin/python scripts/train_manshu_odds.py > reports/manshu_odds_report.md
期間（時系列で分ける）：学習 2026-01-01〜07-31 / 止めどころと補正 08-01〜08-31 / 確かめ 09-01〜12-06
材料：AIの予想（data/features/pred_combos.parquet：学習に使っていない期間の予想）・確定オッズ・レースの情報。
"""
import json
import os
import pickle
import sys
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from boatrace_ai import manshu_odds as MO  # noqa: E402
from boatrace_ai.dataset import KEY  # noqa: E402

T_ES, T_TEST, T_END = pd.Timestamp("2026-08-01"), pd.Timestamp("2026-09-01"), pd.Timestamp("2026-12-06")
ST = json.load(open(os.path.join(ROOT, "config", "settings.json"), encoding="utf-8"))


def build() -> pd.DataFrame:
    C = pd.read_parquet(os.path.join(ROOT, "data/features/pred_combos.parquet"))
    O = pd.read_parquet(os.path.join(ROOT, "data/processed/odds_trifecta.parquet"))
    X = pd.read_parquet(os.path.join(ROOT, "data/features/boats_features.parquet"),
                        columns=KEY + ["grade", "pv_wind", "pv_wave", "trifecta_payout"],
                        filters=[("race_date", ">=", pd.Timestamp("2026-01-01"))]).drop_duplicates(KEY)
    a, mc = ST["combo_calibration"]["a"], ST["manshu_calibration"]
    C["p"] = C.prob ** a
    C["p"] = C.p / C.groupby(KEY).p.transform("sum")
    C["combo"] = C.b1.astype(str) + "-" + C.b2.astype(str) + "-" + C.b3.astype(str)
    C = C.merge(O, on=KEY + ["combo"], how="left")
    X = X[X.trifecta_payout.notna()].set_index(KEY)
    rows = []
    for k, d in C.groupby(KEY, sort=False):
        if k not in X.index:
            continue
        r = X.loc[k]
        raw = min(max(float((d.p * d.q).sum()), 1e-6), 1 - 1e-6)
        man = 1 / (1 + np.exp(-(mc["coef"] * np.log(raw / (1 - raw)) + mc["intercept"])))
        f = MO.race_features(d.b1.values, d.p.values, d.odds.values, man, k[1], k[2], r.grade, r.pv_wind, r.pv_wave)
        if f is None:
            continue
        f.update(dict(zip(KEY, k)), y=int(r.trifecta_payout >= 10000))
        rows.append(f)
    return pd.DataFrame(rows)


def main():
    D = build()
    D["stadium"] = pd.Categorical(D.stadium, categories=list(range(1, 25)))
    tr, es, te = D[D.race_date < T_ES], D[(D.race_date >= T_ES) & (D.race_date < T_TEST)], D[D.race_date >= T_TEST]
    params = dict(objective="binary", learning_rate=0.02, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=8, seed=1)
    dtr = lgb.Dataset(tr[MO.FEATURES], tr.y, categorical_feature=MO.CATEGORICAL)
    des = lgb.Dataset(es[MO.FEATURES], es.y, categorical_feature=MO.CATEGORICAL)
    bst = lgb.train(params, dtr, 3000, valid_sets=[des], callbacks=[lgb.early_stopping(100, verbose=False)])
    raw_es = bst.predict(es[MO.FEATURES], num_iteration=bst.best_iteration)
    lg = lambda x: np.log(np.clip(x, 1e-6, 1 - 1e-6) / (1 - np.clip(x, 1e-6, 1 - 1e-6)))  # noqa: E731
    cal = LogisticRegression(C=1e6).fit(lg(raw_es).reshape(-1, 1), es.y)
    model = {"booster": bst, "best_iteration": bst.best_iteration, "features": MO.FEATURES,
             "calibration": {"coef": float(cal.coef_[0][0]), "intercept": float(cal.intercept_[0])},
             "trained": {"train": f"2026-01-01〜{(T_ES - pd.Timedelta(days=1)).date()}",
                         "early_stop_calib": f"{T_ES.date()}〜{(T_TEST - pd.Timedelta(days=1)).date()}"}}
    pickle.dump(model, open(MO.PATH, "wb"))

    te = te.copy()
    te["new"] = [MO.predict(model, r) for r in te[MO.FEATURES].assign(stadium=te.stadium.astype(int)).to_dict("records")]
    out = []
    w = out.append
    w("# 万舟確率特化（オッズ込み）の報告\n")
    w(f"- 学習 {len(tr):,}レース（2026-01-01〜07-31）、止めどころと補正 {len(es):,}レース（08月）、"
      f"**確かめ {len(te):,}レース（2026-09-01〜12-06。学習に使っていない）**。")
    w("- オッズは締切時点の確定オッズ。画面では締切前のオッズで計算するので、実際に使う時はこれより少し当たりにくい。")
    w(f"- 確かめの期間で実際に万舟が出た割合：{te.y.mean():.1%}\n")
    w("## 当たり具合（確かめの期間）\n")
    w("| 確率 | 見分ける力（0.5＝でたらめ、1＝完全） | 外れ具合（対数損失・小さいほど良い） |\n|---|---|---|")
    for name, col in [("今の万舟確率（オッズなし）", "ai_manshu"), ("オッズだけ（100倍以上の目の人気の合計）", "mkt_manshu"),
                      ("**万舟確率特化（オッズ込み）**", "new")]:
        pr = te[col].clip(1e-4, 1 - 1e-4)
        w(f"| {name} | {roc_auc_score(te.y, pr):.3f} | {log_loss(te.y, pr):.4f} |")
    w("\n## 10等分した時の予想と実際（確かめの期間）\n")
    w("| 区分（低い→高い） | 今の万舟確率：予想 / 実際 | 特化：予想 / 実際 |\n|---|---|---|")
    te["d0"] = pd.qcut(te.ai_manshu, 10, labels=False)
    te["d1"] = pd.qcut(te.new, 10, labels=False)
    for i in range(10):
        a0, a1 = te[te.d0 == i], te[te.d1 == i]
        w(f"| {i + 1} | {a0.ai_manshu.mean():.1%} / {a0.y.mean():.1%} | {a1.new.mean():.1%} / {a1.y.mean():.1%} |")
    w("\n## 特化の確率の帯ごと（確かめの期間）\n")
    w("| 特化の確率 | レース数 | 割合 | 実際に万舟が出た割合 |\n|---|---|---|---|")
    bins = [0, .05, .1, .2, .3, .4, .5, 1]
    te["b"] = pd.cut(te.new, bins)
    for b, g in te.groupby("b", observed=True):
        w(f"| {b.left:.0%}〜{b.right:.0%} | {len(g):,} | {len(g) / len(te):.1%} | {g.y.mean():.1%} |")
    imp = pd.Series(bst.feature_importance("gain"), index=MO.FEATURES).sort_values(ascending=False)
    w("\n## よく効いた材料（上位8）\n")
    for f, v in imp.head(8).items():
        w(f"- {f}（{100 * v / imp.sum():.0f}%）")
    print("\n".join(out))


if __name__ == "__main__":
    main()
