"""フェーズ3：時系列で分けて学習し、補正用・検証用の期間に予想をかけて保存する。

学習 〜2025-10-31 / 早期終了の確認 2025-11-01〜12-31 / 補正 2026-01-01〜06-06 / 検証 2026-06-07〜12-06
"""
import os, sys, time, pickle
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from boatrace_ai.model import RaceModel
from boatrace_ai.dataset import KEY

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
X = pd.read_parquet(os.path.join(ROOT, "data/features/boats_features.parquet"))
T1, T2, T3 = pd.Timestamp("2025-11-01"), pd.Timestamp("2026-01-01"), pd.Timestamp("2026-06-07")
tr, va = X[X.race_date < T1], X[(X.race_date >= T1) & (X.race_date < T2)]
t = time.time()
m = RaceModel().fit(tr, va)
print("fit", round(time.time() - t), "s")
pickle.dump(m, open(os.path.join(ROOT, "models/phase3_model.pkl"), "wb"))

P = X[X.race_date >= T2]
races = P[KEY].drop_duplicates()
out = []
t = time.time()
for i in range(0, len(races), 1500):
    r = races.iloc[i:i + 1500]
    Xi = P.merge(r, on=KEY)
    c = m.predict_combos(Xi)
    c["q"] = m.predict_q(Xi, c)
    out.append(c)
C = pd.concat(out)
C.to_parquet(os.path.join(ROOT, "data/features/pred_combos.parquet"), index=False)
W = m.predict_tech_combo(P.reset_index(drop=True))
W.to_parquet(os.path.join(ROOT, "data/features/pred_tech.parquet"), index=False)
print("predict", round(time.time() - t), "s", C.shape)
