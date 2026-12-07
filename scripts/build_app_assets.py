"""画面（と毎晩の予想）で使う材料を作る。

- models/history_snapshot.pkl：選手×コースなどの過去成績を「データの最終日まで」合計したもの
  （features.add_history_features がそのまま使える形。最終日の翌日以降のレースに使う）
- models/stadium_ex_mean.json：場ごとの最近30日の平均展示タイム
使い方: .venv/bin/python scripts/build_app_assets.py
"""
import json, os, pickle, sys
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from boatrace_ai.dataset import KEY, load_clean
from boatrace_ai.features import history_tables

R, B = load_clean()
H = B.merge(R[KEY + ["technique"]], on=KEY)
tabs = history_tables(H)
last = H.race_date.max()
snap = {"last_date": str(last.date()), "nat": tabs["nat"], "tech_nat": tabs["tech_nat"]}
for name, keys in [("rc", ["racer_number", "course"]), ("rr", ["racer_number"])]:
    t = tabs[name].drop(columns="race_date").groupby(keys).sum().reset_index()
    t["race_date"] = last
    snap[name] = t
pickle.dump(snap, open(os.path.join(ROOT, "models/history_snapshot.pkl"), "wb"))
recent = B[B.race_date > last - pd.Timedelta(days=30)]
m = recent.groupby("stadium").ex_time.mean().round(4).to_dict()
json.dump({"last_date": str(last.date()), "mean": {int(k): v for k, v in m.items()}}, open(os.path.join(ROOT, "models/stadium_ex_mean.json"), "w"), indent=1)
print("snapshot", last.date(), {k: len(v) for k, v in snap.items() if hasattr(v, "__len__") and not isinstance(v, str)})
