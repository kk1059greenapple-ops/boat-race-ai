"""場ごとの1号艇の1着率の補正（models/stadium_adjust.json）を、毎晩の記録（data/nightly）から決め直す。
毎月の再学習では monthly_retrain.py が作り直すので、ふだんは動かさなくてよい。
使い方: .venv/bin/python scripts/fit_stadium_adjust.py [--until YYYY-MM-DD] [--save]
"""
import argparse, datetime as dt, glob, os, sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from boatrace_ai import stadium_adjust as SA  # noqa: E402
from boatrace_ai.dataset import KEY  # noqa: E402
from boatrace_ai.nightly import JST, NIGHTLY, REFUND_PLACES  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--until")
ap.add_argument("--save", action="store_true")
a = ap.parse_args()
days = sorted(os.path.basename(p) for p in glob.glob(os.path.join(NIGHTLY, "*", "*")) if os.path.exists(os.path.join(p, "results.parquet")))
until = pd.Timestamp(a.until or days[-1])
since = until - pd.Timedelta(days=SA.DAYS - 1)
L = []
for d in days:
    if not since <= pd.Timestamp(d) <= until:
        continue
    p = os.path.join(NIGHTLY, d[:4], d)
    R, B = pd.read_parquet(os.path.join(p, "races.parquet")), pd.read_parquet(os.path.join(p, "results.parquet"))
    if "win1" not in R or B.empty:
        continue
    R = R[(R.predicted == True) & (R.win1 > 0)]   # noqa: E712
    off = pd.to_numeric(R.get("stadium_adjust", pd.Series(0.0, index=R.index)), errors="coerce").fillna(0.0)
    R = R.assign(p=SA._sg(SA._logit(R.win1) - off))     # もう補正が入っている日は、補正前に戻して比べる
    n1 = B.groupby(KEY).place_raw.apply(lambda s: (s == 1).sum()).rename("n1").reset_index()
    L.append(R[KEY + ["p"]].merge(n1, on=KEY).merge(B[B.boat == 1][KEY + ["place_raw"]], on=KEY))
D = pd.concat(L)
D = D[(D.n1 == 1) & ~D.place_raw.isin(REFUND_PLACES)]
D["y"] = (D.place_raw == 1).astype(int)
st = SA.fit(D)
for k, v in sorted(st.items(), key=lambda x: x[1]["z"]):
    print(f"場{int(k):2d}  {v['races']:5d}レース  AI {100 * v['predicted']:.1f}%  実際 {100 * v['actual']:.1f}%  z {v['z']:+.2f}  {'直す ' + str(v['offset']) if v['use'] else '-'}")
if a.save:
    SA.save(st, str(since.date()), str(until.date()), dt.datetime.now(JST).isoformat(timespec="seconds"))
    print("保存しました：", SA.PATH)
