"""学習用の特徴量の表（data/features/boats_features.parquet）を作る。フェーズ3と月1回の再学習で使う。
使い方: .venv/bin/python scripts/build_features.py
"""
import os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from boatrace_ai.dataset import KEY, load_clean
from boatrace_ai import features as F

OUT = os.path.join(ROOT, "data/features/boats_features.parquet")


def build_features(until=None):
    R, B = load_clean()
    if until is not None:
        R, B = R[R.race_date <= until], B[B.race_date <= until]
    H = B.merge(R[KEY + ["technique"]], on=KEY)
    X = F.build(B, R, H)
    X = X.merge(R[KEY + ["technique", "trifecta_combo", "trifecta_payout", "payouts_json"]]
                .rename(columns={"technique": "race_technique"}), on=KEY)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    X.to_parquet(OUT, index=False)
    return X


if __name__ == "__main__":
    t = time.time()
    X = build_features()
    print(X.shape, round(time.time() - t), "s")
