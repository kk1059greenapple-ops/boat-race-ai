"""整えたデータを読み込み、フェーズ1で了承された除外ルールをかける。

除外ルール（2026-12-07 了承）:
- 中止（着順が1つもない）レース → 外す
- 1着の同着レース → 学習から外す（exclude_dead_heat=True のとき）
- 3連単の同着（払戻が複数）→ 残す。どれかが当たれば的中
- 欠場艇 → レースは残し、その艇だけ外す
- F・L・転覆・失格など → 残す。その艇は着外
- 展示進入・展示タイムの欠け → 残す（欠けた値のまま）。予想で進入が無いときは枠なり
"""
from __future__ import annotations

import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED = os.path.join(ROOT, "data", "processed")
KEY = ["race_date", "stadium", "race_number"]
ABSENT = 16


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    R = pd.read_parquet(os.path.join(PROCESSED, "races.parquet"))
    B = pd.read_parquet(os.path.join(PROCESSED, "boats.parquet"))
    return R, B


def load_clean(exclude_dead_heat: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    R, B = load_raw()
    keep = R.n_finished > 0
    if exclude_dead_heat:
        keep &= R.n_place1 == 1
    R = R[keep].reset_index(drop=True)
    B = B.merge(R[KEY], on=KEY)
    B = B[B.place_raw != ABSENT].reset_index(drop=True)
    B["win"] = (B.place == 1).astype(int)
    B["top2"] = (B.place <= 2).astype(int)
    B["top3"] = (B.place <= 3).astype(int)
    # 予想時に使う進入コース：展示の進入、無ければ枠なり
    B["entry_course"] = B.ex_course.fillna(B.boat).astype(int)
    return R, B


def load_odds() -> pd.DataFrame:
    return pd.read_parquet(os.path.join(PROCESSED, "odds_trifecta.parquet"))
