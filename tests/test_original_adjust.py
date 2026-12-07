"""オリジナル展示で確率を直す係のテスト。ネットにはつながない。"""
import itertools

import numpy as np
import pandas as pd

from boatrace_ai import original_adjust as OA

PARAMS = {"beta": [[-0.15, -0.15, -0.04, -0.04], [-0.12, -0.15, -0.02, -0.03], [-0.1, -0.14, -0.03, -0.02]],
          "sd": {it: {"all": 0.2, "by_stadium": {}} for it in OA.ITEMS}}


def combos(boats=range(1, 7)):
    c = pd.DataFrame(list(itertools.permutations(boats, 3)), columns=["b1", "b2", "b3"])
    c["p"] = 1 / len(c)
    return c


def test_faster_boat_goes_up_and_sum_is_one():
    boats = [{"boat": b, "ot_isshu": 37.0 + (0.0 if b == 4 else 0.3)} for b in range(1, 7)]
    out, used = OA.adjust_race(combos(), boats, 2, PARAMS)
    assert used and np.isclose(out.p.sum(), 1.0)
    win = out.groupby("b1").p.sum()
    assert win.idxmax() == 4 and win[4] > 1 / 6


def test_no_original_keeps_probabilities():
    boats = [{"boat": b, "ot_isshu": None} for b in range(1, 7)]
    c = combos()
    out, used = OA.adjust_race(c, boats, 3, PARAMS)
    assert not used and np.allclose(out.p, c.p)


def test_absent_boat_not_in_mean_and_few_boats_ignored():
    # 6号艇欠場：残り5艇で平均を取る。値が3艇だけの項目は使わない
    boats = [{"boat": b, "ot_isshu": 37.0 + 0.1 * b, "ot_chokusen": 7.0 if b <= 3 else None} for b in range(1, 7)]
    out, used = OA.adjust_race(combos(range(1, 6)), boats, 2, PARAMS)
    assert used and set(out.b1) == set(range(1, 6))
    D = OA.raw_diffs(pd.DataFrame([dict(k=0, **b) for b in boats[:5]]), ["k"])
    assert D.d_chokusen.isna().all() and np.isclose(D.d_isshu.sum(), 0)
