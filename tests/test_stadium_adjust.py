"""場ごとの1号艇の1着率の補正のテスト。"""
import itertools

import numpy as np
import pandas as pd

from boatrace_ai import stadium_adjust as SA


def combos():
    c = pd.DataFrame(list(itertools.permutations(range(1, 7), 3)), columns=["b1", "b2", "b3"])
    c["p"] = np.where(c.b1 == 1, 3.0, 1.0) * (1 + c.b2 / 10)
    c["p"] /= c.p.sum()
    return c


P = {"stadiums": {"2": {"offset": -0.25, "use": True}, "5": {"offset": -0.25, "use": False}}}


def test_only_listed_stadium_is_adjusted():
    c = combos()
    out, off = SA.adjust_race(c, 2, P)
    w, w2 = c[c.b1 == 1].p.sum(), out[out.b1 == 1].p.sum()
    assert off == -0.25 and np.isclose(out.p.sum(), 1) and np.isclose(SA._logit(w2), SA._logit(w) - 0.25)
    r = out.p / c.p                                   # 1号艇1着の目どうし、それ以外の目どうしの比は変わらない
    assert np.allclose(r[c.b1 == 1], w2 / w) and np.allclose(r[c.b1 != 1], (1 - w2) / (1 - w))
    for s, params in ((5, P), (9, P), (2, None)):
        same, off = SA.adjust_race(c, s, params)
        assert off == 0.0 and np.allclose(same.p, c.p)


def test_boat1_absent():
    c = combos()
    c = c[c.b1 != 1].assign(p=lambda d: d.p / d.p.sum())
    out, off = SA.adjust_race(c, 2, P)
    assert off == 0.0 and np.allclose(out.p, c.p)


def test_fit_uses_only_clear_gap():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.3, 0.8, 4000)
    D = pd.concat([pd.DataFrame({"stadium": 2, "p": p, "y": rng.random(4000) < SA._sg(SA._logit(p) - 0.4)}),
                   pd.DataFrame({"stadium": 5, "p": p, "y": np.r_[np.ones(int(round(p.sum()))), np.zeros(4000 - int(round(p.sum())))]})])
    f = SA.fit(D)
    assert f["2"]["use"] and -0.5 < f["2"]["offset"] < -0.25 and not f["5"]["use"]
