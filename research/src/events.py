"""Event detection + de-duplication (BRIEF §5, §6.2 step 1).

An event at row t is known at the close of bar t. Cooldown: after an event, further events of the
same hypothesis on the same coin within 24h are dropped (overlapping events count as one).
"""

import numpy as np
import pandas as pd

COOLDOWN_H = 24


def raw_mask(f: pd.DataFrame, hyp: str, k: float) -> pd.Series:
    r, o, fz = f["ret_z"], f["oi_chg_z"], f["funding_z"]
    fz_before = fz.shift(1)          # funding regime BEFORE the event bar (H4)
    if hyp == "H1":                  # long liquidation cascade
        m = (r <= -k) & (o <= -k)
    elif hyp == "H2":                # short squeeze
        m = (r >= k) & (o <= -k)
    elif hyp == "H3":                # leverage build-up, longs
        m = (r >= k) & (f["oi_chg_4h"] >= f["oi_chg_4h_q95"]) & (fz >= k)
    elif hyp == "H3b":               # leverage build-up, shorts (mirror)
        m = (r <= -k) & (f["oi_chg_4h"] >= f["oi_chg_4h_q95"]) & (fz <= -k)
    elif hyp == "H4a":               # H1 after crowded longs
        m = (r <= -k) & (o <= -k) & (fz_before >= 2)
    elif hyp == "H4b":               # H2 after crowded shorts
        m = (r >= k) & (o <= -k) & (fz_before <= -2)
    else:
        raise ValueError(hyp)
    return m.fillna(False)


def dedup(times: np.ndarray, cooldown_h: int = COOLDOWN_H) -> np.ndarray:
    keep, last = [], None
    for t in times:
        if last is None or t - last >= cooldown_h * 3_600_000:
            keep.append(t)
            last = t
    return np.array(keep, dtype="int64")
