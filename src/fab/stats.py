"""Statistics (SPEC section 13): mean and sample SD over seeds; paired differences by seed with a
95% confidence interval from the t distribution; hypothesis verdicts (DECISION D-17)."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats as sps


def describe(x) -> dict:
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=float)
    n = len(x)
    return {"n": n, "mean": float(x.mean()) if n else math.nan, "sd": float(x.std(ddof=1)) if n > 1 else math.nan}


def ci(x, level: float = 0.95) -> dict:
    """Mean, SD and t-interval of a sample of paired differences."""
    d = describe(x)
    n = d["n"]
    if n >= 2:
        half = sps.t.ppf(0.5 + level / 2, n - 1) * d["sd"] / math.sqrt(n)
        d.update(lo=d["mean"] - half, hi=d["mean"] + half)
    else:
        d.update(lo=math.nan, hi=math.nan)
    return d


def paired(a: dict, b: dict) -> list[float]:
    """a[seed] - b[seed] over seeds present (and finite) in both."""
    out = []
    for s in sorted(set(a) & set(b)):
        if a[s] is not None and b[s] is not None and np.isfinite(a[s]) and np.isfinite(b[s]):
            out.append(a[s] - b[s])
    return out


def directional_verdict(lo: float, hi: float, n: int, direction: str) -> str:
    """direction '>0' or '<0' is the predicted sign. Supported if the 95% interval excludes zero
    in the predicted direction, refuted if it excludes zero the other way."""
    if n < 2 or not np.isfinite(lo):
        return "insufficient data"
    if direction == ">0":
        return "supported" if lo > 0 else "refuted" if hi < 0 else "inconclusive"
    return "supported" if hi < 0 else "refuted" if lo > 0 else "inconclusive"


def threshold_verdict(lo: float, hi: float, n: int, below: float) -> str:
    """H4: supported if the whole interval is below ``below``; refuted if it is entirely at or above it."""
    if n < 2 or not np.isfinite(lo):
        return "insufficient data"
    return "supported" if hi < below else "refuted" if lo >= below else "inconclusive"


def combine(verdicts: list[str]) -> str:
    """All cells supported -> supported; any refuted -> refuted; otherwise inconclusive."""
    if not verdicts:
        return "insufficient data"
    if any(v == "refuted" for v in verdicts):
        return "refuted"
    if all(v == "supported" for v in verdicts):
        return "supported"
    if all(v == "insufficient data" for v in verdicts):
        return "insufficient data"
    return "inconclusive"


def angle_deg(c: float) -> float:
    if c is None or not np.isfinite(c):
        return math.nan
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))
