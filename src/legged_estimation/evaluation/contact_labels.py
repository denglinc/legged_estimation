r"""
Comparison of contact flags against ground-truth stance labels, and correlation-lag linear regression of contact normal
forces against an independent force reading (data/frontend.py).
Evaluation only: these read the truth, which no estimator on a robot does.

    agreement_i = mean over the window of [C_{i,k} == truth_{i,k}], or over its samples away from the truth's
    transitions (settled)
    an event: a touchdown where a flag rises, a lift-off where it falls; each truth event is matched to the nearest
    event of the same kind in the flags within a search radius, and its delay is the flags' sample minus the truth's
    switches_i = number of k in the window with C_{i,k} != C_{i,k-1}
    force fit: reading_k = slope x_{k-L} + offset + e_k at the lag L that maximizes the correlation, L > 0 when the
    reading lags x; residual rms = rms(e)

The armature's fit on the swing samples is the front end's (data/frontend.py swing_fit and fit_armature).
"""

from __future__ import annotations

import numpy as np

from legged_estimation.data.frontend import interior


def agreement(labels: np.ndarray, truth: np.ndarray, window: slice) -> np.ndarray:
    """
    Computes per-contact fraction of samples in window where labels match truth.
    Args:
        - labels: estimated contact flags, shape (T, m)
        - truth: ground-truth stance flags, shape (T, m)
        - window: sample slice to evaluate
    Returns:
        - agreement: per-contact match fraction in [0, 1], shape (m,)
    """
    return np.mean(np.asarray(labels)[window] == np.asarray(truth)[window], axis=0)


def settled(truth: np.ndarray, margin: int) -> np.ndarray:
    """
    Flags samples whose ground-truth stance or swing phase persists for margin samples on both sides.
    Args:
        - truth: ground-truth stance flags, shape (T, m)
        - margin: transition exclusion half-width in samples, >= 0
    Returns:
        - mask: settled interior phase mask, shape (T, m)
    """
    truth = np.asarray(truth, dtype=bool)
    return interior(truth, margin) | interior(~truth, margin)


def agreement_settled(labels: np.ndarray, truth: np.ndarray, window: slice, margin: int) -> np.ndarray:
    """
    Computes per-contact label agreement restricted to settled samples at least margin away from truth transitions.
    Args:
        - labels: estimated contact flags, shape (T, m)
        - truth: ground-truth stance flags, shape (T, m)
        - window: sample slice to evaluate
        - margin: transition exclusion half-width in samples, >= 0
    Returns:
        - agreement: per-contact settled match fraction (NaN if no settled samples), shape (m,)
    """
    mask = settled(truth, margin)[window]
    same = np.asarray(labels)[window] == np.asarray(truth)[window]
    return np.sum(same & mask, axis=0) / np.sum(mask, axis=0)


def events(flags: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    Extracts per-contact touchdown (rising-edge) and lift-off (falling-edge) sample indices.
    Args:
        - flags: boolean contact flags, shape (T, m)
    Returns:
        - touchdowns: length-m list of 1D touchdown sample index arrays
        - liftoffs: length-m list of 1D lift-off sample index arrays
    """
    flags = np.asarray(flags, dtype=bool)
    rise = flags[1:] & ~flags[:-1]
    fall = ~flags[1:] & flags[:-1]
    m = flags.shape[1]
    return ([np.flatnonzero(rise[:, i]) + 1 for i in range(m)], [np.flatnonzero(fall[:, i]) + 1 for i in range(m)])


def _match(truth_k: np.ndarray, label_k: np.ndarray, search: int) -> tuple[np.ndarray, int, int]:
    """
    Greedily pairs each truth event in time order to the nearest unused label event within search samples.
    Args:
        - truth_k: truth event sample indices, shape (E_t,)
        - label_k: label event sample indices, shape (E_l,)
        - search: maximum matching radius in samples
    Returns:
        - delays: matched delays label_k - truth_k in samples, shape (E_m,)
        - unmatched: count of unmatched truth events
        - extra: count of unused label events
    """
    used = np.zeros(len(label_k), dtype=bool)
    delays = []
    for k in truth_k:
        near = np.flatnonzero(~used & (np.abs(label_k - k) <= search))
        if len(near) == 0:
            continue
        j = near[np.argmin(np.abs(label_k[near] - k))]
        used[j] = True
        delays.append(int(label_k[j] - k))
    return np.array(delays, dtype=int), len(truth_k) - len(delays), int((~used).sum())


def event_delays(labels: np.ndarray, truth: np.ndarray, window: slice, search: int) -> dict[str, dict[str, list]]:
    """
    Matches touchdown and lift-off events inside window and summarizes per-contact delays, misses, and extras.
    Args:
        - labels: estimated contact flags, shape (T, m)
        - truth: ground-truth stance flags, shape (T, m)
        - window: sample slice to evaluate
        - search: maximum matching radius in samples, >= 0
    Returns:
        - summary: mapping {"touchdown", "liftoff"} to per-contact delay and count lists of length m
    """
    if search < 0:
        raise ValueError(f"the search radius must be at least 0, got {search}")
    lo, hi = window.start or 0, len(truth) if window.stop is None else window.stop

    def inside(k: np.ndarray) -> np.ndarray:
        return k[(k >= lo) & (k < hi)]

    out = {}
    for kind, (t_ev, l_ev) in zip(("touchdown", "liftoff"), zip(events(truth), events(labels), strict=True),
                                  strict=True):
        rows = {"median": [], "mean": [], "unmatched": [], "extra": [], "events": []}
        for t_k, l_k in zip(t_ev, l_ev, strict=True):
            delays, unmatched, extra = _match(inside(t_k), inside(l_k), search)
            rows["median"].append(float(np.median(delays)) if len(delays) else float("nan"))
            rows["mean"].append(float(np.mean(delays)) if len(delays) else float("nan"))
            rows["unmatched"].append(int(unmatched))
            rows["extra"].append(int(extra))
            rows["events"].append(int(len(inside(t_k))))
        out[kind] = rows
    return out


def switches(labels: np.ndarray, window: slice) -> np.ndarray:
    """
    Counts contact-flag transitions occurring inside window for each contact.
    Args:
        - labels: contact flags, shape (T, m)
        - window: sample slice to evaluate
    Returns:
        - counts: per-contact transition counts, shape (m,)
    """
    flags = np.asarray(labels, dtype=bool)
    lo, hi = window.start or 0, len(flags) if window.stop is None else window.stop
    flags = flags[max(lo - 1, 0):hi]  # a change at the window's first sample is the window's
    return np.sum(flags[1:] != flags[:-1], axis=0)


def force_fit(estimate: np.ndarray, reading: np.ndarray, window: slice, max_lag: int) -> dict[str, list]:
    """
    Fits reading_k = slope * estimate_{k - lag} + offset per contact at the lag in [-max_lag, max_lag] maximizing r.
    Args:
        - estimate: front-end normal forces, N, shape (T, m)
        - reading: comparison contact-force signal, shape (T, m)
        - window: sample slice of reading to fit
        - max_lag: maximum lag search radius in samples
    Returns:
        - fit: mapping of {"slope", "offset", "lag", "correlation", "residual_rms"} to length-m lists
    Raises:
        - ValueError: if shifted windows exceed array bounds or contain non-finite samples
    """
    estimate, reading = np.asarray(estimate, dtype=float), np.asarray(reading, dtype=float)
    lo, hi = window.start or 0, len(reading) if window.stop is None else window.stop
    if lo - max_lag < 0 or hi + max_lag > len(estimate):
        raise ValueError(f"the window [{lo}, {hi}) and a lag of {max_lag} reach outside the log")
    if not np.isfinite(estimate[lo - max_lag : hi + max_lag]).all() or not np.isfinite(reading[lo:hi]).all():
        raise ValueError(f"the window [{lo}, {hi}) and a lag of {max_lag} reach samples without an estimate or a "
                         "reading")
    out = {"slope": [], "offset": [], "lag": [], "correlation": [], "residual_rms": []}
    for i in range(reading.shape[1]):
        y = reading[lo:hi, i]
        best = None
        for lag in range(-max_lag, max_lag + 1):
            x = estimate[lo - lag:hi - lag, i]
            c = float(np.corrcoef(x, y)[0, 1])
            if best is None or c > best[1]:
                best = (lag, c, x)
        lag, c, x = best
        A = np.stack([x, np.ones_like(x)], axis=1)
        (slope, offset), *_ = np.linalg.lstsq(A, y, rcond=None)
        e = y - A @ np.array([slope, offset])
        for key, value in zip(out, (slope, offset, lag, c, np.sqrt(np.mean(e * e))), strict=True):
            out[key].append(float(value))
    return out
