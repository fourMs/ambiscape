"""Session-level descriptors, event detection, and reverberation estimation.

Descriptor conventions follow the Intercontinental-database report
(2026-07-10): fast level = 125 ms RMS on W; events = fast level exceeding a
running background (10th percentile in a sliding 60 s window) by >= 8 dB for
>= 0.25 s; diffuseness/DOA from per-second pseudo-intensity vectors.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import percentile_filter, median_filter

EPS = 1e-20


def db(x, eps=1e-12):
    """Power to decibels, floored at `eps` so a silent block returns a number.

    The floor is what keeps a log-scaled figure from running to negative infinity where a
    recorder was switched off; it is a plotting convenience rather than a measurement.
    """
    return 10 * np.log10(np.maximum(x, eps))


def running_background(fast_db: np.ndarray, fast_dt: float, win_s=60.0, pct=10):
    """The quiet floor a level series sits on: a low percentile in a sliding window.

    `pct` = 10 by default, so it follows the quietest tenth of each `win_s` window rather
    than the mean, which an event would drag upward. This is what `detect_events` measures
    exceedance against, and it is why an event count is comparable between recorders that
    were never calibrated against one another.
    """
    n = max(3, int(round(win_s / fast_dt)) | 1)
    return percentile_filter(fast_db, pct, size=n, mode="nearest")


def detect_events(fast_db, fast_dt, thresh_db=8.0, min_dur=0.25):
    """Return list of dicts (onset index, length, peak index, exceedance).

    The threshold is against the *running background*, not an absolute level,
    which is what makes the count comparable across recorders that are not
    calibrated against one another.

    **A steady source produces almost no events, however loud it is.** The
    background tracker absorbs anything continuous, so the rate counts how
    often a room changes rather than how much is in it. Measured across twelve
    SINS nodes against hand annotations: watching television gives 33.2 events
    a minute and a vacuum cleaner 5.2, while the vacuum cleaner is by some way
    the louder of the two. Sleeping gives 0.06 and an empty room 0.24, so the
    floor of the scale behaves; it is the top that inverts. Read a low rate as
    "little changes here", never as "little happens here".

    The rate is not independent of level either --- Spearman +0.53 against
    median exceedance on that corpus --- so it is a partly separate axis rather
    than an orthogonal one.
    """
    bg = running_background(fast_db, fast_dt)
    above = fast_db > bg + thresh_db
    events = []
    i, n = 0, len(above)
    min_len = max(1, int(round(min_dur / fast_dt)))
    while i < n:
        if above[i]:
            j = i
            while j + 1 < n and above[j + 1]:
                j += 1
            if j - i + 1 >= min_len:
                k = i + int(np.argmax(fast_db[i:j + 1]))
                events.append(dict(i0=i, i1=j, ipk=k,
                                   exceed=float(fast_db[k] - bg[k])))
            i = j + 1
        else:
            i += 1
    return events, bg


def detect_cessations(fast_db, fast_dt, drop_db=6.0, min_before=60.0,
                      min_after=5.0):
    """Moments when a sustained level stops: figure-by-absence.

    A level-threshold detector finds sounds that start. It cannot find the
    event that happens when a sound *ends*, and indoors that is often the
    louder event of the two: a ventilation plant runs for nine hours and
    nobody attends to it, then it switches off and the birds, the clock and
    the water come back. Nothing rose; the ground fell, and the room
    changed character in two seconds.

    A cessation is recorded where a level held steady for at least
    ``min_before`` seconds, fell by at least ``drop_db``, and stayed down
    for at least ``min_after``. Returns a list of dicts with the index, the
    size of the drop, and the level either side.

    The asymmetry is the point. Attention is captured by change, not by
    level, and half the changes in a continuously occupied room are
    departures rather than arrivals.
    """
    x = np.asarray(fast_db, float)
    n = len(x)
    nb = max(1, int(round(min_before / fast_dt)))
    na = max(1, int(round(min_after / fast_dt)))
    if n < nb + na + 1:
        return []
    out, i = [], nb
    while i < n - na:
        before = x[i - nb:i]
        after = x[i:i + na]
        if not (np.isfinite(before).all() and np.isfinite(after).all()):
            i += 1
            continue
        lo, hi = float(np.median(before)), float(np.median(after))
        # steady before (a running machine holds a level), and clearly down
        if lo - hi >= drop_db and float(np.std(before)) <= drop_db / 2:
            out.append(dict(i=i, t_s=float(i * fast_dt),
                            drop_db=round(lo - hi, 1),
                            before_db=round(lo, 1), after_db=round(hi, 1)))
            i += nb            # one cessation per steady stretch
        else:
            i += 1
    return out


def trimmed_leq(level_db: np.ndarray, trim_pct: float = 5.0) -> float:
    """Energy mean in dB with the loudest ``trim_pct`` of frames discarded.

    An energy average is a mean of squared pressure, so it is decided by
    the loudest frames it contains: in a quiet room a handful of them can
    outweigh every other frame together. The trimmed level answers the
    companion question — what the average would be without that handful —
    and a large gap between the two says the plain average describes a few
    moments rather than the span. Reported next to ``laeq_dbfs`` in every
    session summary; see the descriptor guide's "Reading energy averages".
    """
    x = np.asarray(level_db, np.float64)
    if x.size == 0:
        return float("nan")
    keep = x <= np.percentile(x, 100.0 - trim_pct)
    if not keep.any():                       # every frame at one level
        keep = np.ones_like(x, bool)
    return float(db(np.mean(10 ** (x[keep] / 10))))


def intermittency_ratio(level_db: np.ndarray, dt: float,
                        k_db: float = 3.0) -> float:
    """Intermittency ratio IR (Wunderli et al. 2016), in percent.

    The share of total sound energy carried by "events": frames whose
    level exceeds the whole-period Leq by ``k_db`` (3 dB per the original
    definition, there on 1 s LAeq frames — here on the fast frames, which
    is equivalent for events longer than the frame). IR ≈ 0 for steady
    scenes (drones, dense traffic), high for scenes whose energy arrives
    in distinct events (rail, church bells, sparse traffic).
    """
    p = 10 ** (np.asarray(level_db, np.float64) / 10)
    leq = db(p.mean())
    mask = level_db >= leq + k_db
    return float(100.0 * p[mask].sum() / (p.sum() + EPS))


KNEE_MARGIN_DB = 3.0   # integrate until the decay is this close to the floor
MIN_FIT_SPAN_DB = 15.0  # narrowest decay T60 may be extrapolated from


def decay_metrics(x: np.ndarray, fs: int, bands=((250, 500), (500, 1000),
                  (1000, 2000), (2000, 4000), (4000, 8000)),
                  pre_roll: bool = True) -> dict:
    """T60, EDT, C50, C80 (dB) and D50 per octave band from an impulse.

    ``pre_roll=False`` says the samples before the peak are not a recording
    of the room but silence prepended by a caller so this estimator can run
    on a trimmed IR. The noise floor is then taken from the quietest part of
    the decay itself rather than from that silence. Read off the padding it
    comes out near 200 dB, which silently satisfies every dynamic-range
    guard below and lets T20/T30 be fitted over noise.

    Same truncated-Schroeder machinery as :func:`decay_time` (which is
    kept unchanged — its output feeds frozen corpus reports), plus the
    standard companions: EDT from the 0…−10 dB fit (perceived
    reverberance), clarity C50/C80 = 10·log10 of the early/late energy
    ratio at 50/80 ms, and definition D50 = early fraction at 50 ms.
    When the dynamic range allows (ISO 3382: floor at least 10 dB below
    the fit end) *and* the decay was observed that far before the signal
    ends, the fixed-range extrapolations T20 (−5…−25 dB) and T30
    (−5…−35 dB) are reported alongside the adaptive-range T60. The second
    condition matters for trimmed impulse responses, whose absent noise
    floor leaves the range guard unable to fire.
    T60 is additionally refused when the fitted range collapses: its lower
    limit is adaptive, so near the dynamic-range guard the fit can span only
    a few dB and still be extrapolated to 60. ``fit_db`` reports how wide the
    range actually was, and ``MIN_FIT_SPAN_DB`` is the narrowest accepted.
    Returns ``{band: {"T60", "T20", "T30", "EDT", "C50", "C80", "D50",
    "dr_db", "fit_db"}}`` (T20/T30 present only when supported by the
    range; T60 absent when ``fit_db`` is below the minimum).
    """
    from scipy import signal as sg
    pk_i = int(np.abs(x).argmax())
    env_bb = sg.convolve(x ** 2, np.ones(480) / 480, "same")
    tail = 10 * np.log10(env_bb[pk_i:pk_i + 3 * fs] + 1e-15)
    run_min = np.minimum.accumulate(tail)
    re = np.flatnonzero((tail - run_min > 8) & (np.arange(len(tail)) > fs // 10))
    cut = int(re[0]) if len(re) else 2 * fs
    out = {}
    for lo, hi in bands:
        sos = sg.butter(4, [lo, hi], "bandpass", fs=fs, output="sos")
        y = sg.sosfilt(sos, x)
        env = sg.convolve(y ** 2, np.ones(240) / 240, "same")
        pk = int(env[max(0, pk_i - 2400):pk_i + 2400].argmax()) \
            + max(0, pk_i - 2400)
        if pk < fs // 4:
            continue
        if pre_roll:
            noise = float(np.median(env[:pk - fs // 8]))
        else:
            # Nothing of the room was recorded before the peak, so the only
            # floor available is the quietest part of what the IR contains.
            after = env[pk:]
            noise = float(np.percentile(after, 10)) if len(after) else 0.0
        dr = 10 * np.log10(env[pk] / (noise + EPS))
        if dr < 20:
            continue
        # Stop integrating where the decay meets the noise. Backward
        # integration sums everything after a point, so an integral that runs
        # to the end of the file folds the whole tail's noise into every
        # earlier value and flattens the curve. Subtracting the noise first is
        # not enough: `maximum(..., 0)` rectifies the residual, so what is
        # left is positive-biased and still accumulates. Measured on a
        # synthetic 0.6 s decay with a 45 dB floor, integrating two seconds
        # gave T60 = 4.67 s; stopping at the knee gives 0.62. ISO 3382 asks
        # for this truncation (Lundeby); the fit-range guard below is a
        # different thing and cannot repair a curve that is already wrong.
        be = env[pk:pk + cut]
        below = np.flatnonzero(be <= noise * 10 ** (KNEE_MARGIN_DB / 10))
        knee = int(below[0]) if len(below) else len(be)
        knee = max(knee, int(0.05 * fs))          # never fit on a stub
        seg = np.maximum(y[pk:pk + knee] ** 2 - noise, 0)
        sch = np.cumsum(seg[::-1])[::-1]
        sch_db = 10 * np.log10(sch / (sch[0] + EPS) + 1e-15)
        tax = np.arange(len(sch_db)) / fs
        # An impulse response that has been trimmed (archive material, or
        # any IR cut before its decay finished) ends while still well above
        # the fixed fits' lower limit: the dynamic-range guard cannot fire,
        # because the truncated file has no noise floor to measure. Level
        # of the last 20 ms re the peak says how far the decay was actually
        # observed; below that, T20/T30 would extrapolate off the end.
        tail = env[pk:pk + knee][-max(1, int(0.02 * fs)):]
        obs_db = 10 * np.log10(float(tail.mean()) / (env[pk] + EPS) + EPS)
        res = {"dr_db": round(float(dr), 0)}
        for key, hi_db, lo_db, need_dr in (
                ("T60", -5.0, max(-35.0, -dr + 8), 0.0),
                ("T20", -5.0, -25.0, 35.0),
                ("T30", -5.0, -35.0, 45.0),
                ("EDT", 0.0, -10.0, 0.0)):
            if dr < need_dr:
                continue
            if key == "T60":
                # T60's lower limit is adaptive, so as the dynamic range
                # approaches the 20 dB guard above the fitted range collapses:
                # at dr = 20 it is 7 dB wide and is extrapolated 8.5x to reach
                # 60. That lever turns ordinary curvature into a large error
                # in the reported time, and it under-reports -- a 0.6 s decay
                # cut to 0.20 s measured 0.34 s. T20 and T30 are immune
                # because ISO 3382 fixes their ranges at 20 and 30 dB; the
                # adaptive estimate needs the same kind of floor. Refusing is
                # right: a T60 is a claim about 60 dB of decay, and 7 dB of
                # evidence does not support one.
                res["fit_db"] = round(float(hi_db - lo_db), 0)
                if hi_db - lo_db < MIN_FIT_SPAN_DB:
                    continue
            if key in ("T20", "T30") and obs_db > lo_db:
                continue                    # range not present in the file
            m = (sch_db <= hi_db) & (sch_db >= lo_db)
            if m.sum() < 150:
                continue
            A = np.vstack([tax[m], np.ones(int(m.sum()))]).T
            slope, _ = np.linalg.lstsq(A, sch_db[m], rcond=None)[0]
            if slope < 0:
                res[key] = round(-60.0 / slope, 2)
        for key, ms in (("C50", 50), ("C80", 80)):
            i = int(ms * fs / 1000)
            if i < len(sch) and sch[i] > 0:
                res[key] = round(float(10 * np.log10(
                    (sch[0] - sch[i]) / (sch[i] + EPS) + EPS)), 1)
        i50 = int(0.05 * fs)
        if i50 < len(sch):
            res["D50"] = round(float((sch[0] - sch[i50]) / (sch[0] + EPS)), 2)
        if "T60" in res:
            out[f"{lo}-{hi}"] = res
    return out


def quietest_channel(x, fs: int, pct: float = 5.0, frame_s: float = 1.0):
    """Which capsule of a multi-microphone node has the most room to measure in.

    A node's capsules share a housing, a preamp and a gain setting, so they
    should agree. When one does not — a blocked port, a damaged capsule — it
    reaches the same peaks as its siblings but on a raised floor, which costs
    dynamic range on every descriptor computed from it. Reading channel 0 by
    convention is then a coin toss.

    Measured in the SINS network: node 9's four capsules reached the same
    98th-percentile level within 0.7 dB, while channel 0's floor sat 5.5 dB
    higher than the other three. Analysing channel 0 halved that node's
    apparent dynamics and pushed the fraction of time it spent at its own
    floor from about 75 % to 96 %, which is most of what made it look broken.

    Run over that corpus it is decisive where it matters and indifferent
    where it does not: on node 9 it picks the same channel on every minute
    tried, away from the raised one; on a node whose capsules agree within
    2 dB it picks whichever is marginally lower, which is of no consequence.

    Returns ``(index, floors_db)`` — the channel with the lowest floor, and
    every channel's floor, so the caller can see how much the choice matters.
    A mono signal returns ``(0, [floor])``.
    """
    a = np.asarray(x, float)
    if a.ndim == 1:
        a = a[:, None]
    n = max(1, int(frame_s * fs))
    floors = []
    for c in range(a.shape[1]):
        y = a[:, c] - a[:, c].mean()
        lv = np.array([10 * np.log10((y[i:i + n] ** 2).mean() + EPS)
                       for i in range(0, max(len(y) - n, 1), n)])
        floors.append(float(np.percentile(lv, pct)) if len(lv) else float("nan"))
    return int(np.nanargmin(floors)), floors


FLOOR_SPREAD_THRESH_DB = 1.5

#: How close to its own floor a second must sit to count as "at the floor".
AT_FLOOR_WITHIN_DB = 3.0


FLOOR_MARGIN_DB = 6.0        # excess over the floor before a frame counts
FLOOR_MIN_COVERAGE = 0.10    # below this, report no level rather than a bad one
_MIN_STAT_BIAS_DB = 1.5      # the minimum of a noisy estimate sits below its mean


def track_noise_floor(level_db, dt: float, win_s: float = 120.0,
                      bias_db: float = _MIN_STAT_BIAS_DB) -> np.ndarray:
    """The recorder's own floor, followed over time rather than fixed once.

    A single floor figure per session cannot be right when the floor moves:
    a floor-dominated node in the SINS corpus swings 10.7 dB between night and
    midday as its electronics warm, which is larger than most of the
    differences such a figure would be used to interpret.

    Minimum statistics, after Martin (2001): the running minimum of power
    over a window long enough to contain a genuine gap in the source. The
    minimum of a fluctuating estimate sits below the mean of the noise it
    estimates, so it is lifted by ``bias_db`` rather than left to
    under-subtract.

    ``win_s`` is the one judgement. Too short and speech or music is
    mistaken for floor; too long and real drift is smoothed away. Two
    minutes suits domestic recordings, where gaps are frequent.

    **A source that never stops is a floor.** The method finds the quietest
    moment in each window, so anything continuous throughout — ventilation,
    a fridge, traffic hum — is absorbed into the estimate and subtracted
    away. That is the correct reading of "what is the recorder's own
    contribution" only when the steady sound *is* the recorder. Where a room
    has a genuine constant, this measures everything above it and reports
    the constant as floor. Say so when reporting, or widen ``win_s`` past
    the longest expected silence and accept the loss of drift tracking.
    """
    p = 10.0 ** (np.asarray(level_db, float) / 10.0)
    n = max(1, int(round(win_s / dt)))
    if n >= len(p):
        return np.full(len(p), 10 * np.log10(p.min()) + bias_db)
    pad = np.pad(p, (n // 2, n - 1 - n // 2), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, n)
    return 10 * np.log10(win.min(axis=1)[:len(p)]) + bias_db


def floor_corrected_level(level_db, dt: float,
                          margin_db: float = FLOOR_MARGIN_DB,
                          win_s: float = 120.0):
    """Level of the source alone, and where there is no source to measure.

    Returns ``(signal_db, floor_db, measurable)``. Noise adds as energy, so
    the floor is subtracted in power; subtracting decibels is a category
    error that happens to look plausible.

    Frames whose excess over the floor falls short of ``margin_db`` are
    returned as ``nan`` and marked unmeasurable. They are not zero and not
    the floor: they carry no information about the source, and giving them a
    value invents one. Clamping them instead is actively harmful — it turns
    a bias in level into a bias in *sampling*, because the frames that
    survive are the loud ones, and an average over survivors then reports a
    quiet span as loud. That error made a living room's midday read quieter
    than its night before this function existed.
    """
    lvl = np.asarray(level_db, float)
    p = 10.0 ** (lvl / 10.0)
    floor_db = track_noise_floor(lvl, dt, win_s=win_s)
    nfloor = 10.0 ** (floor_db / 10.0)
    excess = p - nfloor
    measurable = excess > nfloor * (10 ** (margin_db / 10.0) - 1.0)
    sig = np.full(len(p), np.nan)
    sig[measurable] = 10.0 * np.log10(excess[measurable])
    return sig, floor_db, measurable


def summarize_floor_corrected(signal_db, measurable,
                              min_coverage: float = FLOOR_MIN_COVERAGE) -> dict:
    """An energy mean over the measurable frames, with its coverage attached.

    ``coverage`` is not a footnote. A level computed over 4 % of a session
    and one computed over 96 % are different kinds of statement, and the
    level alone cannot tell them apart — in the SINS corpus a node reading a
    plausible 6.6 dB below the living room turned out to clear its own floor
    on 4 % of frames. Below ``min_coverage`` no level is returned at all,
    because there is nothing there to average.
    """
    measurable = np.asarray(measurable, bool)
    cov = float(measurable.mean()) if measurable.size else 0.0
    if cov < min_coverage:
        return {"level_db": None, "coverage": round(cov, 4),
                "n_measurable": int(measurable.sum()),
                "reason": "below the noise floor too often to measure"}
    v = np.asarray(signal_db, float)[measurable]
    v = v[np.isfinite(v)]
    return {"level_db": round(float(10 * np.log10(np.mean(10 ** (v / 10)))), 2),
            "coverage": round(cov, 4), "n_measurable": int(v.size),
            "reason": ""}


MACHINE_MIN_EXCESS_DB = 3.0    # steady sound this far over self-noise counts


def steady_sources(level_db, dt: float, short_s: float = 120.0,
                   long_s: float = 7200.0,
                   min_excess_db: float = MACHINE_MIN_EXCESS_DB) -> dict:
    """Separate a machine that cycles from the recorder that never stops.

    :func:`track_noise_floor` over a short window calls anything steady a
    floor, which is wrong for the sources this toolbox is usually pointed at.
    A fridge, a ventilation plant, a circulation pump: steady for minutes,
    and the object of study rather than the noise.

    What distinguishes them from the recorder's own contribution is that
    **they turn off**. Self-noise does not. So the floor is estimated twice —
    over minutes, which absorbs a running machine, and over hours, which does
    not, because the machine's off-phase falls inside the window. Where the
    short floor sits materially above the long one, the difference is
    machinery, and ``machine_duty`` says how much of the time it runs.

    Returns ``self_noise_db`` (the long-window floor, what never stops),
    ``steady_excess_db`` (how far the steady sound rises above it while
    running), ``machine_duty``, ``machine_detected``, and
    ``inseparable_steady_source``.

    That last flag is the honest case. A plant that runs continuously for
    longer than ``long_s`` cannot be told from self-noise by level alone — by
    this method or any other that only sees one number per frame — so it is
    flagged rather than quietly subtracted. Seeing it means either the source
    genuinely never stops, or ``long_s`` is shorter than its off-phase. A
    domestic fridge cycles over roughly three quarters of an hour, so two
    hours is a safe default; a building's ventilation may run all day, and no
    window will separate it.

    **How to tell that ``long_s`` is too short.** It does not fail loudly.
    ``machine_duty`` is understated first — a fridge running 60 % of the time
    reported at 17 % — and only then does ``self_noise_db`` climb toward the
    machine's own level. If the duty looks implausibly low for a machine you
    can hear in the recording, lengthen the window before believing the
    floor.
    """
    lvl = np.asarray(level_db, float)
    short = track_noise_floor(lvl, dt, win_s=short_s)
    long = track_noise_floor(lvl, dt, win_s=long_s)
    excess = short - long
    running = excess > min_excess_db
    duty = float(running.mean())
    detected = bool(0.02 < duty < 0.98)
    return {
        "self_noise_db": round(float(np.median(long)), 2),
        "steady_excess_db": round(float(np.median(excess[running]))
                                  if running.any() else 0.0, 2),
        "machine_duty": round(duty, 3),
        "machine_detected": detected,
        # Not "there is one" but "one cannot be ruled out". With no cycling
        # found, a perfectly constant source is indistinguishable from the
        # recorder by level alone, and is therefore inside self_noise_db.
        "steady_source_unresolved": not detected,
    }


# One ladder for the whole toolbox: the descriptor registry's bands, which
# now reach past a day. Two sets of timescale names in one library is a
# contradiction waiting to happen.
CYCLE_MIN_STRENGTH = 0.25


def cycle_band(period_s: float) -> str:
    """Which rung of the ladder a period sits on.

    Delegates to the descriptor registry so that a period and a descriptor
    window are named by the same scheme.
    """
    from .timescales import band_of
    return band_of(period_s)


def _full_acf(x):
    """Normalised autocorrelation at every lag, by FFT."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 8:
        return np.array([])
    x = x - x.mean()
    fft = np.fft.rfft(x, 2 * n)
    acf = np.fft.irfft(fft * np.conj(fft), 2 * n)[:n]
    return acf / acf[0] if acf[0] > 0 else np.zeros(n)


def _prepare(level_db):
    x = np.asarray(level_db, float)
    ok = np.isfinite(x)
    if ok.sum() < 8:
        return None
    return np.where(ok, x, np.nanmean(x[ok]))


def _smooth(x, n):
    if n < 2:
        return x
    k = np.ones(int(n)) / float(int(n))
    return np.convolve(x, k, mode="same")


def _scaled_acf(x, dt, lo_lag, hi_lag):
    """Autocorrelation evaluated at the scale of the period being asked about.

    A cycle is only visible in a series that has been looked at from far
    enough away. A day-long rhythm inside a room's minute-to-minute
    fluctuation explains a small share of the total variance, so a raw
    autocorrelation scores it near 0.15 and any sane threshold discards it —
    even though the shape is textbook, negative at twelve hours and positive
    at twenty-four.

    So the series is smoothed to roughly an eighth of the period before its
    autocorrelation is read, one octave of periods at a time. This is the
    same principle the rest of this module keeps running into: the answer
    depends on the window, and the window has to be chosen to suit the
    question rather than left at whatever the recording happened to give.
    """
    out = np.zeros(hi_lag + 1)
    lag = max(1, lo_lag)
    while lag <= hi_lag:
        top = min(hi_lag, lag * 2)
        acf = _full_acf(_smooth(x, max(1, lag // 8)))
        if len(acf):
            hi = min(top, len(acf) - 1)
            if hi >= lag:
                out[lag:hi + 1] = acf[lag:hi + 1]
        lag = top + 1
    return out


def cycle_spectrum(level_db, dt: float, min_period_s: float = 60.0,
                   max_period_s: float = 6 * 3600.0, n_periods: int = 192):
    """How strongly a level series repeats, across a ladder of periods.

    The premise is that **what never changes cannot be used**. A recorder's
    own hiss is stationary; a room is not. A fridge turns over in tens of
    minutes, a ventilation plant in hours, a household in a day, a heating
    system in a season. So "signal or noise?" is really a question about
    periodicity, asked at every timescale at once, and the period that
    answers it also names the thing.

    Each period is judged on a version of the series smoothed to suit it —
    see :func:`_scaled_acf`. Returns ``(periods_s, strength)`` in 0–1, log
    spaced, each grid point carrying the strongest lag in its bin so a sharp
    peak survives being summarised. `nan` samples are tolerated.

    .. warning::
       **Validated at the ``cyclic`` band; provisional above it.** On real
       recordings this reliably recovers machinery — two rooms of a domestic
       network agreeing on a 62-minute cycle. At ``circadian`` and longer it
       is not yet trustworthy: over six days of real data it returned a
       48-hour harmonic rather than the 24-hour fundamental, and a spurious
       two-hour peak on a floor-dominated node. Six days is five repetitions of a
       daily cycle, which is thin, and the estimate is sensitive to how the
       series is smoothed. Treat any period beyond a few hours as a
       hypothesis to check by other means, and prefer a direct test — how a
       quantity varies by hour of day — for anything circadian.

    Working on the level series rather than the waveform is deliberate. What
    repeats at these scales is loudness, not pressure, and the level series
    survives coding, resampling and even a change of recorder.
    """
    x = _prepare(level_db)
    if x is None:
        return np.array([]), np.array([])
    lo = max(min_period_s, 2 * dt)
    hi = min(max_period_s, len(x) * dt / 2.5)
    if hi <= lo:
        return np.array([]), np.array([])
    acf = _scaled_acf(x, dt, int(lo / dt), int(hi / dt))
    edges = np.geomspace(lo, hi, n_periods + 1)
    periods, strength = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        i0, i1 = int(a / dt), max(int(a / dt) + 1, int(b / dt))
        seg = acf[i0:min(i1, len(acf))]
        if not len(seg):
            continue
        k = int(np.argmax(seg))
        periods.append((i0 + k) * dt)
        strength.append(float(seg[k]))
    return np.array(periods), np.clip(np.array(strength), 0.0, 1.0)


def dominant_cycles(level_db, dt: float, min_period_s: float = 60.0,
                    max_period_s: float = 6 * 3600.0, top: int = 3,
                    min_strength: float = CYCLE_MIN_STRENGTH,
                    min_prominence: float = 0.05) -> list[dict]:
    """The periods a level series actually repeats at, strongest first.

    Peaks of the autocorrelation, each reported with the band it belongs to.
    An empty list means the series is stationary at every scale asked about —
    which, for a recording of a room, is a statement about the recorder
    rather than about the room.

    Two things have to be got right or this measures the wrong quantity.

    **Prominence, not height.** Autocorrelation is high at short lag for
    anything that varies slowly, so a single 24-hour swing scores well at a
    ten-minute lag purely by being smooth. That is not a ten-minute cycle. A
    peak has to stand clear of the troughs around it, which is what
    distinguishes repeating from merely drifting.

    **Harmonics are not findings.** A cycle of period *T* also correlates at
    2*T* and 3*T*, so a peak near a low integer multiple of an accepted
    shorter period is dropped. The bound matters: a day is 32 fridge cycles
    long and is emphatically its own thing.
    """
    x = _prepare(level_db)
    if x is None:
        return []
    lo_lag = max(1, int(max(min_period_s, 2 * dt) / dt))
    hi_lag = min(len(x) - 1, int(min(max_period_s, len(x) * dt / 2.5) / dt))
    if hi_lag <= lo_lag + 2:
        return []
    acf = _scaled_acf(x, dt, lo_lag, hi_lag)

    peaks = []
    for i in range(lo_lag + 1, hi_lag):
        if not (acf[i] >= acf[i - 1] and acf[i] > acf[i + 1]):
            continue
        if acf[i] < min_strength:
            continue
        # prominence against the troughs on either side, out to one period
        w = max(2, i // 2)
        left = acf[max(lo_lag, i - w):i].min()
        right = acf[i + 1:min(hi_lag, i + w) + 1].min()
        if acf[i] - max(left, right) < min_prominence:
            continue
        peaks.append({"period_s": round(i * dt, 1),
                      "strength": round(float(acf[i]), 3),
                      "band": cycle_band(i * dt)})

    peaks.sort(key=lambda c: c["period_s"])          # fundamentals first
    kept: list[dict] = []
    for c in peaks:
        if any(1.85 <= (r := c["period_s"] / k["period_s"]) <= 8.0
               and abs(r - round(r)) < 0.15 for k in kept):
            continue
        kept.append(c)

    kept.sort(key=lambda c: -c["strength"])
    seen, out = set(), []
    for c in kept:
        if c["band"] in seen:
            continue
        seen.add(c["band"])
        out.append(c)
    return out[:top]


def cycle_residual(level_db, dt: float, min_period_s: float = 60.0,
                   max_period_s: float = 6 * 3600.0,
                   n_sigma: float = 5.0, min_gap_s: float = 60.0) -> dict:
    """What the room did *not* repeat — anomaly as the complement of rhythm.

    A rhythm and an anomaly are opposite readings of one series, and the
    difference matters practically. An outlier detector run on a kitchen
    flags the fridge thirty times a day, because every start is a step
    change; it is a perfectly good detector answering the wrong question.
    The fridge is not an anomaly, it is the room's normal behaviour, and what
    makes it normal is precisely that it repeats.

    So: find the strongest cycle, fold the series onto its phase to get what
    the room usually does at that point in the cycle, subtract it, and look
    at what survives. A spike has no period and cannot be folded away, so it
    stands out in the residual. A machine can, and does not.

    Returns the period used, the residual's spread, and any excursions past
    ``n_sigma`` robust deviations, each with its time and how far past the
    threshold it went.

    Three things this does not do, worth knowing before trusting it. It
    models one cycle, not several at once. It treats a *change* in the cycle
    — a fridge whose period drifts as it fails — as residual rather than as
    the more interesting finding it usually is. And with no cycle found it
    falls back to the plain series, where any slow drift will read as
    anomalous.
    """
    x = np.asarray(level_db, float)
    ok = np.isfinite(x)
    if ok.sum() < 8:
        return {"period_s": None, "residual_std_db": 0.0, "anomalies": []}
    x = np.where(ok, x, np.nanmean(x[ok]))

    cycles = dominant_cycles(x, dt, min_period_s, max_period_s, top=1)
    if cycles:
        period_s = cycles[0]["period_s"]
        lag = max(2, int(round(period_s / dt)))
        phase = np.arange(len(x)) % lag
        # the room's usual behaviour at each point of the cycle
        expected = np.zeros(lag)
        for k in range(lag):
            expected[k] = np.median(x[phase == k])
        resid = x - expected[phase]
    else:
        period_s = None
        resid = x - np.median(x)

    # robust spread: a spike must not inflate the threshold that finds it
    mad = float(np.median(np.abs(resid - np.median(resid))))
    sigma = 1.4826 * mad if mad > 0 else float(resid.std())
    thresh = n_sigma * sigma

    anomalies, last_t = [], -np.inf
    for i in np.flatnonzero(np.abs(resid) > thresh):
        t_s = float(i * dt)
        if t_s - last_t < min_gap_s:
            continue
        last_t = t_s
        anomalies.append({"t_s": round(t_s, 1),
                          "excess_db": round(float(abs(resid[i]) - thresh), 2),
                          "direction": "up" if resid[i] > 0 else "down"})
    return {"period_s": period_s,
            "residual_std_db": round(float(sigma), 3),
            "anomalies": anomalies}


def cycle_drift(level_db, dt: float, min_period_s: float = 600.0,
                max_period_s: float = 6 * 3600.0, n_windows: int = 6,
                min_drift_pct: float = 8.0) -> dict:
    """Is the rhythm itself changing? The case between a spike and a cycle.

    Three detectors already exist for a room and none of them sees this. An
    event detector sees a fridge start. An outlier detector sees the same
    start and calls it anomalous thirty times a day. A cycle finder sees the
    period and calls it normal. But a compressor that is beginning to fail
    does not produce anomalies and does not stop cycling — its **period
    drifts**, and that is what whoever owns the building would want to know.

    It is not an anomaly, because nothing is out of the ordinary from one
    moment to the next, and it is not the rhythm, because the rhythm is no
    longer what it was.

    The series is split into overlapping windows, the dominant period found
    in each, and a trend fitted across them. Returns the median period,
    whether it is drifting, the direction, and the drift as a percentage of
    the median.

    Needs a long recording: several windows, each holding several cycles, so
    perhaps twenty periods end to end. For a domestic fridge that is most of
    a day; for a ventilation plant, a week.

    ``drift_pct`` is the change across the whole recording, and is accurate to
    about a percentage point: on synthetic machines whose period truly moves
    by +34.5, -34.5 and 0 per cent it returns +35.2, -34.7 and -0.3. Until
    2026-08-12 it was measured between the first and last window *centres*,
    which span roughly two thirds of the series, so it under-read by about a
    third and the tests --- which asserted a direction and a lower bound ---
    all passed anyway.
    """
    x = _prepare(level_db)
    if x is None:
        return {"period_s": None, "drifting": False, "direction": "",
                "drift_pct": 0.0, "periods_s": []}

    seg = len(x) // max(2, (n_windows + 1) // 2)
    if seg < int(4 * min_period_s / dt):
        seg = len(x)
    step = max(1, (len(x) - seg) // max(1, n_windows - 1)) if len(x) > seg else 1

    found = []
    for k in range(n_windows):
        i0 = k * step
        chunk = x[i0:i0 + seg]
        if len(chunk) < int(4 * min_period_s / dt):
            break
        c = dominant_cycles(chunk, dt, min_period_s, max_period_s, top=1)
        if c:
            found.append((i0 * dt + seg * dt / 2, c[0]["period_s"]))

    if len(found) < 3:
        return {"period_s": None if not found else round(
            float(np.median([p for _, p in found])), 1),
            "drifting": False, "direction": "", "drift_pct": 0.0,
            "periods_s": [round(p, 1) for _, p in found]}

    ts = np.array([t for t, _ in found], float)
    ps = np.array([p for _, p in found], float)
    med = float(np.median(ps))
    slope = float(np.polyfit(ts, ps, 1)[0])           # seconds of period per second
    #: Extrapolate across the whole series, not between the first and last
    #: window *centres*. The windows are wide and overlapping, so their
    #: centres span only about two thirds of the recording, and measuring the
    #: change between them under-reports what the period actually did: on a
    #: synthetic cycle lengthening by a true 25 %, the centre-to-centre figure
    #: is 15 %. `drift_pct` is meant to answer "how much has this machine's
    #: period changed over the recording", and that is the full span.
    change = slope * (len(x) - 1) * dt
    pct = 100.0 * change / med if med > 0 else 0.0
    drifting = abs(pct) >= min_drift_pct
    return {"period_s": round(med, 1),
            "drifting": bool(drifting),
            "direction": ("lengthening" if pct > 0 else "shortening") if drifting else "",
            "drift_pct": round(float(pct), 1),
            "periods_s": [round(p, 1) for _, p in found]}


def cycle_profile(level_db, dt: float, min_period_s: float = 60.0,
                  max_period_s: float = 3 * 86400.0) -> dict:
    """What kind of thing is cycling here — a room, or the recorder?

    Periodicity alone does not separate them: a converter warms and cools
    with the building, so a node sitting at its own floor can carry a daily
    cycle that has nothing to do with the room. That premise is well
    supported on the SINS corpus by an hour-of-day analysis. Node 9 is the least
    sensitive recorder in that deployment, in a bedroom nobody enters by day,
    and it sits on its own noise floor for the great majority of the week; its
    hourly profile still swings 10.7 dB, peaking at 14:00 and troughing at
    04:00--06:00, and node 10's profile correlates with it at r = 0.97. A node
    that is reporting its own floor almost all the time, whose profile peaks at
    midday, is most simply read as a floor that warms with the building.

    Note what that argument is *not*. An earlier version of this docstring
    called node 9 a dead channel that hears nothing, which would have made the
    case decisive. It is not dead --- that call was made and retracted within
    the project: node 9 separates activity classes by 31.6 dB (sleeping -62,
    dressing -50, vacuum cleaner -28) and reads 13.7 dB of per-second spread
    during a labelled vacuum span. So some part of its 10.7 dB could in
    principle be room signal, and the thermal reading is an inference from the
    at-floor fraction and the phase rather than a measurement of temperature.

    **What is not established is that this function can be used to apply
    that.** Run over the whole SINS week at 10 s across all twelve nodes
    (2026-08-13), it returns *stationary at every scale* for the bedroom, WC,
    hall and bathroom nodes --- including the ones the hourly analysis shows
    swinging 7.8 to 10.7 dB daily --- while returning a circadian cycle with
    nothing faster underneath for all seven living-room nodes, which are the
    busiest in the deployment. So on this corpus the function misses the
    daily cycles that are there and reports the pattern that was supposed to
    mark a recorder on the rooms that are plainly occupied.

    Two consequences. Do not infer *recorder* from a ``diurnal_only``
    verdict here; the shape is a description, not an attribution. And do not
    read an empty result as "no daily cycle" --- check with an hour-of-day
    fold, which is what the corpus evidence above rests on.

    ``has_sub_daily_cycle`` reports whether faster marks are present, which
    remains a useful fact in its own right.

    **A related known limitation.** On these nodes the function returns a
    single peak near 47.9 h and classifies it circadian, where ``modulation``
    on the same recordings puts the rhythm within one bin of 24 h. The wiki's
    Multi-Recorder-Networks page records this as a 48-hour harmonic returned
    in place of the fundamental, with the advice to use a by-hour test for
    anything circadian; that advice stands, and the two failures are probably
    the same one.
    """
    cycles = dominant_cycles(level_db, dt, min_period_s, max_period_s, top=6)
    sub = [c for c in cycles if c["band"] in ("meso", "macro", "cyclic")]
    diurnal = [c for c in cycles if c["band"] == "circadian"]
    return {
        "cycles": cycles,
        "has_sub_daily_cycle": bool(sub),
        "diurnal_only": bool(diurnal and not sub),
        "stationary": not cycles,
    }


ONSET_RISE = 0.25     # fraction of a series' own floor-to-peak range
#: MOTION_RISE is validated: on the Sound Actions corpus it matches onsets
#: marked by eye from video frames to a median 0.06 s, where 0.50 and 0.75 are
#: late on every clip checked by 0.46--0.66 s.
#:
#: **AUDIO_RISE is provisional and is not validated against a human.** The
#: figure usually quoted for it --- 0.75 landing within 0.01 s where 0.25 lands
#: 1.78 s early --- compares this rule against *another algorithmic onset*,
#: namely `series_onset` at 0.25 on a linear energy series, and not against
#: anyone's ear or eye. The wording "hand-checked" attached to it somewhere
#: between the measurement and this docstring and was wrong. Worse, that
#: agreement is partly an artefact: the two passes used different
#: representations, dB against linear energy, on which the same fraction lands
#: tens of frames apart, so the +0.01 s was two mismatches cancelling.
#:
#: Until acoustic onsets are marked by a person, do not treat 0.75 as
#: established for audio, and do not publish a figure that depends on it.
MOTION_RISE = 0.25
AUDIO_RISE = 0.75


def _nestable_ratios(primes=(2, 3), max_den: int = 4, max_ratio: float = 64.0,
                     max_fraction: float = 4.0) -> dict:
    """The ratios at or above 1 that metre can nest.

    Whole numbers built from ``primes`` up to ``max_ratio`` (2, 3, 4, 6, 8, 9, 12, 16 ...), and
    fractions n/d with d up to ``max_den``, both built from ``primes``, below ``max_fraction``
    (3/2, 4/3, 8/3, 9/4): the hemiola kind belongs to neighbouring levels, not distant ones.
    """
    def smooth(k):
        for p in primes:
            while k % p == 0:
                k //= p
        return k == 1
    out = {}
    for d in range(1, max_den + 1):
        if not smooth(d):
            continue
        top = max_ratio if d == 1 else min(max_ratio, max_fraction)
        for n in range(d, int(top * d) + 1):
            if smooth(n) and np.gcd(n, d) == 1:
                out[n / d] = f"{n}" if d == 1 else f"{n}/{d}"
    return dict(sorted(out.items()))


def period_ratios(periods_s, primes=(2, 3), max_den: int = 4, max_ratio: float = 64.0,
                  max_fraction: float = 4.0, tol: float = 0.03) -> dict:
    """Whether a set of periods nests, the way beat, bar and phrase do.

    Metre needs periods in small whole-number ratios, so that one cycle fits a whole number of
    times inside the next. This takes periods from any source (machine on/off cycles, peaks of
    :func:`cycle_spectrum`, a schedule) and, for every pair, finds the nearest ratio built from
    ``primes``: a whole number up to ``max_ratio`` (2, 3, 4, 6, 8, 9, 12, 16 ...) or, below
    ``max_fraction``, a fraction over a denominator up to ``max_den`` (3/2, 4/3, 8/3) --- and
    calls the pair commensurate when the ratio lies within ``tol`` of it, on a log scale. Pairs
    further apart than ``max_ratio`` are not compared with anything (``nearest`` is ``None``).

    With a tolerance, some ratios pass by chance, and more of them the wider the range, because
    nestable ratios crowd together as they grow. ``chance_per_pair`` is the share of log-uniform
    ratios between 1 and ``max_ratio`` that would pass, which is the rate to compare
    ``n_commensurate / n_pairs`` against.

    Do not feed this from :func:`dominant_cycles` alone. It keeps one period per band, and its
    harmonic rule drops any peak near a low whole multiple of a shorter accepted period, so two
    machines in the same band reach it as one period whatever their ratio. A level series by itself also cannot tell one machine's harmonics from two machines in a
    whole-number ratio; separate the sources first (by state, band or direction).

    Returns ``{"pairs": [...], "n_pairs", "n_commensurate", "chance_per_pair"}``; each pair
    carries ``short_s``, ``long_s``, ``ratio``, ``nearest`` (a label such as ``"8/3"``),
    ``deviation`` (relative) and ``commensurate``.
    """
    cand = _nestable_ratios(primes, max_den, max_ratio, max_fraction)
    vals = np.array(list(cand.keys()))
    labels = list(cand.values())
    half = np.log1p(tol)
    p = sorted(float(x) for x in periods_s if x and np.isfinite(x) and x > 0)
    pairs = []
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            r = p[j] / p[i]
            rec = {"short_s": round(p[i], 3), "long_s": round(p[j], 3), "ratio": round(r, 4),
                   "nearest": None, "deviation": None, "commensurate": False}
            if r <= max_ratio * (1 + tol):
                k = int(np.argmin(np.abs(np.log(r / vals))))
                dev = abs(np.log(r / vals[k]))
                rec.update(nearest=labels[k], deviation=round(float(np.expm1(dev)), 4),
                           commensurate=bool(dev <= half))
            pairs.append(rec)
    # Chance: the share of [0, ln max_ratio] covered by the union of the tolerance intervals.
    top = np.log(max_ratio)
    iv = sorted((max(0.0, np.log(v) - half), min(top, np.log(v) + half)) for v in vals)
    covered, end = 0.0, 0.0
    for a, b in iv:
        if b <= end:
            continue
        covered += b - max(a, end)
        end = b
    chance = covered / top if max_ratio > 1 else 0.0
    return {"pairs": pairs, "n_pairs": len(pairs),
            "n_commensurate": sum(q["commensurate"] for q in pairs),
            "chance_per_pair": round(float(chance), 4)}


def series_onset(series, rise: float = ONSET_RISE):
    """First index where a series passes `rise` of its own floor-to-peak range.

    Deliberately scale-free. It is used to compare series in different units —
    a motion measure in pixels against an acoustic energy — and any rule with
    an absolute threshold would compare the units instead.

    **The default is tuned for a difference, not for an absolute onset.**
    A quarter of a 40 dB floor-to-peak range is 30 dB below the peak, which on
    a recording of a sound-producing action is reached by the action's own
    small noises — an object picked up, a step, a hand on a surface — well
    before the sound the clip is *of*. Measured on the Sound Actions clips,
    where the lead-in sits a median 40 dB below the event peak but 5.5 dB
    above the clip floor and carries such transients, the default returns a
    median 1.78 s early *against another algorithmic onset* --- this same
    function at 0.25 on a linear energy series --- and agrees within a quarter
    second on 17 % of those; ``rise=0.75`` lands +0.01 s and agrees on 77 %.
    That comparison is between two algorithms and not against a person, and
    the two passes used different representations (dB against linear energy),
    on which the same fraction lands tens of frames apart. Read it as a
    consistency check between two conventions, not as accuracy.

    So the choice is not noise versus signal but *which* sound is the onset.
    The default finds the first thing audible above the floor; a higher rise
    finds the event the clip was cut for.

    **The two modalities appear to want opposite fractions, and only one half
    of that is established.** The motion side is: on the same corpus,
    marked by eye from video frames, blind to every computed value, 0.10 and
    0.25 land within a median 0.06 s of what a viewer calls the beginning,
    while 0.50 and 0.75 are late on every clip checked, by a median 0.46 s and
    0.66 s. Seven clips with a markable onset, one observer, marks good to
    about 0.1 s — enough for the direction, not for the decimals. The
    asymmetry has a cause: audio carries a noise floor a low fraction triggers
    on, and motion has a genuinely still lead-in a high fraction sits through
    until the movement is already large.

    :func:`onset_lead` applies the same rule to both series, which is what
    keeps a lead comparable across modalities — and therefore leaves it wrong
    for at least one of them, whichever fraction is chosen. How much of the
    bias survives the subtraction depends on the two series having similar
    shapes; on this material they do not, so the cancellation is an accident
    of how far two errors match rather than a property of the rule. Prefer a
    fraction validated against the modality it is applied to, and where two
    are used, say that the lead is a difference between two
    differently-defined onsets.

    **The high end is a single frame, which is the rule's other weakness.**
    ``hi`` is ``s.max()``, the most outlier-prone statistic available, and it
    sets the crossing level for the whole series. Varying only ``rise``
    between 0.20 and 0.30 across 365 clips moves the onset by more than half a
    second on 31 of them and by more than a second on 9, worst case 5.08 s.
    The clips that move are those whose activity builds rather than starts,
    where the crossing level falls in a region the series passes through
    slowly. Substituting the 90th percentile for the maximum roughly halves
    that — 31 clips to 19 over half a second — for a median shift of 0.08 s,
    and does not fix it, because on those clips there is no single moment to
    find.
    """
    s = np.asarray(series, float)
    s = s[np.isfinite(s)]
    if len(s) < 5:
        return None
    lo, hi = float(np.percentile(s, 5)), float(s.max())
    if hi <= lo:
        return None
    idx = np.flatnonzero(np.asarray(series, float) >= lo + rise * (hi - lo))
    return int(idx[0]) if len(idx) else None


def series_span(series, rise: float = ONSET_RISE):
    """First and last index above ``rise`` of a series' floor-to-peak range.

    :func:`series_onset` answers where something begins. This answers where it
    begins *and stops*, by the same scale-free rule and against the same
    floor-to-peak range, so the two ends are measured on one convention.

    The second index is what a *suffix* needs. In Godøy's decomposition of a
    sound-producing action the excitation has a prefix before the attack and a
    suffix after it, and a measurement of the suffix is a measurement of when
    the action stopped, not of when its sound decayed below a threshold in
    absolute terms. Applied to a motion series it gives the moment the body
    came to rest.

    Every caveat on :func:`series_onset` applies to the first index unchanged,
    and the mirror of it applies to the second: at a low ``rise`` the last
    crossing is the last small noise rather than the end of the event.

    **Censoring is the caller's problem and is not optional.** A series whose
    first index is 0, or whose last is ``len(series) - 1``, was cut before the
    event began or after it ended, and the corresponding duration is a lower
    bound rather than a measurement. On hand-trimmed material this is common:
    of 365 Sound Actions clips, 11 begin already in motion and 22 are still in
    motion at the last frame. Averaging those in biases a prefix-against-suffix
    comparison in exactly the direction such a comparison is about.

    Returns ``(first, last)``, or ``(None, None)`` when the series is too short
    or flat for the range to be defined.
    """
    s = np.asarray(series, float)
    s = s[np.isfinite(s)]
    if len(s) < 5:
        return None, None
    lo, hi = float(np.percentile(s, 5)), float(s.max())
    if hi <= lo:
        return None, None
    idx = np.flatnonzero(np.asarray(series, float) >= lo + rise * (hi - lo))
    return (int(idx[0]), int(idx[-1])) if len(idx) else (None, None)


def onset_lead(first, second, dt: float, rise: float = ONSET_RISE,
               first_rise: float | None = None,
               second_rise: float | None = None) -> dict:
    """How far one series begins before another — an action before its sound.

    A sound-producing action starts well before the sound it produces: an
    intention becomes neural and then muscular activity, then motion in the
    arm and the object, and only at the end an acoustic attack. A sound object
    therefore *embeds* an action, and the silence in front of the attack is
    not empty — it is where the action already is.

    Measured on 180 clips of the Sound Actions corpus, giving `first` a
    quantity-of-motion series from the video and `second` the audio energy on
    the same time grid: motion leads sound by a **median 0.72 s**, and does so
    in **84 %** of clips. The remaining sixth is worth keeping in view rather
    than treating as error — an object already moving when it is struck, or an
    action that happens out of frame, genuinely has no visible lead.

    **One fraction is applied to both series by default**, which keeps the
    units out of the comparison at the cost of a fraction that cannot suit
    both: audio fires early on its own noise floor at a low value, motion
    fires late at a high one. Pass ``first_rise`` and ``second_rise`` to give
    each modality its own.

    That option exists and is deliberately not the default, because only the
    motion fraction has been checked against a person. :data:`AUDIO_RISE` sets
    out why the usual justification for 0.75 does not survive inspection. A
    lead measured with two fractions is a difference between two
    *differently-defined* onsets, which is defensible once both are validated
    and misleading before.

    Returns ``lead_s`` (positive when `first` begins earlier), the two onset
    times, the fraction used for each, and which one led.

    This is the seam between the toolboxes rather than a video function: pass
    a motion series computed wherever motion is computed. It is what makes
    audio–video analysis more than two analyses side by side — the lead is a
    property of the *action*, and neither modality carries it alone.

``lead_s`` is the output this was validated on. ``first_onset_s`` and
    ``second_onset_s`` are returned for inspection and are *not* reliable
    onset times at the default ``rise``: on the Sound Actions clips they sit a
    median 1.78 s early, firing on the action's own handling noises rather
    than on the sound the clip is of. Raise ``rise`` before reading them as
    times — see :func:`series_onset`.
    """
    #: The default is still one fraction for both series. Per-modality
    #: fractions are available and must be asked for, because only the motion
    #: one is validated --- see :data:`AUDIO_RISE`. A default that silently
    #: applied an unvalidated fraction would put it into every figure drawn
    #: from this function without anyone choosing it.
    first_rise = rise if first_rise is None else first_rise
    second_rise = rise if second_rise is None else second_rise
    i = series_onset(first, first_rise)
    j = series_onset(second, second_rise)
    if i is None or j is None:
        return {"lead_s": None, "first_onset_s": None, "second_onset_s": None,
                "leads": "", "reason": "one series has no onset to find"}
    lead = (j - i) * dt
    return {"lead_s": round(float(lead), 4),
            "first_onset_s": round(i * dt, 4),
            "second_onset_s": round(j * dt, 4),
            "first_rise": first_rise,
            "second_rise": second_rise,
            "leads": "first" if lead > 0 else ("second" if lead < 0 else "neither"),
            "reason": ""}


def floor_occupancy(F: dict, within_db: float = AT_FLOOR_WITHIN_DB,
                    pct: float = 5.0) -> dict:
    """How much of a session sits at its own noise floor.

    :func:`floor_suspicion` asks whether a *band's* floor is self-noise. It
    is the right question and it has a limit: across a whole sensor network
    it can fire for every node, because every recorder's top octaves are its
    own hiss during quiet hours. It therefore cannot separate "this band is
    the recorder" from "this room was empty all week".

    This asks the second question. Each second's broadband level is compared
    against the session's own ``pct``-percentile floor, and the fraction
    within ``within_db`` of it is returned. A living room in use spends
    little time there; a bedroom occupied only to sleep spends most of the
    week there. That is a description of how a room is used, not a fault in
    the recorder — a distinction this corpus cost several hours to learn,
    when a microphone in a mostly-empty bedroom was diagnosed as dead.

    Being each session against its own floor, the measure does not move with
    recording gain, and so is comparable across uncalibrated instruments in
    a way an absolute level is not.

    Measured across the SINS network, one week each: the living-room and
    kitchen nodes sit at their own floor 28-56 % of the time (median 2.4-9.8
    dB above it), while the bedroom node sits there **96 %** of the time,
    a median of 0.4 dB above. One number, and it names the room.

    Returns ``{"at_floor_fraction", "floor_db", "median_above_floor_db"}``.
    """
    op = np.asarray(F["oct_pow"], float)
    if op.ndim != 2 or not len(op):
        return {"at_floor_fraction": None, "floor_db": None,
                "median_above_floor_db": None}
    lvl = 10 * np.log10(op.sum(axis=1) + EPS)
    floor = float(np.percentile(lvl, pct))
    above = lvl - floor
    return {"at_floor_fraction": round(float((above <= within_db).mean()), 3),
            "floor_db": round(floor, 1),
            "median_above_floor_db": round(float(np.median(above)), 1)}


def floor_suspicion(F: dict, chunk_s: float = 300.0, pct: float = 10.0,
                    spread_thresh_db: float = FLOOR_SPREAD_THRESH_DB,
                    min_chunks: int = 6, hf_min_hz: float = 2000.0) -> dict:
    """Flag high-frequency band floors that look like recorder self-noise.

    A genuine room background breathes: its low-percentile level moves with
    the day, the weather and the building. A microphone's self-noise floor
    does not — it is abnormally flat over time (and typically spectrally
    smooth). The consequence is that any L90-derived descriptor weighted
    towards the top of the spectrum (LA90 in particular) can be measuring
    the recorder rather than the room.

    The figures this default was originally justified by came from a single
    living room. Re-measured across all 84 node-sessions of the SINS corpus
    (2026-08-13), the median spread of this statistic per octave band is:

        32 Hz 5.17 | 63 4.54 | 125 2.76 | 250 2.96 | 500 1.85
        1 kHz 1.54 | 2 kHz 0.51 | 4 kHz 0.34 | 8 kHz 0.29

    which supports the check but not the margin the docstring used to claim.
    "Every band below 1 kHz varies by 2.4–5.3 dB" was true of that one room
    and is not true of the corpus: 500 Hz and 1 kHz sit at 1.85 and 1.54.
    What the corpus does support is the separation above ``hf_min_hz``,
    where the flaggable bands sit at 0.29–0.51 against a 1.5 dB threshold.
    The check is correspondingly conservative at 2 kHz, whose 95th
    percentile reaches 1.67 and so escapes flagging in a minority of
    sessions.

    A caution for anyone using this on SINS itself: the threshold was chosen
    from that corpus, so a flag here is not independent evidence about it.
    Report 20 of the Sound Spaces series establishes the same conclusion from
    measurements that do not pass through this function, and cites those
    rather than this flag, for exactly that reason.

    The check works on the cached 1 s octave-band powers: the session is
    cut into ``chunk_s`` chunks, each chunk's ``pct``-percentile band level
    is that chunk's floor, and the temporal spread of the floor is taken as
    the median minus the 5th-percentile chunk floor — a low-tail statistic,
    so chunks whose floor is raised by activity (television, dishes) do not
    hide a pinned quiet-time floor. A band centred at or above
    ``hf_min_hz`` whose spread is below ``spread_thresh_db`` is suspect.
    The 1.5 dB default sits between the SINS self-noise band (≤ 0.8 dB
    over a week) and the quietest genuinely acoustic bands there
    (≥ 2.4 dB), with at least 0.7 dB of margin to each side. Bands with no
    content below the Nyquist frequency, and sessions shorter than
    ``min_chunks`` chunks (30 min at the defaults), are never flagged.

    This is an annotation, not a correction: no descriptor value changes.
    Returns ``floor_suspect`` (bool), the affected band range
    ``floor_suspect_lo_hz``/``floor_suspect_hi_hz`` (band edges, Hz), and
    ``floor_spread_db`` (the smallest spread among the flagged bands);
    the last three are None when nothing is flagged.
    """
    from .features import OCT_CENTERS
    out = {"floor_suspect": False, "floor_suspect_lo_hz": None,
           "floor_suspect_hi_hz": None, "floor_spread_db": None}
    op = F.get("oct_pow")
    if op is None or len(op) == 0:
        return out
    rows = max(1, int(round(chunk_s)))          # 1 s frames per chunk
    nchunk = len(op) // rows
    if nchunk < min_chunks:
        return out
    lvl = db(np.asarray(op[:nchunk * rows], np.float64))
    floors = np.percentile(lvl.reshape(nchunk, rows, lvl.shape[1]),
                           pct, axis=1)         # (nchunk, nband)
    spread = (np.percentile(floors, 50, axis=0)
              - np.percentile(floors, 5, axis=0))
    centers = np.asarray(OCT_CENTERS, float)[:lvl.shape[1]]
    nyq = float(F.get("fs", 48000)) / 2
    med = np.median(floors, axis=0)
    flagged = ((centers >= hf_min_hz) & (centers / np.sqrt(2) < nyq)
               & (spread < spread_thresh_db) & (med > -119.0))
    if flagged.any():
        idx = np.flatnonzero(flagged)
        out.update({
            "floor_suspect": True,
            "floor_suspect_lo_hz": int(round(centers[idx[0]] / np.sqrt(2))),
            "floor_suspect_hi_hz": int(round(min(centers[idx[-1]]
                                                 * np.sqrt(2), nyq))),
            "floor_spread_db": round(float(spread[idx].min()), 2),
        })
    return out


def circular_stats(az_deg, weights=None):
    """Energy-weighted circular mean (deg) and resultant length R."""
    from .circstats import mean_resultant
    mu, R = mean_resultant(np.radians(np.asarray(az_deg, float)), weights)
    return float(np.degrees(mu)), R


def summarize(F: dict) -> dict:
    """Session descriptor dict from concatenated features (see features.load_features)."""
    fast, fasta = F["fast_db"], F["fast_dba"]
    dt = float(np.median(np.diff(F["t_fast"]))) if len(F["t_fast"]) > 1 else 0.125
    leq = db(np.mean(10 ** (fast.astype(np.float64) / 10)))
    laeq = db(np.mean(10 ** (fasta.astype(np.float64) / 10)))
    l10, l50, l90 = (float(np.percentile(fast, q)) for q in (90, 50, 10))
    events, bg = detect_events(fast, dt)
    dur = float(len(F["t"]))  # 1 s per feature frame; robust across take gaps

    p = F["rms_w"].astype(np.float64) ** 2
    e_fg = p >= np.percentile(p, 75)
    e_bg = p <= np.percentile(p, 25)
    # direction is full 3-D (ambix), lateral-only (stereo), or absent (mono);
    # emit None for whatever this recording's channel layout cannot support
    az = np.asarray(F["az"], float)
    el = np.asarray(F["el"], float)
    psi = np.asarray(F["diffuse"], float)
    fin_az = np.isfinite(az)
    if fin_az.any():
        az_mean, R = circular_stats(az[fin_az], weights=p[fin_az])
        fg_az = e_fg & fin_az
        az_fg = (circular_stats(az[fg_az], weights=p[fg_az])[0]
                 if fg_az.any() else az_mean)
    else:
        az_mean = R = az_fg = None
    el_fg = (float(np.nanmedian(el[e_fg])) if np.isfinite(el[e_fg]).any()
             else None)
    has_psi = np.isfinite(psi).any()

    return {
        "duration_min": round(dur / 60, 1),
        "leq_dbfs": round(float(leq), 1),
        "laeq_dbfs": round(float(laeq), 1),
        "laeq_trim5_dbfs": round(trimmed_leq(fasta, 5.0), 1),
        "leq_minus_laeq_db": round(float(leq - laeq), 1),
        "L10": round(l10, 1), "L50": round(l50, 1), "L90": round(l90, 1),
        "dynamics_L10_L90": round(l10 - l90, 1),
        "events_per_min": round(len(events) / max(dur / 60, 1e-9), 1),
        "event_median_dur_s": round(float(np.median(
            [(e["i1"] - e["i0"] + 1) * dt for e in events])), 2) if events else None,
        "centroid_median_hz": int(np.median(F["centroid"])),
        "flatness_median": round(float(np.median(F["flatness"])), 3),
        "diffuseness_median": round(float(np.nanmedian(psi)), 2) if has_psi else None,
        "diffuseness_iqr": round(float(np.nanpercentile(psi, 75)
                                       - np.nanpercentile(psi, 25)), 2)
        if has_psi else None,
        "azimuth_mean_deg": round(az_mean, 0) if az_mean is not None else None,
        "azimuth_R": round(R, 2) if R is not None else None,
        "azimuth_fg_deg": round(az_fg, 0) if az_fg is not None else None,
        "elevation_fg_median_deg": round(el_fg, 0) if el_fg is not None else None,
        "n_events": len(events),
        "emergence_db": round(float(laeq - np.percentile(fasta, 10)), 1),
        "intermittency_ratio_pct": round(intermittency_ratio(fasta, dt), 1),
        **floor_suspicion(F),
    }


def decay_time(x: np.ndarray, fs: int, bands=((250, 500), (500, 1000),
               (1000, 2000), (2000, 4000), (4000, 8000))) -> dict:
    """T60 estimates from an impulse via truncated Schroeder integration.

    The decay is truncated at the first re-attack (envelope rising >= 8 dB
    above its running minimum) and at the noise floor; a linear fit of
    -5 dB .. max(-35 dB, floor + 8 dB) is extrapolated to 60 dB.
    Returns {band: (T60, dynamic_range_db)}.
    """
    from scipy import signal as sg
    pk_i = int(np.abs(x).argmax())
    env_bb = sg.convolve(x ** 2, np.ones(480) / 480, "same")
    tail = 10 * np.log10(env_bb[pk_i:pk_i + 3 * fs] + 1e-15)
    run_min = np.minimum.accumulate(tail)
    re = np.flatnonzero((tail - run_min > 8) & (np.arange(len(tail)) > fs // 10))
    cut = int(re[0]) if len(re) else 2 * fs
    out = {}
    for lo, hi in bands:
        sos = sg.butter(4, [lo, hi], "bandpass", fs=fs, output="sos")
        y = sg.sosfilt(sos, x)
        env = sg.convolve(y ** 2, np.ones(240) / 240, "same")
        pk = int(env[max(0, pk_i - 2400):pk_i + 2400].argmax()) + max(0, pk_i - 2400)
        if pk < fs // 4:
            continue
        noise = float(np.median(env[:pk - fs // 8]))
        dr = 10 * np.log10(env[pk] / (noise + EPS))
        if dr < 20:
            continue
        seg = np.maximum(y[pk:pk + cut] ** 2 - noise, 0)
        sch = np.cumsum(seg[::-1])[::-1]
        sch_db = 10 * np.log10(sch / (sch[0] + EPS) + 1e-15)
        tax = np.arange(len(sch_db)) / fs
        lo_db = max(-35.0, -dr + 8)
        m = (sch_db <= -5) & (sch_db >= lo_db)
        if m.sum() < 150:
            continue
        A = np.vstack([tax[m], np.ones(int(m.sum()))]).T
        slope, _ = np.linalg.lstsq(A, sch_db[m], rcond=None)[0]
        if slope < 0:
            out[f"{lo}-{hi}"] = (round(-60.0 / slope, 2), round(float(dr), 0))
    return out


def transient_candidates(x: np.ndarray, fs: int, n_max: int = 60, min_rise_db: float = 12.0,
                         pre_s: float = 0.5, min_gap_s: float = 2.0) -> list[float]:
    """Times of the sharpest level rises in a recording, for blind decay estimation.

    A transient counts when the 10 ms RMS level exceeds the median level of the preceding
    ``pre_s`` seconds by ``min_rise_db``; the strongest are kept, at least ``min_gap_s``
    apart, so one applause does not supply every candidate.

    Args:
        x: Mono samples.
        fs (int): Sample rate.
        n_max (int): Most candidates to return. Defaults to 60.
        min_rise_db (float): Rise over the preceding level that counts. Defaults to 12 dB.
        pre_s (float): Length of the preceding window. Defaults to 0.5 s.
        min_gap_s (float): Minimum spacing between candidates. Defaults to 2 s.

    Returns:
        list: Candidate times in seconds, strongest first.
    """
    hop = max(int(fs * 0.01), 1)
    n = (len(x) - hop) // hop
    if n < 10:
        return []
    frames = np.lib.stride_tricks.as_strided(x, shape=(n, hop), strides=(x.strides[0] * hop, x.strides[0]))
    lvl = 20 * np.log10(np.sqrt((frames.astype(float) ** 2).mean(1)) + 1e-9)
    w = max(int(pre_s / 0.01), 2)
    pre = np.full(n, np.nan)
    for i in range(w, n):
        pre[i] = np.median(lvl[i - w:i])
    rise = lvl - pre
    order = np.argsort(np.nan_to_num(rise, nan=-1e9))[::-1]
    picks: list[float] = []
    dur = len(x) / fs
    for i in order:
        t = i * hop / fs
        if not np.isfinite(rise[i]) or rise[i] < min_rise_db or t < pre_s + 0.5 or t > dur - 2.0:
            continue
        if all(abs(t - p) > min_gap_s for p in picks):
            picks.append(float(t))
        if len(picks) >= n_max:
            break
    return picks


def decay_from_transients(x: np.ndarray, fs: int, bands: tuple = ((250, 500), (500, 1000), (1000, 2000),
                          (2000, 4000), (4000, 8000)), n_max: int = 60, min_rise_db: float = 12.0,
                          pre_s: float = 0.5, excerpt_s: float = 2.0) -> dict:
    """Blind reverberation estimates from the transients in an ordinary recording.

    :func:`decay_time` wants an impulse. A concert or a session has no impulse but hundreds of
    sharp onsets, each followed by a decay that is the room's until the next sound arrives.
    This picks the sharpest of them (:func:`transient_candidates`), runs :func:`decay_time` on
    an excerpt around each, and reports the per-band distribution. The result is a *coarse*
    estimate: a decay can only be read where the music stops after the transient, so dense,
    continuous material biases it upward, and the interquartile range says how much to trust
    the median. It is the honest number when no measured impulse response exists; measure one
    (`ambiscape sweep` and `ambiscape impulse`) when you can.

    Args:
        x: Mono samples.
        fs (int): Sample rate.
        bands: Octave bands as (lo, hi) pairs.
        n_max (int): Transients examined. Defaults to 60.
        min_rise_db (float): Rise that counts as a transient. Defaults to 12 dB.
        pre_s (float): Pre-roll before each transient in the excerpt. Defaults to 0.5 s.
        excerpt_s (float): Excerpt length. Defaults to 2 s.

    Returns:
        dict: ``candidates`` (times), ``estimates`` (list of ``{"t", "band", "T60", "dr_db"}``),
        ``T60_median`` and ``T60_iqr`` per band, ``n`` per band, and ``T60_mid`` (median over the
        500–2000 Hz bands) with ``n_mid``. Empty lists and NaNs when nothing qualifies.
    """
    cands = transient_candidates(x, fs, n_max=n_max, min_rise_db=min_rise_db, pre_s=pre_s)
    est = []
    for t in cands:
        a = int((t - pre_s) * fs)
        seg = x[a:a + int(excerpt_s * fs)]
        if len(seg) < int(excerpt_s * fs) * 0.9:
            continue
        try:
            d = decay_time(seg, fs, bands=bands)
        except Exception:
            continue
        for band, (t60, dr) in d.items():
            est.append({"t": t, "band": band, "T60": float(t60), "dr_db": float(dr)})
    out: dict = {"candidates": cands, "estimates": est, "T60_median": {}, "T60_iqr": {}, "n": {}}
    mids = []
    for lo, hi in bands:
        key = f"{lo}-{hi}"
        v = np.array([e["T60"] for e in est if e["band"] == key])
        out["n"][key] = int(len(v))
        out["T60_median"][key] = float(np.median(v)) if len(v) else float("nan")
        out["T60_iqr"][key] = float(np.percentile(v, 75) - np.percentile(v, 25)) if len(v) > 1 else float("nan")
        if key in ("500-1000", "1000-2000"):
            mids.extend(v.tolist())
    out["T60_mid"] = float(np.median(mids)) if mids else float("nan")
    out["n_mid"] = len(mids)
    return out


RELEASE_BANDS = ((125, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000))


def _reverse_band_power(x: np.ndarray, fs: int, band, hop: int, chunk: int = 2 ** 22) -> np.ndarray:
    """Mean power per ``hop`` samples of ``x`` band-passed in reversed time.

    Filtering the time-reversed signal moves the filter's own ringing to before each event
    instead of after it, so a decay read after a release carries the room and not the filter
    (Jacobsen and Rindel's time-reversed analysis). ``band`` None skips the filter. Works in
    chunks with the filter state carried over, so memory stays constant.
    """
    from scipy import signal as sg
    n = len(x) // hop
    xr = np.asarray(x[:n * hop])[::-1]
    sos = None if band is None else sg.butter(4, list(band), "bandpass", fs=fs, output="sos")
    zi = None if sos is None else np.zeros((sos.shape[0], 2))
    step = max(hop, (chunk // hop) * hop)
    out = np.empty(n)
    for a in range(0, n * hop, step):
        seg = xr[a:a + step].astype(np.float64)
        if sos is not None:
            seg, zi = sg.sosfilt(sos, seg, zi=zi)
        k = len(seg) // hop
        out[a // hop:a // hop + k] = (seg[:k * hop].reshape(k, hop) ** 2).mean(1)
    return out[::-1]


def _smooth_db(p: np.ndarray, n: int) -> np.ndarray:
    from scipy.ndimage import uniform_filter1d
    if n > 1:
        p = uniform_filter1d(p, n, mode="nearest")
    return 10 * np.log10(np.maximum(p, 0) + EPS)


def _running_floor_db(level_db: np.ndarray, dt: float, win_s: float = 60.0, pct: float = 5.0,
                      block_s: float = 0.1) -> np.ndarray:
    """Low percentile of 100 ms block levels in a sliding window, back on the input grid."""
    k = max(1, int(round(block_s / dt)))
    m = len(level_db) // k
    if m < 3:
        return np.full(len(level_db), float(np.percentile(level_db, pct)) if len(level_db) else 0.0)
    blk = 10 * np.log10((10 ** (level_db[:m * k] / 10)).reshape(m, k).mean(1) + EPS)
    w = min(m, max(3, int(round(win_s / block_s))))
    fl = percentile_filter(blk, pct, size=w, mode="nearest")
    return np.interp(np.arange(len(level_db)), (np.arange(m) + 0.5) * k, fl)


def _follow_decay(L: np.ndarray, F: np.ndarray, i: int, reattack_db: float, max_n: int) -> tuple:
    """From frame ``i``, where the free decay ends: a re-attack, the floor, or ``max_n`` frames.

    Returns (end index, reason, lowest level reached before the end).
    """
    seg = L[i:i + max_n]
    if not len(seg):
        return i, "end", np.nan
    run_min = np.minimum.accumulate(seg)
    re = np.flatnonzero(seg > run_min + reattack_db)
    fl = np.flatnonzero(seg <= F[i:i + max_n] + 3.0)
    j_re = int(re[0]) if len(re) else len(seg)
    j_fl = int(fl[0]) if len(fl) else len(seg)
    j = min(j_re, j_fl)
    why = "reattack" if j_re <= j_fl and len(re) else ("floor" if len(fl) else "max")
    return i + j, why, float(seg[:max(j, 1)].min())


def release_candidates(x: np.ndarray, fs: int, detect_band=(250, 4000), hold_s: float = 0.15,
                       plateau_db: float = 3.0, min_drop_db: float = 25.0,
                       min_snr_db: float = 35.0, reattack_db: float = 6.0,
                       max_decay_s: float = 3.0, hop_s: float = 0.005) -> list[dict]:
    """Note releases followed by a free decay, for the interrupted-source method.

    A wind player's note is a sustained source that stops abruptly: the player stops the air,
    and the room decays on its own until the next note. That is the excitation of the ISO 3382
    interrupted-noise method, played rather than switched. A release counts here when the
    level in ``detect_band`` has held within ``plateau_db`` of its median for ``hold_s``, at
    least ``min_snr_db`` above the running floor, then falls below the plateau and keeps
    falling by at least ``min_drop_db`` before the next re-attack (a rise of ``reattack_db``
    over the running minimum) or the floor.

    The plateau condition is what separates a release from a diminuendo, and it is not a
    proof: a note faded out by the player at the rate of the room cannot be told from the
    room by level alone. The constants are set for wind and brass playing and for speech.

    Args:
        x: Mono samples.
        fs (int): Sample rate.
        detect_band (tuple): Band (Hz) the release is detected in. Defaults to 250–4000 Hz.
        hold_s (float): Sustained part needed before a release. Defaults to 0.15 s.
        plateau_db (float): Half-width of the sustained level. Defaults to 3 dB.
        min_drop_db (float): Fall needed before the next sound. Defaults to 25 dB.
        min_snr_db (float): Plateau above the running floor. Defaults to 35 dB.
        reattack_db (float): Rise over the running minimum that ends a decay. Defaults to 6 dB.
        max_decay_s (float): Longest decay followed. Defaults to 3 s.
        hop_s (float): Level frame. Defaults to 5 ms.

    Returns:
        list: One dict per release in time order: ``t`` (s, end of the plateau), ``t_end``
        (s, end of the free decay), ``pre_db`` and ``floor_db`` (dBFS), ``range_db`` (fall
        observed), ``ended`` ("reattack", "floor" or "max").
    """
    hop = max(1, int(round(hop_s * fs)))
    dt = hop / fs
    if len(x) < 4 * int(hold_s * fs) + hop * 10:
        return []
    L = _smooth_db(_reverse_band_power(x, fs, detect_band, hop), max(1, int(round(0.01 / dt))))
    F = _running_floor_db(L, dt)
    h = max(2, int(round(hold_s / dt)))
    if len(L) <= h + 2:
        return []
    win = np.lib.stride_tricks.sliding_window_view(L, h)[:-1]      # win[k] = L[k:k+h]
    idx = np.arange(h, len(L))                                      # frame right after window
    med = np.median(win, axis=1)
    span = win.max(1) - win.min(1)
    ok = ((span <= 2 * plateau_db) & (L[idx] < med - plateau_db)
          & (L[idx - 1] >= med - plateau_db) & (med - F[idx] >= min_snr_db))
    out = []
    busy = -1
    max_n = int(round(max_decay_s / dt))
    for k in np.flatnonzero(ok):
        i = int(idx[k])
        if i <= busy:
            continue
        end, why, low = _follow_decay(L, F, i, reattack_db, max_n)
        rng_db = float(med[k] - low)
        busy = end
        if rng_db < min_drop_db:
            continue
        out.append({"t": round(i * dt, 4), "t_end": round(end * dt, 4),
                    "pre_db": round(float(med[k]), 1), "floor_db": round(float(F[i]), 1),
                    "range_db": round(rng_db, 1), "ended": why})
    return out


def _fit_t60(tax, d, hi_db, lo_db, min_pts=10):
    m = (d <= hi_db) & (d >= lo_db)
    if m.sum() < min_pts:
        return np.nan
    slope = np.polyfit(tax[m], d[m], 1)[0]
    return -60.0 / slope if slope < 0 else np.nan


def _band_decay(L, Ls, F, i0, i_end, dt, hold_n, fit_db, span_db, min_span_db, reattack_db,
                step_db=5.0, settle=1.2):
    """Per-release decay in one band; returns (record or None, refusal reason).

    ``L`` is the band level used for the fit, ``Ls`` a more heavily smoothed copy used only to
    find a re-attack, since a narrow band of reverberant sound fades and swells by several dB
    on its own. Every ``span_db`` range starting at ``fit_db[0]`` and then every ``step_db``
    lower, down to 10 dB above the floor, is fitted. The first straight range that is not
    more than ``settle`` times slower than the next one down is kept: a player who tapers the
    note before stopping makes the top of the fall slower than the room, never faster, and
    the decay has settled where consecutive ranges agree. Taking the steepest range instead
    would pick the luckiest fluctuation and read the room short.
    """
    pre_win = L[max(0, i0 - hold_n):max(1, i0 - int(round(0.02 / dt)))]
    if not len(pre_win):
        return None, "shape"
    pre = float(np.median(pre_win))
    if np.any(pre_win - pre < fit_db[0]):          # the band itself was not sustained
        return None, "shape"
    dr = pre - float(F[i0])
    bottom = max(fit_db[1], -dr + 10.0)            # lowest level a fit may reach
    if fit_db[0] - bottom < min_span_db:
        return None, "range"
    a = max(0, i0 - int(round(0.02 / dt)))
    d = L[a:i_end] - pre
    if len(d) < 5:
        return None, "gap"
    ds = Ls[a:i_end] - pre
    run_min = np.minimum.accumulate(ds)
    re = np.flatnonzero(ds > run_min + reattack_db)
    if len(re):
        d = d[:int(re[0])]
    span = min(span_db, fit_db[0] - bottom)
    fits, why = [], "gap"
    hi = fit_db[0]
    while hi - span >= bottom - 1e-9:
        lo = hi - span
        k_hi = np.flatnonzero(d <= hi)
        if not len(k_hi):
            break
        k_lo = np.flatnonzero(d[k_hi[0]:] <= lo)
        if not len(k_lo):
            break                                    # this range not reached before the end
        if int(k_lo[0]) < 10:
            why = "resolution" if why == "gap" else why
            hi -= step_db
            continue                                 # fell through the range within 10 frames
        seg = d[k_hi[0]:k_hi[0] + int(k_lo[0]) + 1]
        tax = np.arange(len(seg)) * dt
        t60 = _fit_t60(tax, seg, hi, lo)
        mid = (hi + lo) / 2
        t_a, t_b = _fit_t60(tax, seg, hi, mid, 5), _fit_t60(tax, seg, mid, lo, 5)
        if not (np.isfinite(t60) and np.isfinite(t_a) and np.isfinite(t_b)) \
                or not 0.5 <= t_a / t_b <= 2.0:
            why = "shape" if why in ("gap", "resolution") else why
            hi -= step_db
            continue                                 # bent: breath, a second source, a taper
        fits.append((float(t60), hi, lo, int(k_hi[0])))
        hi -= step_db
    if not fits:
        return None, why
    best = fits[-1]
    for f, g in zip(fits[:-1], fits[1:]):
        if g[1] == f[1] - step_db and f[0] <= settle * g[0]:
            best = f
            break
    i_r = i0 - a
    j30 = i_r + int(round(0.03 / dt))
    return {"T60": best[0], "start_db": best[1], "fit_db": round(best[1] - best[2], 1),
            "t_start": (best[3] - i_r) * dt, "dr_db": round(dr, 1), "pre_db": round(pre, 1),
            "drop_30ms_db": round(float(-d[j30]), 1) if j30 < len(d) else np.nan}, ""


def _system_t60(fs, band, hop, smooth_n, fit_db):
    """What the analysis chain itself reads as a decay: noise switched off into silence.

    Read from the times at which the chain's output crosses the two ends of ``fit_db``, since
    the fall can be too quick for a fit on the frame grid.
    """
    rng = np.random.default_rng(0)
    n = int(0.6 * fs)
    x = np.concatenate([rng.standard_normal(n), 1e-9 * rng.standard_normal(n)])
    L = _smooth_db(_reverse_band_power(x, fs, band, hop), smooth_n)
    i0 = n // hop
    pre = float(np.median(L[i0 - int(0.2 * fs / hop):i0 - smooth_n]))
    d = L[i0 - 2 * smooth_n:] - pre
    a, b = np.flatnonzero(d <= fit_db[0]), np.flatnonzero(d <= fit_db[1])
    if not len(a) or not len(b):
        return np.nan
    span = max(int(b[0]) - int(a[0]), 1) * hop / fs
    return float(60.0 / (fit_db[0] - fit_db[1]) * span)


def decay_from_releases(x: np.ndarray, fs: int, bands: tuple = RELEASE_BANDS, releases=None,
                        fit_db: tuple = (-5.0, -45.0), span_db: float = 20.0,
                        min_span_db: float = 15.0, min_t60_s: float = 0.1,
                        sys_factor: float = 2.0, hold_s: float = 0.15, smooth_s: float = 0.01,
                        hop_s: float = 0.001, min_drop_db: float = 25.0,
                        min_snr_db: float = 35.0, plateau_db: float = 3.0,
                        reattack_db: float = 6.0, detect_band=(250, 4000),
                        max_decay_s: float = 3.0, min_releases: int = 5,
                        n_boot: int = 500) -> dict:
    """Reverberation per octave band from the releases of sustained notes.

    The interrupted-source method of ISO 3382 with the musician as the source. Each release
    found by :func:`release_candidates` (or each time in ``releases``) is followed in every
    band, normalised to the band's own sustained level, and the steepest straight
    ``span_db`` of its fall (20 dB, a T20) between ``fit_db[0]`` and ``fit_db[1]`` is fitted
    and extrapolated to 60 dB. The steepest part is taken, not the first, because a player
    often tapers a note before stopping it, and a taper can only make the fall slower than
    the room, never faster.

    A release is refused, and counted under ``refused``, when the band was not itself
    sustained or fell through every range in a straight line too seldom (``shape``: a bent
    decay, from breath noise, a second source or a taper that never stopped), when the floor
    leaves less than ``min_span_db`` of range 10 dB above it (``range``), when the next note
    comes before 20 dB of decay (``gap``), or when the fall is faster than the analysis can
    resolve (``resolution``). Bands are filtered in reversed time, so the filter's ringing
    falls before the release rather than into the decay; the chain's own decay, ``T_sys``,
    is measured on noise switched off into silence, and a decay shorter than ``sys_factor``
    × ``T_sys`` or ``min_t60_s`` is a dry release, not a room. A band with fewer than
    ``min_releases`` accepted decays reports nothing.

    What comes back per band is the median of the accepted decays with a bootstrap 90 %
    interval and the interquartile range. ``drop_30ms_db``, how far the level falls in the
    first 30 ms, grows with the direct-to-reverberant ratio at the microphone. In the lowest
    bands of a brass instrument the air column's own ring-down adds to the room's;
    ``T60_p10``, the shortest tenth of the accepted decays, bounds source and chain together
    from above. On a synthetic note train in a room of known T60 the median comes within
    10 % in every octave band from 125 Hz to 8 kHz.

    Args:
        x: Mono samples (average the channels of a stereo file first).
        fs (int): Sample rate.
        bands: Octave bands as (lo, hi) pairs. Defaults to 125–8000 Hz.
        releases (list): Release times in seconds to use instead of detecting them, for
            example to read the same releases on two devices. Each is followed to its
            re-attack.
        fit_db (tuple): Levels, relative to the sustained level, between which the fitted range may
            lie. Defaults to −5 to −45 dB.
        span_db (float): Width of the fitted range. Defaults to 20 dB.
        min_span_db (float): Narrowest range accepted when the floor raises the bottom.
        min_t60_s (float): Shortest decay accepted. Defaults to 0.1 s.
        sys_factor (float): Shortest decay accepted as a multiple of ``T_sys``.
        hold_s (float): Passed to :func:`release_candidates`.
        plateau_db (float): Passed to :func:`release_candidates`.
        min_drop_db (float): Passed to :func:`release_candidates`.
        min_snr_db (float): Passed to :func:`release_candidates`.
        reattack_db (float): Passed to :func:`release_candidates`.
        detect_band (tuple): Passed to :func:`release_candidates`.
        max_decay_s (float): Passed to :func:`release_candidates`.
        smooth_s (float): Envelope smoothing. Defaults to 10 ms.
        hop_s (float): Envelope frame. Defaults to 1 ms.
        min_releases (int): Fewest decays a band needs before it reports anything.
        n_boot (int): Bootstrap resamples for the interval of the median.

    Returns:
        dict: ``releases`` (as from :func:`release_candidates`), ``n_releases``,
        ``estimates`` (per release and band: ``t``, ``band``, ``T60``, ``start_db``,
        ``fit_db``, ``t_start``, ``dr_db``, ``drop_30ms_db``), ``refused`` (per band, counts
        by reason, with ``too_few`` when fewer than ``min_releases`` were accepted), ``bands``
        (per band: ``n``, ``T60_median``, ``T60_ci90``, ``T60_iqr``, ``T60_p10``,
        ``drop_30ms_db``, ``dr_db``, ``T_sys``) and ``T60_mid`` (median over the 500–1000
        and 1000–2000 Hz decays). NaN and zero counts, never a boundary value, where nothing
        qualifies.
    """
    x = np.asarray(x)
    if x.ndim != 1:
        raise ValueError("decay_from_releases wants mono samples; average the channels first")
    det = dict(detect_band=detect_band, hold_s=hold_s, plateau_db=plateau_db,
               min_drop_db=min_drop_db, min_snr_db=min_snr_db, reattack_db=reattack_db,
               max_decay_s=max_decay_s)
    if releases is None:
        rel = release_candidates(x, fs, **det)
    else:
        hop5 = max(1, int(round(0.005 * fs)))
        dt5 = hop5 / fs
        Lb = (_smooth_db(_reverse_band_power(x, fs, detect_band, hop5), 2)
              if len(x) > hop5 * 10 else np.array([]))
        Fb = _running_floor_db(Lb, dt5) if len(Lb) else Lb
        rel = []
        for t in releases:
            i = int(round(t / dt5))
            if not 0 < i < len(Lb):
                continue
            end, why, low = _follow_decay(Lb, Fb, i, reattack_db, int(round(max_decay_s / dt5)))
            pre = float(np.median(Lb[max(0, i - int(hold_s / dt5)):i]))
            rel.append({"t": float(t), "t_end": round(end * dt5, 4), "pre_db": round(pre, 1),
                        "floor_db": round(float(Fb[i]), 1), "range_db": round(pre - low, 1),
                        "ended": why})
    hop = max(1, int(round(hop_s * fs)))
    dt = hop / fs
    sm = max(1, int(round(smooth_s / dt)))
    hold_n = int(round(hold_s / dt))
    out: dict = {"releases": rel, "n_releases": len(rel), "estimates": [], "refused": {},
                 "bands": {}}
    rng = np.random.default_rng(0)
    mids = []
    for lo, hi in bands:
        key = f"{lo}-{hi}"
        t_sys = _system_t60(fs, (lo, hi), hop, sm, (-5.0, -25.0)) if hi < fs / 2 else np.nan
        floor_t60 = max(min_t60_s, sys_factor * t_sys if np.isfinite(t_sys) else min_t60_s)
        refused = {"range": 0, "gap": 0, "shape": 0, "resolution": 0, "too_few": 0}
        recs = []
        if rel and hi < fs / 2:
            P = _reverse_band_power(x, fs, (lo, hi), hop)
            L = _smooth_db(P, sm)
            Ls = _smooth_db(P, max(sm, int(round(0.05 / dt))))
            del P
            F = _running_floor_db(L, dt)
            guard = int(round((0.02 + 3.0 / lo) / dt))
            for r in rel:
                i0 = int(round(r["t"] / dt))
                if r["ended"] == "reattack":
                    i_end = min(len(L), int(round(r["t_end"] / dt)) - guard)
                else:
                    i_end = min(len(L), i0 + int(round(max_decay_s / dt)))
                if i0 <= hold_n or i_end <= i0:
                    refused["gap"] += 1
                    continue
                rec, why = _band_decay(L, Ls, F, i0, i_end, dt, hold_n, fit_db, span_db,
                                       min_span_db, reattack_db)
                if rec is None:
                    refused[why] += 1
                    continue
                if rec["T60"] < floor_t60:
                    refused["resolution"] += 1
                    continue
                rec["t"] = r["t"]
                recs.append(rec)
            del L, Ls, F
        if len(recs) < min_releases:
            refused["too_few"] = len(recs)
            recs = []
        v = np.array([r["T60"] for r in recs])
        b = {"n": len(recs), "T_sys": round(t_sys, 3) if np.isfinite(t_sys) else np.nan,
             "T60_median": float(np.median(v)) if len(v) else np.nan,
             "T60_ci90": [np.nan, np.nan],
             "T60_iqr": float(np.percentile(v, 75) - np.percentile(v, 25)) if len(v) > 1 else np.nan,
             "T60_p10": float(np.percentile(v, 10)) if len(v) else np.nan,
             "drop_30ms_db": float(np.nanmedian([r["drop_30ms_db"] for r in recs])) if recs else np.nan,
             "dr_db": float(np.median([r["dr_db"] for r in recs])) if recs else np.nan}
        if len(v) and n_boot:
            bs = np.median(rng.choice(v, (n_boot, len(v))), axis=1)
            b["T60_ci90"] = [float(np.percentile(bs, 5)), float(np.percentile(bs, 95))]
        for r in recs:
            out["estimates"].append({"t": r["t"], "band": key, "T60": round(r["T60"], 3),
                                     "start_db": r["start_db"], "fit_db": r["fit_db"],
                                     "t_start": round(r["t_start"], 3), "dr_db": r["dr_db"],
                                     "drop_30ms_db": r["drop_30ms_db"]})
        out["bands"][key] = b
        out["refused"][key] = refused
        if key in ("500-1000", "1000-2000"):
            mids.extend(v.tolist())
    out["T60_mid"] = float(np.median(mids)) if mids else np.nan
    out["n_mid"] = len(mids)
    return out


def pick_segments(F: dict, n=4, seg_s=600.0) -> list[dict]:
    """Suggest representative windows: quietest, most active, median-typical,
    and (if present) the strongest state transition.

    Kinds can coincide: a session barely longer than one window has only
    one window to offer, and a stationary room has no most-active minute
    to distinguish from its quietest one. Coincident kinds are returned
    once, the window keeping the first kind's name and listing the others
    under ``also`` — so the degeneracy is visible rather than presented as
    several identical "representative" segments.
    """
    t, fast = F["t_fast"], F["fast_db"]
    dt = float(np.median(np.diff(t)))
    win = max(1, int(seg_s / dt))
    if len(fast) < win:
        return [dict(kind="whole", t0=float(t[0]), dur=float(t[-1] - t[0]))]
    k = np.ones(win) / win
    m_lvl = np.convolve(10 ** (fast.astype(np.float64) / 10), k, "valid")
    var = np.convolve((fast - fast.mean()) ** 2, k, "valid")
    cands = [("quietest", float(t[int(np.argmin(m_lvl))])),
             ("most_active", float(t[int(np.argmax(var))])),
             ("typical", float(t[int(np.argmin(np.abs(
                 db(m_lvl) - np.median(db(m_lvl)))))]))]
    smooth = median_filter(fast, size=max(3, int(30 / dt)) | 1)
    jump = np.abs(np.diff(smooth))
    if jump.max() > 6:
        cands.append(("transition",
                      float(max(t[0], t[int(np.argmax(jump))] - seg_s / 2))))
    picks: list[dict] = []
    for kind, t0 in cands:
        same = next((p for p in picks if abs(p["t0"] - t0) <= dt), None)
        if same is None:
            picks.append(dict(kind=kind, t0=t0, dur=seg_s))
        else:
            same.setdefault("also", []).append(kind)
    return picks[:n]


def energy_concentration(F: dict, handling_s: float | None = None, trim_pct: float = 5.0) -> dict:
    """How few frames carry an energy average.

    LAeq is a mean of squared pressure, so in a quiet span a handful of loud
    frames can decide it. Returns the number and share of 125 ms frames that
    carry half of the A-weighted energy, LAeq with and without the loudest
    ``trim_pct`` %, LAeq without the first and last ``handling_s`` seconds
    (setting a recorder down and picking it up) when given, the largest peak,
    and the times of the five loudest frames (session seconds).
    """
    la, t = np.asarray(F["fast_dba"], float), np.asarray(F["t_fast"], float)
    p = 10 ** (la / 10.0)
    order = np.argsort(p)[::-1]
    n_half = int(np.searchsorted(np.cumsum(p[order]) / p.sum(), 0.5)) + 1
    out = {"frames": int(p.size), "frames_half_energy": n_half,
           "pct_frames_half_energy": round(100 * n_half / p.size, 3),
           "laeq_dbfs": round(float(10 * np.log10(p.mean())), 1),
           "laeq_trim5_dbfs": round(float(trimmed_leq(la, trim_pct)), 1),
           "max_peak_dbfs": round(float(20 * np.log10(np.max(F["peak"]) + 1e-12)), 1),
           "loudest_s": [round(float(v), 3) for v in t[order[:5]]]}
    if handling_s:
        m = (t > t[0] + handling_s) & (t < t[-1] - handling_s)
        out["handling_s"] = float(handling_s)
        out["laeq_without_ends_dbfs"] = round(float(10 * np.log10(p[m].mean())), 1) if m.any() else None
    return out
