"""Blind decay from note releases: the interrupted-source method on a wind player's notes.

A dry note train (harmonic tones that stop abruptly, with gaps) is convolved with an
exponentially decaying noise impulse response of known T60 per octave band. The estimator
must recover each band's T60, and it must return nothing, not a plausible short value, when
the signal is dry, when the notes run into each other, when the gaps are too short for the
decay to be read, or when the noise floor leaves too little range.
"""
import numpy as np
import pytest
from scipy import signal as sg

import ambiscape as asc

FS = 24000
BANDS = ((125, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000))
T60 = {(125, 250): 1.3, (250, 500): 1.1, (500, 1000): 0.95, (1000, 2000): 0.85,
       (2000, 4000): 0.7, (4000, 8000): 0.5}


def _notes(dur=150.0, gap=(1.3, 2.0), note=(0.35, 0.8), seed=0, ring_out=True):
    """A dry trombone-like note train: harmonic tones with 5 ms releases.

    ``ring_out=False`` cuts the file inside the last note, so that no note has a free decay
    after it, not even the last one.
    """
    rng = np.random.default_rng(seed)
    x = np.zeros(int(dur * FS))
    t = 1.0
    while t < dur - 3.0:
        d = rng.uniform(*note)
        f0 = rng.uniform(110, 350)
        n = int(d * FS)
        tt = np.arange(n) / FS
        tone = sum(np.sin(2 * np.pi * k * f0 * tt + rng.uniform(0, 6.28)) / k ** 0.5
                   for k in range(1, int(9000 / f0)))
        env = np.ones(n)
        a, r = int(0.03 * FS), int(0.005 * FS)
        env[:a] = np.linspace(0, 1, a)
        env[-r:] = np.linspace(1, 0, r)
        i = int(t * FS)
        x[i:i + n] += 0.1 * tone * env * rng.uniform(0.6, 1.0)
        last = i + n // 2
        t += d + (gap if np.isscalar(gap) else rng.uniform(*gap))
    return x if ring_out else x[:last]


def _room_ir(t60=T60, dur=2.5, direct=1.0, seed=1):
    """Exponential-noise IR whose octave bands decay with the given T60s."""
    rng = np.random.default_rng(seed)
    n = int(dur * FS)
    tt = np.arange(n) / FS
    edges = [(20, 125)] + list(t60) + [(8000, FS / 2 - 100)]
    ir = np.zeros(n)
    for lo, hi in edges:
        key = (lo, hi) if (lo, hi) in t60 else (BANDS[0] if hi <= 125 else BANDS[-1])
        sos = sg.butter(4, [lo, hi], "bandpass", fs=FS, output="sos")
        b = sg.sosfiltfilt(sos, rng.standard_normal(n))
        ir += b * 10 ** (-3 * tt / t60[key])
    ir *= 0.05 / np.sqrt(np.mean(ir[:FS // 10] ** 2))
    ir[0] += direct * 0.05 * 8
    return ir


def _wet(x, ir=None, floor=1e-6, seed=2):
    y = sg.fftconvolve(x, _room_ir() if ir is None else ir)[:len(x)]
    return y + floor * np.random.default_rng(seed).standard_normal(len(y))


@pytest.fixture(scope="module")
def wet():
    return _wet(_notes())


@pytest.fixture(scope="module")
def result(wet):
    return asc.decay_from_releases(wet, FS, bands=BANDS)


def test_release_candidates_find_the_note_ends(wet):
    c = asc.release_candidates(wet, FS)
    assert len(c) >= 20
    assert all(r["range_db"] >= 25 for r in c)


@pytest.mark.parametrize("band", BANDS)
def test_recovers_t60_per_band(result, band):
    key = f"{band[0]}-{band[1]}"
    b = result["bands"][key]
    assert b["n"] >= 10, b
    assert abs(b["T60_median"] - T60[band]) < 0.15 * T60[band], (key, b["T60_median"], T60[band])
    lo, hi = b["T60_ci90"]
    assert lo <= b["T60_median"] <= hi


def test_resolution_floor_is_far_below_the_room(result):
    for b in result["bands"].values():
        assert b["T_sys"] < 0.1


def test_a_taper_before_the_stop_does_not_lengthen_the_room():
    """A note faded by 15 dB over 0.4 s and then stopped still gives the room's decay.

    The fade makes the top of each decay slower than the room. The fit moves down to where
    consecutive ranges agree, so the decay is kept and read at the room's rate rather than
    refused as bent (a single fixed range keeps about 40 of the 60 in the 500-1000 Hz band).
    """
    x = _notes()
    env = np.ones(len(x))
    # taper the last 0.4 s of every note: find note ends in the dry signal
    lev = np.abs(x) > 1e-4
    ends = np.flatnonzero(lev[:-1] & ~lev[1:])
    n = int(0.4 * FS)
    for e in ends:
        a = max(0, e - n)
        env[a:e] = np.minimum(env[a:e], 10 ** (np.linspace(0, -15, e - a) / 20))
    out = asc.decay_from_releases(_wet(x * env), FS, bands=BANDS[2:5])
    assert out["bands"]["500-1000"]["n"] >= 50
    for band in BANDS[2:5]:
        b = out["bands"][f"{band[0]}-{band[1]}"]
        assert abs(b["T60_median"] - T60[band]) < 0.15 * T60[band], (band, b["T60_median"])


def test_dry_signal_returns_nothing():
    out = asc.decay_from_releases(_notes() + 1e-6 * np.random.default_rng(3).standard_normal(
        int(150 * FS)), FS, bands=BANDS)
    for key, b in out["bands"].items():
        assert b["n"] == 0, (key, b)
        assert np.isnan(b["T60_median"]) and np.isnan(b["T60_p10"])
    assert np.isnan(out["T60_mid"])


def test_legato_returns_nothing():
    x = _wet(_notes(gap=0.0, note=(0.4, 0.8), ring_out=False))
    out = asc.decay_from_releases(x, FS, bands=BANDS)
    assert all(b["n"] == 0 and np.isnan(b["T60_median"]) for b in out["bands"].values())


def test_short_gaps_return_nothing():
    x = _wet(_notes(gap=0.08, ring_out=False))
    out = asc.decay_from_releases(x, FS, bands=BANDS)
    assert all(b["n"] == 0 and np.isnan(b["T60_median"]) for b in out["bands"].values())


def test_one_release_is_not_enough():
    """The final note of a legato line rings out freely, but one decay is not an estimate."""
    x = _wet(_notes(gap=0.0, note=(0.4, 0.8)))
    out = asc.decay_from_releases(x, FS, bands=BANDS)
    assert out["n_releases"] <= 2
    assert all(np.isnan(b["T60_median"]) and np.isnan(b["T60_median"]) for b in out["bands"].values())


def test_high_noise_floor_returns_nothing():
    x = _wet(_notes(), floor=3e-2)               # about 15-30 dB below the notes
    out = asc.decay_from_releases(x, FS, bands=BANDS)
    assert all(b["n"] == 0 and np.isnan(b["T60_median"]) for b in out["bands"].values())


def test_estimate_does_not_follow_the_detector_threshold(wet):
    a = asc.decay_from_releases(wet, FS, bands=BANDS[2:4], min_drop_db=25.0)
    b = asc.decay_from_releases(wet, FS, bands=BANDS[2:4], min_drop_db=35.0)
    assert b["n_releases"] < a["n_releases"]
    for key in a["bands"]:
        ta, tb = a["bands"][key]["T60_median"], b["bands"][key]["T60_median"]
        assert abs(ta - tb) < 0.1 * ta


def test_given_release_times_are_used(wet):
    c = asc.release_candidates(wet, FS)
    times = [r["t"] for r in c[:12]]
    out = asc.decay_from_releases(wet, FS, bands=BANDS[3:4], releases=times)
    assert out["n_releases"] == 12
    assert {e["t"] for e in out["estimates"]} <= set(times)
    key = "1000-2000"
    assert abs(out["bands"][key]["T60_median"] - T60[(1000, 2000)]) < 0.15 * T60[(1000, 2000)]


def test_short_input_is_empty_not_an_error():
    out = asc.decay_from_releases(np.zeros(FS // 2), FS, bands=BANDS)
    assert out["n_releases"] == 0


def test_cli_releases(tmp_path, capsys):
    import json
    import soundfile as sf
    from ambiscape.cli import main
    wav = tmp_path / "notes.wav"
    sf.write(wav, _wet(_notes(dur=60.0)).astype("float32"), FS)
    assert main(["releases", str(wav), "--json", str(tmp_path / "r.json")]) == 0
    assert "1000-2000 Hz: T60" in capsys.readouterr().out
    assert json.loads((tmp_path / "r.json").read_text())["n_releases"] > 10
