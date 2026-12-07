#!/usr/bin/env python3
"""Regenerate the documentation illustrations.

Synthesises one rich first-order AmbiX session (swinging bells at known
azimuths, an elevated source, a broadband lateral source, mains hum, and a
quiet tail), runs the real analysis commands over it, and copies one
representative PNG per figure type into ``docs/img/``. Everything comes from
the same tested code paths the toolbox ships, so the figures never drift from
the behaviour they illustrate. A few pages need data of another shape, so
the script also synthesises two visits to one room, two years of daily
summaries, a three-zone soundwalk, a compressed day of room frames and a
clip in the STARSS format, each seeded and described where it is made.

Usage:  python docs/generate_figures.py
Deps:   ambiscape[music]  (librosa) for the carillon figure; musiscape for
        the music figure, which is skipped with a note when musiscape is
        not installed, keeping the committed image; Pillow for the room
        frames and for scaling wide figures down.
"""
from __future__ import annotations

import importlib.util
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

FS = 48000
DUR = 120.0
ACTIVE = 90.0            # bells stop here; quiet tail gives an on/off state
HERE = Path(__file__).resolve().parent
IMG = HERE / "img"


# --------------------------------------------------------------- synthesis
def write_bwf(path, data, fs=FS, date="2026-07-17", time="09:00:00",
              order="ambix"):
    x = np.clip(data, -1, 1)
    pcm = (x * 32767).astype("<i2").tobytes()
    trk = {"ambix": ("W", "Y", "Z", "X")}[order]
    desc = "".join(f"zTRK{i+1}={c}\r\n" for i, c in enumerate(trk))
    bext = bytearray(602)
    bext[0:256] = desc.encode().ljust(256, b"\0")[:256]
    bext[256:288] = b"ambiscape-docs".ljust(32, b"\0")
    bext[320:330] = date.encode()
    bext[330:338] = time.encode()
    h, m, s = (int(v) for v in time.split(":"))
    struct.pack_into("<Q", bext, 338, (h * 3600 + m * 60 + s) * fs)
    nch = data.shape[1]
    fmt = struct.pack("<HHIIHH", 1, nch, fs, fs * nch * 2, nch * 2, 16)
    chunks = (b"bext" + struct.pack("<I", len(bext)) + bytes(bext)
              + b"fmt " + struct.pack("<I", len(fmt)) + fmt
              + b"data" + struct.pack("<I", len(pcm)) + pcm)
    Path(path).write_bytes(b"RIFF" + struct.pack("<I", 4 + len(chunks))
                           + b"WAVE" + chunks)
    return Path(path)


def plane_wave(sig, az_deg, el_deg=0.0):
    az, el = np.radians(az_deg), np.radians(el_deg)
    return np.stack([sig, sig * np.sin(az) * np.cos(el), sig * np.sin(el),
                     sig * np.cos(az) * np.cos(el)], axis=1)


def bell(dur_s, active_s, f0, ratios, phases, az, cycle=3.0, fm_cents=3.0,
         seed=1):
    t = np.arange(int(dur_s * FS)) / FS
    rng = np.random.default_rng(seed)
    env = np.zeros(len(t))
    for ph in phases:
        for s in np.arange(ph * cycle, active_s, cycle) + rng.normal(0, 0.01):
            i = int(s * FS)
            if 0 <= i < len(env):
                seg = np.arange(len(t) - i) / FS
                env[i:] = np.maximum(env[i:], np.exp(-seg / 1.2))
    out = np.zeros(len(t))
    for k, r in enumerate(ratios):
        cents = fm_cents * np.sin(2 * np.pi * t / cycle)
        phase = 2 * np.pi * np.cumsum(f0 * r * 2 ** (cents / 1200.0)) / FS
        out += (0.5 ** k) * env * np.sin(phase)
    return plane_wave(0.2 * out, az)


def synth_session(folder, seed=0):
    n = int(DUR * FS)
    t = np.arange(n) / FS
    rng = np.random.default_rng(seed)
    data = np.zeros((n, 4))
    data += bell(DUR, ACTIVE, 480.0, (2.4, 4.0, 6.0), (0.0, 0.35), 30.0, seed=1)
    data += bell(DUR, ACTIVE, 600.0, (2.4, 4.0, 6.0), (0.5,), 60.0, seed=2)
    # broadband lateral source (left), amplitude-modulated ~ speech cadence
    br = rng.standard_normal(n) * (0.4 + 0.6 * (np.sin(2 * np.pi * 0.5 * t) > 0))
    data += plane_wave(0.05 * br, az_deg=-40.0)
    # elevated source (building services) for horizon fractions
    data += plane_wave(0.03 * rng.standard_normal(n), az_deg=120.0, el_deg=35.0)
    # mains hum on the omni (50 Hz + a little 150 Hz), for ENF
    hum = 0.02 * np.sin(2 * np.pi * 50 * t) + 0.006 * np.sin(2 * np.pi * 150 * t)
    data += plane_wave(hum, az_deg=0.0)
    data += 0.01 * rng.standard_normal((n, 4))            # diffuse floor
    folder.mkdir(parents=True, exist_ok=True)
    write_bwf(folder / "scene.wav", data)
    return folder


def synth_network(root, seed=7):
    """Three coupled node sessions (a SINS-style house) for the network figure.

    Envelope ground truth mirrors the network test fixture: the kitchen's
    activity envelope reappears in the hall 0.5 s later at reduced strength,
    and the bedroom carries an unrelated envelope. In the last third of the
    deployment every room falls back to its own independent quiet floor, so
    the density timeline shows the house decoupling when activity stops. The
    node WAVs are written at 16 kHz to keep regeneration cheap; the network
    reads only the 8 Hz level streams, so nothing downstream changes.
    """
    rate, dur, shift, fs = 8.0, 1800.0, 4, 16000   # 0.5 s lag = 4 samples
    m = int(dur * rate) + shift

    def env(sd, smooth=2):
        rng = np.random.default_rng(sd)
        pad = 8 * smooth
        e = np.convolve(rng.standard_normal(m + 2 * pad),
                        np.hanning(2 * smooth + 1), "same")[pad:pad + m]
        return 12 * (e - e.mean()) / e.std()

    e1, e2 = env(seed), env(seed + 1)
    rooms = (("kitchen", e1[shift:m], 30.0),           # leads
             ("hall", 0.8 * e1[:m - shift], 120.0),    # lags kitchen by 0.5 s
             ("bedroom", e2[shift:m], -60.0))          # uncoupled
    quiet = np.arange(m - shift) > 2 * (m - shift) / 3
    for k, (name, e_db, az) in enumerate(rooms):
        e_db = np.where(quiet, 0.2 * env(seed + 20 + k)[:m - shift] - 14.0,
                        e_db)                          # activity stops
        folder = root / name
        folder.mkdir(parents=True, exist_ok=True)
        n = int(dur * fs)
        rng = np.random.default_rng(seed + 10 + k)
        amp = np.interp(np.arange(n) / fs, np.arange(len(e_db)) / rate,
                        10 ** (e_db / 20))
        data = (plane_wave(0.03 * rng.standard_normal(n) * amp, az)
                + 0.001 * rng.standard_normal((n, 4)))
        write_bwf(folder / "take.wav", data, fs=fs, time="07:00:00")
    return root


def synth_array(folder, seed=3, fs=16000, dur=60.0, spacing=0.05, c=343.0):
    """One SINS-style node WAV for the array figures: a band-noise source
    sweeping 20°–160° past a four-mic linear array, silent over 25–35 s so
    only the decorrelated floor remains (the confidence dip and the diffuse
    reading), plus that floor throughout. Returns (wav_path, geometry_path).
    """
    import json as _json
    import soundfile as sf
    folder.mkdir(parents=True, exist_ok=True)
    pos = np.array([[k * spacing, 0.0] for k in range(4)])
    n = int(dur * fs)
    rng = np.random.default_rng(seed)
    src = rng.standard_normal(n)
    S = np.fft.rfft(src)
    fr = np.fft.rfftfreq(n, 1 / fs)
    S[(fr < 200) | (fr > 6000)] = 0
    src = np.fft.irfft(S, n)
    src /= src.std()
    t = np.arange(n) / fs
    src *= np.clip(np.minimum(np.abs(t - 25.0), np.abs(t - 35.0)), 0, 1) \
        ** 2 * ((t < 25.0) | (t > 35.0))          # smooth silent interval
    data = np.zeros((n, 4))
    block = int(0.25 * fs)                        # piecewise-constant angle
    fb = np.fft.rfftfreq(block, 1 / fs)
    for b0 in range(0, n - block + 1, block):
        theta = np.radians(20.0 + 140.0 * b0 / n)
        v = np.array([np.cos(theta), np.sin(theta)])
        Sb = np.fft.rfft(src[b0:b0 + block])
        for m in range(4):
            tau = -float(pos[m] @ v) / c
            data[b0:b0 + block, m] += np.fft.irfft(
                Sb * np.exp(-2j * np.pi * fb * tau), block)
    data += 0.1 * rng.standard_normal((n, 4))     # decorrelated floor
    wav = folder / "node.wav"
    sf.write(str(wav), (0.2 * data).astype(np.float32), fs, subtype="FLOAT")
    geom = folder / "geometry.json"
    geom.write_text(_json.dumps({"mics": pos.tolist(), "c": c}))
    return wav, geom


def array_triangulation(tmp):
    """Three-node triangulation of a source walking across a floor plan
    (the library-call side of the array module). Three nodes, because with
    two the mirror rays of a bearing pair also intersect exactly and many
    fixes are honestly flagged ambiguous; a third ray breaks the tie."""
    from ambiscape import array as arr
    plan = {"nodes": [{"name": "living", "pos": [0.0, 0.0], "axis_deg": 0.0},
                      {"name": "kitchen", "pos": [4.0, 0.0],
                       "axis_deg": 90.0},
                      {"name": "hall", "pos": [2.0, 3.5],
                       "axis_deg": -30.0}]}
    rng = np.random.default_rng(11)
    tt = np.arange(60.0)
    path = np.stack([0.8 + (3.2 - 0.8) * tt / tt[-1],
                     2.8 - (2.8 - 1.2) * tt / tt[-1]], 1)
    streams = []
    for nd in plan["nodes"]:
        v = path - np.asarray(nd["pos"])
        world = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
        theta = np.abs((world - nd["axis_deg"] + 180) % 360 - 180)
        streams.append({"t": tt,
                        "bearing_deg": theta + 0.8 * rng.standard_normal(60),
                        "confidence": np.full(60, 0.85),
                        "clipped": np.zeros(60, bool)})
    tri = arr.triangulate(streams, plan)
    out = tmp / "array_triangulate.png"
    arr.triangulate_figure(tri, plan, out, title="three nodes")
    return out


# ------------------------------------------------ further guide-page figures
def synth_enf(folder, seed=13, fs=8000, dur=3600.0):
    """An hour of mono room tone with mains hum for the ENF figure. The
    grid frequency wanders around 50 Hz as a smoothed seeded random walk
    of a few tens of millihertz, which is what a real grid does over an
    hour; hum at 50, 100 and 150 Hz follows it."""
    rng = np.random.default_rng(seed)
    n = int(dur * fs)
    k = int(dur) + 1                                    # one value a second
    walk = np.cumsum(rng.standard_normal(k))
    walk = np.convolve(walk, np.hanning(121) / np.hanning(121).sum(), "same")
    walk -= walk.mean()
    f_grid = 50.0 + 0.03 * walk / np.abs(walk).max()
    f = np.interp(np.arange(n) / fs, np.arange(k), f_grid)
    ph = 2 * np.pi * np.cumsum(f) / fs
    x = (0.02 * np.sin(ph) + 0.03 * np.sin(2 * ph) + 0.008 * np.sin(3 * ph)
         + 0.01 * rng.standard_normal(n))
    folder.mkdir(parents=True, exist_ok=True)
    write_bwf(folder / "hum.wav", x[:, None], fs=fs, time="21:00:00")
    return folder


def synth_comparison(root, seed=4):
    """Two visits to the demo room for the comparison figure: the morning
    scene of ``synth_session`` and an evening visit two days later in which
    the bells are silent, the voices are louder and the hum carries on, so
    the per-minute level and the azimuth roses differ for a known reason."""
    morning = synth_session(root / "2026-07-17-room-morning", seed=0)
    n = int(DUR * FS)
    t = np.arange(n) / FS
    rng = np.random.default_rng(seed)
    data = np.zeros((n, 4))
    br = rng.standard_normal(n) * (0.4 + 0.6 * (np.sin(2 * np.pi * 0.4 * t) > 0))
    data += plane_wave(0.12 * br, az_deg=-40.0)            # louder voices
    data += plane_wave(0.03 * rng.standard_normal(n), az_deg=120.0, el_deg=35.0)
    hum = 0.02 * np.sin(2 * np.pi * 50 * t) + 0.006 * np.sin(2 * np.pi * 150 * t)
    data += plane_wave(hum, az_deg=0.0)
    data += 0.01 * rng.standard_normal((n, 4))
    evening = root / "2026-07-19-room-evening"
    evening.mkdir(parents=True, exist_ok=True)
    write_bwf(evening / "evening.wav", data, date="2026-07-19",
              time="19:00:00")
    return morning, evening


def synth_corpus(root, seed=12, n_days=730):
    """Two years of daily session summaries for the longitudinal figure:
    seeded synthetic ``ndsi`` values with a July peak, a slight upward
    trend and day-to-day scatter. Only ``summary.json`` is written, since
    the longitudinal layer reads the dated summaries and never the audio."""
    import datetime as _dt
    import json as _json
    rng = np.random.default_rng(seed)
    d0 = _dt.date(2024, 1, 1)
    for k in range(n_days):
        d = d0 + _dt.timedelta(days=k)
        season = np.cos(2 * np.pi * (d.timetuple().tm_yday - 196) / 365.25)
        ndsi = 0.1 + 0.3 * season + 0.05 * k / 365 + 0.12 * rng.standard_normal()
        a = root / f"{d.isoformat()}-garden" / "analysis"
        a.mkdir(parents=True, exist_ok=True)
        (a / "summary.json").write_text(_json.dumps(
            {"date": d.isoformat(), "ndsi": round(float(ndsi), 3)}))
    return root


def synth_walk(folder, seed=6, zone_s=100.0):
    """A five-minute first-order soundwalk through three zones: a road
    (loud, low-heavy traffic noise from one side), a park (a quieter
    diffuse bed with bird chirps) and a courtyard (quiet, with a
    reflective near-diffuse bed). The walker's own footsteps run at
    108 steps per minute throughout, arriving from below."""
    from scipy.signal import butter, sosfilt
    n_z = int(zone_s * FS)
    n = 3 * n_z
    t = np.arange(n) / FS
    rng = np.random.default_rng(seed)
    data = np.zeros((n, 4))
    lo = sosfilt(butter(4, 400, "low", fs=FS, output="sos"),
                 rng.standard_normal(n))
    swell = 1 + 0.6 * np.sin(2 * np.pi * t / 14.0)          # passing cars
    road = np.zeros(n)
    road[:n_z] = (0.25 * lo * swell)[:n_z]
    data += plane_wave(road, az_deg=80.0)
    bed = rng.standard_normal((n, 4))
    level = np.r_[np.full(n_z, 0.010), np.full(n_z, 0.012),
                  np.full(n_z, 0.004)]
    data += bed * level[:, None]
    chirps = np.zeros(n)                                      # park birds
    for c in rng.uniform(zone_s, 2 * zone_s - 1, 90):
        i = int(c * FS)
        m = int(0.12 * FS)
        tc = np.arange(m) / FS
        f = 3500 + 1500 * tc / tc[-1]
        chirps[i:i + m] += np.sin(2 * np.pi * np.cumsum(f) / FS) * np.hanning(m)
    data += plane_wave(0.05 * chirps, az_deg=-30.0, el_deg=20.0)
    step = np.zeros(n)                                        # footsteps
    hp = butter(2, 300, "high", fs=FS, output="sos")
    for s in np.arange(0.3, n / FS - 0.2, 60.0 / 108.0):
        i = int((s + 0.01 * rng.standard_normal()) * FS)
        m = int(0.04 * FS)
        step[i:i + m] += rng.standard_normal(m) * np.exp(-np.arange(m) / (0.008 * FS))
    data += plane_wave(0.15 * sosfilt(hp, step), az_deg=0.0, el_deg=-70.0)
    folder.mkdir(parents=True, exist_ok=True)
    write_bwf(folder / "walk.wav", data, time="14:00:00")
    return folder


def synth_frames(folder, n=120, w=160, h=120, seed=8):
    """Frames of a room over a compressed day for the vision figure: the
    light rises and falls, a warm lamp comes on in the evening, and a
    person crosses the room twice. Seeded synthetic images, one per
    second."""
    from PIL import Image
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    for k in range(n):
        day = max(0.0, np.sin(np.pi * k / 90.0)) if k < 90 else 0.0
        img = np.zeros((h, w, 3))
        win_x = 30 + 100 * k / n                              # moving sunlight
        sun = np.exp(-((xx - win_x) ** 2 + (yy - 40) ** 2) / (2 * 30.0 ** 2))
        img += (0.15 + 0.7 * day * sun)[..., None] * np.array([0.9, 0.95, 1.0])
        if k >= 80:                                           # evening lamp
            lamp = np.exp(-((xx - 130) ** 2 + (yy - 90) ** 2) / (2 * 18.0 ** 2))
            img += 0.8 * lamp[..., None] * np.array([1.0, 0.7, 0.35])
        for a, b in ((25, 40), (95, 110)):                    # a person
            if a <= k < b:
                px = int(10 + (w - 30) * (k - a) / (b - a))
                img[50:110, px:px + 18] = (0.55, 0.25, 0.25)
        img += 0.01 * rng.standard_normal(img.shape)
        Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(
            folder / f"frame_{k:04d}.png")
    return folder


def synth_starss(root, seed=10, fs=24000, dur=60.0):
    """One clip in the STARSS format for the validation figure, with labels
    that are true by construction: music sweeping from 0° to 120° over the
    first 30 s and footsteps at -90° over the last 30 s. The footsteps
    come with a strong floor reflection from another direction, so the
    figure shows the steady class found well and the impulsive class
    pulled away, as on the real folds. Synthetic data, not STARSS."""
    from scipy.signal import butter, sosfilt
    wav_dir, ann_dir = root / "synthetic-foa", root / "metadata"
    wav_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n = int(dur * fs)
    half = n // 2
    data = np.zeros((n, 4))
    mus = sosfilt(butter(4, [150, 2500], "band", fs=fs, output="sos"),
                  rng.standard_normal(n))
    block = int(0.1 * fs)
    for b0 in range(0, half, block):
        az = 120.0 * b0 / half
        data[b0:b0 + block] += plane_wave(0.2 * mus[b0:b0 + block], az)
    steps = np.zeros(n)
    hits = np.arange(half / fs + 0.2, dur - 0.2, 0.55)
    for s in hits:
        i = int(s * fs)
        m = int(0.05 * fs)
        steps[i:i + m] += rng.standard_normal(m) * np.exp(-np.arange(m) / (0.01 * fs))
    data += plane_wave(0.4 * steps, -90.0)
    refl = np.roll(steps, int(0.004 * fs))                   # floor reflection
    data += plane_wave(0.36 * refl, 40.0, el_deg=-50.0)
    data += 0.004 * rng.standard_normal((n, 4))
    import soundfile as sf
    stem = "fold0_room0_mix001"
    sf.write(str(wav_dir / f"{stem}.wav"), data.astype(np.float32), fs,
             subtype="FLOAT")
    rows = []
    for fr in range(int(dur / 0.1)):
        t0 = fr * 0.1
        if t0 < dur / 2:
            rows.append(f"{fr},8,0,{round(120.0 * t0 / (dur / 2))},0")
        elif any(s <= t0 + 0.1 and t0 < s + 0.08 for s in hits):
            rows.append(f"{fr},6,0,-90,0")
    (ann_dir / f"{stem}.csv").write_text("\n".join(rows) + "\n")
    return wav_dir, ann_dir


# --------------------------------------------------------------- driving
def run(*args, cwd=None):
    print("  $ ambiscape", *args)
    # the interpreter running this script, so its environment is the one used
    r = subprocess.run([sys.executable, "-m", "ambiscape", *args], cwd=cwd,
                       capture_output=True, text=True)
    if r.returncode != 0:
        print("    ! failed:", (r.stderr or r.stdout).strip().splitlines()[-1:])
    return r.returncode == 0


# figure filename in the analysis dir -> doc image name
COLLECT = {
    "overview.png": "overview.png",
    "ltas_percentiles.png": "ltas_percentiles.png",
    "directogram.png": "directogram.png",
    "spatial.png": "spatial.png",
    "modulation_profile.png": "modulation_profile.png",
    "tonality.png": "tonality.png",
    "timbre.png": "timbre.png",
    "rhythm_overview.png": "rhythm_overview.png",
    "music.png": "music.png",
    "carillon.png": "carillon.png",
    "enf.png": "enf.png",
    "schaeffer_map.png": "schaeffer_map.png",
    "schafer_timeline.png": "schafer_timeline.png",
    "survey.png": "survey.png",
    "entrain.png": "entrain.png",
    "network.png": "network.png",
    "array_bearing.png": "array_bearing.png",
    "array_coherence.png": "array_coherence.png",
    "array_triangulate.png": "array_triangulate.png",
    "compare_roses.png": "compare_roses.png",
    "longitudinal_ndsi.png": "longitudinal_ndsi.png",
    "route_profile.png": "route_profile.png",
    "vision.png": "vision.png",
    "doavalidate.png": "doavalidate.png",
}

MAX_WIDTH = 1700     # px; wider command figures are scaled down for the docs


def fit_width(path, max_w=MAX_WIDTH):
    """Scale a PNG down in place to at most ``max_w`` pixels wide, on a
    256-colour palette so a scaled spectrogram stays a small file."""
    from PIL import Image
    with Image.open(path) as im:
        if im.width <= max_w:
            return
        h = round(im.height * max_w / im.width)
        small = im.convert("RGB").resize((max_w, h), Image.LANCZOS)
    small.quantize(256).save(path, optimize=True)

# ISO 12913-2 Method-A responses (5-point) for the survey circumplex: a
# calm-leaning place with one dissenting respondent, so the ellipse is visible.
SURVEY_ROWS = [
    (4, 2, 2, 1, 2, 3, 4, 4), (4, 3, 2, 2, 2, 2, 3, 4),
    (5, 2, 1, 1, 1, 3, 4, 5), (3, 3, 3, 2, 2, 2, 3, 3),
    (4, 2, 2, 1, 2, 4, 4, 4), (2, 2, 4, 4, 4, 2, 2, 2),
    (4, 3, 2, 2, 1, 3, 4, 4), (5, 2, 2, 1, 2, 3, 4, 4),
]


def write_survey_responses(path):
    head = ("respondent,pleasant,vibrant,eventful,chaotic,"
            "annoying,monotonous,uneventful,calm")
    lines = [head] + [f"r{i+1:02d}," + ",".join(str(v) for v in row)
                      for i, row in enumerate(SURVEY_ROWS)]
    Path(path).write_text("\n".join(lines) + "\n")
    return Path(path)


def write_motion_csv(path, dur=DUR, fs_m=50.0, seed=5):
    """Accelerometer series whose sway tracks the scene's 0.5 Hz
    amplitude-modulated lateral source, so entrainment has something to find."""
    t = np.arange(int(dur * fs_m)) / fs_m
    rng = np.random.default_rng(seed)
    envelope = (np.sin(2 * np.pi * 0.5 * t) > 0).astype(float)
    ax = 0.6 * envelope * np.sin(2 * np.pi * 0.5 * t) + 0.05 * rng.standard_normal(len(t))
    ay = 0.3 * envelope * np.cos(2 * np.pi * 0.5 * t) + 0.05 * rng.standard_normal(len(t))
    az = 9.81 + 0.05 * rng.standard_normal(len(t))
    lines = ["time,acc_x,acc_y,acc_z"]
    lines += [f"{ti:.3f},{x:.4f},{y:.4f},{z:.4f}"
              for ti, x, y, z in zip(t, ax, ay, az)]
    Path(path).write_text("\n".join(lines) + "\n")
    return Path(path)

# Annotation times run on the session clock, which for the demo scene starts
# at 09:00:00 — times written from zero fall outside the timeline's panels and
# draw nothing.
T0 = 9 * 3600


def _at(s):
    return float(round(T0 + s, 2))


# The bells are annotated as what they are — individual strokes, each a sound
# object of a second or two — while the hum and the floor are keynote spans of
# the whole session. The two scales sit in the same file and are drawn by
# different figures: the strokes reach the Schaeffer map, the beds the Schafer
# timeline. Bell A strikes at cycle phases 0 and 0.35, bell B at 0.5, on the
# 3 s cycle of ``synth_session``, up to ACTIVE.
ANNOTATIONS = {
    "session": "docs-demo",
    "objects": [
        {"name": "bell A", "facture": "impulse", "mass": "tonic",
         "kind": "soundmark", "source": "anthrophony",
         "events": sorted(_at(s) for ph in (0.0, 0.35)
                          for s in np.arange(ph * 3.0, ACTIVE, 3.0))},
        {"name": "bell B", "facture": "impulse", "mass": "tonic-complex",
         "kind": "signal", "source": "anthrophony",
         "events": [_at(s) for s in np.arange(1.5, ACTIVE, 3.0)]},
        {"name": "mains hum", "facture": "sustained", "mass": "tonic",
         "kind": "keynote", "source": "anthrophony",
         "spans": [[_at(0), _at(120)]]},
        {"name": "voices", "facture": "iteration", "mass": "complex",
         "kind": "figure", "source": "anthrophony",
         "spans": [[_at(10), _at(80)]]},
        {"name": "diffuse floor", "facture": "unlimited", "mass": "noise",
         "kind": "keynote", "source": "geophony",
         "spans": [[_at(0), _at(120)]]},
    ],
}


def main():
    IMG.mkdir(exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="ambiscape-figs-"))
    sess = synth_session(tmp / "scene")
    analysis = sess / "analysis"
    print("synthesised", sess)

    run("analyze", str(sess))
    cmds = ["spatial", "modspec", "tonality", "timbre", "music", "carillon"]
    skipped = set()
    # `ambiscape music` is a bridge to musiscape, an optional sibling that
    # ambiscape's own environment does not install
    if importlib.util.find_spec("musiscape") is None:
        cmds.remove("music")
        skipped.add("music.png")
        print("  skipping music.png: `ambiscape music` needs musiscape, "
              "which is not installed here; the committed image is kept")
    for cmd in cmds:
        run(cmd, str(sess))

    import json
    (sess / "annotations.json").write_text(json.dumps(ANNOTATIONS, indent=2))
    run("taxonomy", str(sess))

    responses = write_survey_responses(tmp / "responses.csv")
    run("survey", str(sess), "--responses", str(responses))
    motion = write_motion_csv(tmp / "motion.csv")
    run("entrain", str(sess), "--motion", str(motion), "--surrogates", "100")

    # rhythm needs clean sustained partials (like the test fixture), which the
    # busy scene above masks -- so render it from a bells-only sub-session.
    rsess = tmp / "bells"
    rsess.mkdir(parents=True, exist_ok=True)
    rdur, ractive = 300.0, 240.0          # rhythm needs many cycles to lock on
    nb = int(rdur * FS)
    bells = (bell(rdur, ractive, 480.0, (2.4, 4.0, 6.0), (0.0, 0.35), 30.0, seed=1)
             + bell(rdur, ractive, 600.0, (2.4, 4.0, 6.0), (0.5,), 60.0, seed=2)
             + 0.01 * np.random.default_rng(0).standard_normal((nb, 4)))
    write_bwf(rsess / "bells.wav", bells)
    run("analyze", str(rsess))
    run("rhythm", str(rsess))

    # multi-recorder network: three coupled node sessions of one house
    house = synth_network(tmp / "house")
    for room in ("kitchen", "hall", "bedroom"):
        run("analyze", str(house / room), "--no-resolve")
    run("network", str(house), "--win", "30", "--max-lag", "2")

    # gather produced PNGs: everything from the rich scene, rhythm from bells
    produced = {p.name: p for p in sess.rglob("*.png")}
    for p in rsess.rglob("*.png"):
        if p.name == "rhythm_overview.png":
            produced[p.name] = p
    net_png = house / "analysis" / "network.png"
    if net_png.exists():
        produced["network.png"] = net_png
    # spaced-mic array: one node WAV through the CLI, triangulation as the
    # library call it is
    wav, geom = synth_array(tmp / "arraynode")
    run("array", str(wav), "--geometry", str(geom))
    for name in ("array_bearing.png", "array_coherence.png"):
        p = tmp / "arraynode" / "analysis" / name
        if p.exists():
            produced[name] = p
    tri_png = array_triangulation(tmp)
    if tri_png.exists():
        produced["array_triangulate.png"] = tri_png
    # an hour of mains hum on a wandering grid
    hum = synth_enf(tmp / "hum")
    run("enf", str(hum), "--step", "60", "--win", "30")
    if (hum / "analysis" / "enf.png").exists():
        produced["enf.png"] = hum / "analysis" / "enf.png"
    # two visits to one room, compared
    morning, evening = synth_comparison(tmp / "visits")
    for f in (morning, evening):
        run("analyze", str(f))
    run("compare", str(morning), str(evening), "-o", str(tmp / "visits" / "out"))
    # two synthetic years of daily summaries
    corpus = synth_corpus(tmp / "corpus")
    run("longitudinal", str(corpus), "--key", "ndsi")
    # a three-zone soundwalk
    walk = synth_walk(tmp / "walk")
    run("analyze", str(walk))
    run("walk", str(walk))
    # a compressed day of room frames
    frames = synth_frames(tmp / "frames")
    run("vision", str(frames), "-o", str(tmp / "frames_out"))
    # a synthetic clip in the STARSS format
    wav_dir, ann_dir = synth_starss(tmp / "starss")
    run("doavalidate", str(wav_dir), "--annotations", str(ann_dir))
    for p in (tmp / "visits" / "out" / "compare_roses.png",
              corpus / "analysis" / "longitudinal_ndsi.png",
              walk / "analysis" / "route_profile.png",
              tmp / "frames_out" / "vision.png",
              wav_dir / "analysis" / "doavalidate.png"):
        if p.exists():
            produced[p.name] = p

    got, missing = [], []
    for src_name, dst_name in COLLECT.items():
        if src_name in skipped:
            continue
        if src_name in produced:
            shutil.copy(produced[src_name], IMG / dst_name)
            fit_width(IMG / dst_name)
            got.append(dst_name)
        else:
            missing.append(src_name)

    print(f"\ncopied {len(got)} figures to {IMG}:")
    for g in sorted(got):
        print("  ", g)
    if missing:
        print("MISSING (command may have failed or needs extra deps):")
        for m in missing:
            print("  ", m)
    shutil.rmtree(tmp, ignore_errors=True)
    return 0 if not missing else 1


if __name__ == "__main__":
    sys.exit(main())
