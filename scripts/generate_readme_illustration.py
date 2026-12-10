#!/usr/bin/env python3
"""Generate docs/img/ambiscape_readme.png, the README header illustration.

Everything is made with ambiscape's own functions from shareable material only:
the synthetic bells and diffuse background of ``ambiscape.examples``, the
public ``pianist.avi`` sound track of the sister toolbox MGT-python (encoded
into the AmbiX scene as a source 50 degrees to the left), and a seeded
synthetic two-year series of daily values for the long-term panel. Nothing is a
real recording of a place.

Usage:  .venv/bin/python scripts/generate_readme_illustration.py [--pianist FILE.avi] [--work DIR]
Needs ffmpeg on the PATH to read the pianist sound track.
"""
from __future__ import annotations

import argparse
import datetime as dt
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

import ambiscape
from ambiscape import examples as ex
from ambiscape.analysis import db, detect_events, running_background
from ambiscape.features import band_psd, extract_session, load_features
from ambiscape.longitudinal import decompose
from ambiscape.modulation import modulation_spectrum

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "img" / "ambiscape_readme.png"
DEFAULT_PIANIST = Path.home() / "github/MGT-python/musicalgestures/examples/pianist.avi"

W, H, M, G = 1920, 1080, 24, 14
BG, PANEL, INK, MUT = "#0b0f1a", "#120e24", "#e6e9f0", "#8c93a6"
PEACH, PINK = "#fdc99a", "#e0589a"
MONO = "DejaVu Sans Mono"
FS = ex.FS
DUR = 160.0


def build_session(folder: Path, pianist_avi: Path) -> Path:
    """One 160 s AmbiX take: diffuse background, a piano 50 degrees left for the
    first 97 s, then the two synthetic bells (30 and 60 degrees) from 70 s on."""
    folder.mkdir(parents=True, exist_ok=True)
    wav = folder.parent / "pianist_mono.wav"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(pianist_avi),
                    "-vn", "-ac", "1", "-ar", str(FS), str(wav)], check=True)
    import wave
    with wave.open(str(wav)) as w:
        piano = np.frombuffer(w.readframes(w.getnframes()), "<i2") / 32768.0
    n = int(DUR * FS)
    scene = ex.diffuse_noise(n, level=0.006, seed=5)
    p = np.zeros(n)
    p[:len(piano)] = 1.6 * piano[:n]
    scene += ex.plane_wave(p, -50.0)
    t0 = int(70 * FS)
    for spec, seed in ((ex.BELL_A, 1), (ex.BELL_B, 2)):
        b = np.zeros(n)
        tr = ex.bell_track(DUR - 70, 70, spec, seed=seed)
        b[t0:t0 + len(tr)] = tr[:n - t0]
        scene += ex.plane_wave(b, spec["az"])
    ex.write_bwf(folder / "01-example.wav", scene, date="2026-07-17", time="09:00:00")
    return folder


def synthetic_ndsi(seed=12, n_days=730):
    """Seeded synthetic daily values with a July peak and a slight upward trend."""
    rng = np.random.default_rng(seed)
    dates = [dt.date(2024, 1, 1) + dt.timedelta(days=k) for k in range(n_days)]
    v = np.array([0.1 + 0.3 * np.cos(2 * np.pi * (d.timetuple().tm_yday - 196) / 365.25)
                  + 0.05 * k / 365 + 0.12 * rng.standard_normal()
                  for k, d in enumerate(dates)])
    return dates, v


def panel(fig, x, y, w, h, name):
    ax = fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    ax.set_facecolor(PANEL)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([]); ax.minorticks_off()
    ax.text(0.012, 0.965, name, transform=ax.transAxes, va="top", ha="left",
            family=MONO, fontsize=10.5, color=INK, zorder=10,
            bbox=dict(boxstyle="round,pad=0.25", fc=BG, ec="none", alpha=0.75))
    return ax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pianist", type=Path, default=DEFAULT_PIANIST)
    ap.add_argument("--work", type=Path, default=None)
    a = ap.parse_args()
    work = a.work or Path(tempfile.mkdtemp(prefix="ambiscape_readme_"))
    work.mkdir(parents=True, exist_ok=True)

    root = build_session(work / "session", a.pianist)
    sess = ambiscape.open_session(root)
    F = load_features(extract_session(sess, work / "cache", verbose=False))

    t = F["t"] - F["t"][0]
    nonempty = F["logspec"].sum(0) > 0
    S = db(F["logspec"][:, nonempty])
    fc = np.sqrt(F["logf"][:-1] * F["logf"][1:])[nonempty]
    vmax = np.percentile(S, 99.5)

    plt.rcParams.update({"font.family": MONO, "axes.edgecolor": BG})
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)

    iw, ih = W - 2 * M, H - 2 * M
    h1, h2 = 440, 280
    h3 = ih - h1 - h2 - 2 * G
    y1, y2, y3 = M, M + h1 + G, M + h1 + h2 + 2 * G
    w2a = 560
    w2b = iw - w2a - G
    w3a, w3b = 1040, 380
    w3c = iw - w3a - w3b - 2 * G
    x3b = M + w3a + G
    x3c = x3b + w3b + G

    def image(ax, data, extent, cmap, vmin, vmax):
        ax.imshow(data, extent=extent, origin="lower", aspect="auto", cmap=cmap,
                  vmin=vmin, vmax=vmax, interpolation="bilinear")

    # logspec: the dominant panel, the long-term spectrogram on a log frequency axis
    ax = panel(fig, M, y1, iw, h1, "logspec")
    ax.pcolormesh(t, fc, S.T, cmap="magma", vmin=vmax - 62, vmax=vmax + 2,
                  shading="auto", rasterized=True)
    ax.set_yscale("log"); ax.set_ylim(45, 16000); ax.set_xlim(t[0], t[-1])

    # anglegram: where the energy comes from, azimuth against time
    ax = panel(fig, M, y2, w2a, h2, "anglegram")
    p = F["rms_w"].astype(float) ** 2
    nb = 32
    tb = np.linspace(t[0], t[-1] + 1, nb + 1)
    azb = np.linspace(-180, 180, 37)
    Hm = np.zeros((36, nb))
    ti = np.clip(np.searchsorted(tb, t) - 1, 0, nb - 1)
    ai = np.clip(np.searchsorted(azb, F["az"]) - 1, 0, 35)
    np.add.at(Hm, (ai, ti), p)
    Hd = db(Hm)
    ax.pcolormesh(tb[:-1], azb[:-1], Hd, cmap="magma", shading="auto",
                  vmin=Hd.max() - 40, vmax=Hd.max(), rasterized=True)

    # level: fast level and the running background
    ax = panel(fig, M + w2a + G, y2, w2b, h2, "level")
    tf, fast = F["t_fast"] - F["t"][0], F["fast_db"]
    dtf = float(np.median(np.diff(tf)))
    events, bg = detect_events(fast, dtf)
    lo = np.percentile(fast, 0.5) - 3
    ax.fill_between(tf, lo, fast, color=PEACH, alpha=0.12, lw=0)
    ax.plot(tf, fast, color=PEACH, lw=0.7, alpha=0.9)
    ax.plot(tf, bg, color=PINK, lw=2.0)
    ax.set_xlim(tf[0], tf[-1]); ax.set_ylim(lo, fast.max() + 5)

    # longitudinal: a synthetic two-year series with its rolling trend
    ax = panel(fig, M, y3, w3a, h3, "longitudinal")
    dates, v = synthetic_ndsi()
    dec = decompose(dates, v)
    ds = np.array(dec["dates"], dtype="datetime64[D]")
    ax.plot(ds, dec["values"], color=PEACH, lw=0.8, alpha=0.55)
    ax.plot(ds, dec["trend"], color=PINK, lw=2.4)
    ax.set_xlim(ds[0], ds[-1])

    # ltas_percentiles: 10th, 50th and 90th percentile spectra
    ax = panel(fig, x3b, y3, w3b, h3, "ltas_percentiles")
    f, psd = band_psd(F)
    ok = np.isfinite(psd).all(0)
    Sp = db(psd[:, ok], eps=1e-20)
    f = f[ok]
    p10, p50, p90 = (np.percentile(Sp, q, axis=0) for q in (10, 50, 90))
    ax.fill_between(f, p10, p90, color=PEACH, alpha=0.22, lw=0)
    ax.plot(f, p90, color=PINK, lw=1.2)
    ax.plot(f, p50, color=PEACH, lw=1.8)
    ax.plot(f, p10, color=MUT, lw=1.0)
    ax.set_xscale("log"); ax.set_xlim(f[0], f[-1])
    ax.set_ylim(p10.min() - 3, p90.max() + 12)

    # modulation_spectrum: how fast the level itself fluctuates
    hh = h3 - 40 - G
    ax = panel(fig, x3c, y3, w3c, hh, "modulation_spectrum")
    env = F["env_hi"].astype(float) ** 2
    fm, Pm = modulation_spectrum(env, F["hi_dt"], 0.05, 20.0)
    ax.fill_between(fm, Pm, Pm.min() * 0.5, color=PINK, alpha=0.22, lw=0)
    ax.plot(fm, Pm, color=PINK, lw=1.8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(fm[0], fm[-1]); ax.set_ylim(Pm.min() * 0.5, Pm.max() * 3)

    for a_ in fig.axes:
        a_.set_xticks([], minor=True); a_.set_yticks([], minor=True)
        a_.set_xticks([]); a_.set_yticks([])
        a_.tick_params(which='both', length=0, labelbottom=False, labelleft=False)

    # install line
    bx, by, bw, bh = x3c, y3 + hh + G, w3c, 40
    fig.patches.append(FancyBboxPatch(
        (bx / W, 1 - (by + bh) / H), bw / W, bh / H, boxstyle="round,pad=0,rounding_size=0.006",
        transform=fig.transFigure, fc="#18203a", ec="none", mutation_aspect=W / H))
    fig.text((bx + 16) / W, 1 - (by + bh / 2) / H, "$", family=MONO, fontsize=15,
             color=MUT, va="center", ha="left")
    fig.text((bx + 42) / W, 1 - (by + bh / 2) / H, "pip install ambiscape", family=MONO,
             fontsize=15, color=INK, va="center", ha="left")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=100, facecolor=BG)
    from PIL import Image
    im = Image.open(OUT).convert("RGB")
    assert im.size == (W, H), im.size
    im.quantize(256, dither=Image.NONE).save(OUT, optimize=True)
    print(OUT, OUT.stat().st_size // 1024, "kB")


if __name__ == "__main__":
    main()
