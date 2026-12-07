"""Streaming per-second feature extraction from soundscape recordings.

Designed for arbitrarily long recordings: files are read in 60-s blocks and
never held in memory. Per second: broadband and A-weighted fast levels
(125 ms), octave-band powers, spectral centroid/flatness, a 96-band
log-frequency spectrogram row, per-octave pseudo-intensity vectors, broadband
DOA (azimuth, elevation) and diffuseness. Per minute: full-resolution mean PSD
(for narrowband hum tracking and fingerprinting).

The level and spectral features run on a single *mono reference*: the W
channel for AmbiX (ACN W,Y,Z,X, as written by the Zoom H3-VR), the L/R mean
for stereo, or the lone channel for mono. Direction depends on the mode:

- **ambix** (>= 4 ch): full 3-D pseudo-intensity — azimuth, elevation,
  diffuseness, and a per-octave intensity vector.
- **stereo** (2 ch): a *lateral* left/right cue only. Azimuth is the
  energy balance mapped to +-90 deg (+ = left, 0 = centre; no front/back or
  elevation), and "diffuseness" is one minus the inter-channel coherence (a
  point source at the centre reads coherent/near-zero, a decorrelated
  ambient field reads diffuse/near-one). Elevation is undefined (NaN).
- **binaural** (2 ch, declared): HRTF ear signals. The level balance is
  head colouring rather than direction, so azimuth comes from the
  interaural time difference (GCC-PHAT over the DOA band, Woodworth-limited
  to +-90 deg, + = left) and diffuseness from delay-compensated interaural
  coherence. No elevation or front/back; no intensity vector.
- **mono** (1 ch): no direction at all — azimuth, elevation, diffuseness
  and the intensity vector are NaN.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from .io import Session, Take

NFFT = 8192
HOP = 4800  # 0.1 s at 48 kHz
OCT_CENTERS = (31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000)
DOA_BAND = (80.0, 3000.0)
ITD_MAX_S = 0.00066  # Woodworth max interaural delay, a(pi/2+1)/c for a=8.75 cm
LOGF_RANGE = (25.0, 20000.0)
N_LOGBANDS = 96
FAST = 0.125  # fast level window (s)
HI_ENV = 0.02  # high-rate broadband envelope frame (s), for micro-rhythm


def a_weighting_sos(fs: int):
    """IEC 61672 A-weighting as SOS (bilinear transform of the analog filter)."""
    f1, f2, f3, f4 = 20.598997, 107.65265, 737.86223, 12194.217
    a1000 = 1.9997
    nums = [(2 * np.pi * f4) ** 2 * 10 ** (a1000 / 20), 0, 0, 0, 0]
    dens = np.polymul(
        np.polymul([1, 4 * np.pi * f4, (2 * np.pi * f4) ** 2],
                   [1, 4 * np.pi * f1, (2 * np.pi * f1) ** 2]),
        np.polymul([1, 2 * np.pi * f3], [1, 2 * np.pi * f2]),
    )
    b, a = signal.bilinear(nums, dens, fs)
    return signal.tf2sos(b, a)


def extract_take(take: Take, verbose: bool = False) -> dict:
    """Run the streaming extractor over one file; returns feature arrays."""
    fs = take.samplerate
    hop = int(HOP * fs / 48000)
    nfft = NFFT
    win = np.hanning(nfft).astype(np.float32)
    wsum2 = float((win ** 2).sum())
    freqs = np.fft.rfftfreq(nfft, 1 / fs)
    oct_idx = [np.where((freqs >= c / np.sqrt(2)) & (freqs < c * np.sqrt(2)))[0]
               for c in OCT_CENTERS]
    logf = np.geomspace(*LOGF_RANGE, N_LOGBANDS + 1)
    log_idx = np.clip(np.searchsorted(logf, freqs) - 1, -1, N_LOGBANDS - 1)
    doa_mask = (freqs >= DOA_BAND[0]) & (freqs <= DOA_BAND[1])
    spec_mask = (freqs >= 50) & (freqs <= 16000)
    a_sos = a_weighting_sos(fs)
    a_state = np.zeros((a_sos.shape[0], 2), dtype=np.float64)

    nsec = int(take.frames // fs)
    nfast = int(take.frames // int(FAST * fs))
    ffs = int(FAST * fs)
    hfs = int(HI_ENV * fs)
    nhi = int(take.frames // hfs)
    F = {
        "fast_db": np.zeros(nfast, np.float32),
        "fast_dba": np.zeros(nfast, np.float32),
        "env_hi": np.zeros(nhi, np.float32),
        "rms_w": np.zeros(nsec, np.float32),
        "peak": np.zeros(nsec, np.float32),
        "oct_pow": np.zeros((nsec, len(OCT_CENTERS)), np.float32),
        "centroid": np.zeros(nsec, np.float32),
        "flatness": np.zeros(nsec, np.float32),
        "logspec": np.zeros((nsec, N_LOGBANDS), np.float32),
        "I_band": np.zeros((nsec, len(OCT_CENTERS), 3), np.float32),
        "az": np.zeros(nsec, np.float32),
        "el": np.zeros(nsec, np.float32),
        "diffuse": np.zeros(nsec, np.float32),
    }
    mode = getattr(take, "mode", "ambix")
    if mode != "ambix":                 # direction is partial (2ch) or absent
        F["el"][:] = np.nan
        if mode == "mono":               # single channel: no direction at all
            F["az"][:] = np.nan
            F["diffuse"][:] = np.nan
            F["I_band"][:] = np.nan
        else:                            # stereo: balance az; binaural: ITD az
            F["I_band"][:] = np.nan
    nmin = -(-nsec // 60) if nsec else 0
    minspec = np.zeros((nmin, len(freqs)), np.float64)
    mincnt = np.zeros(nmin, np.int64)
    eps = 1e-20

    nch = take.channels
    carry = np.zeros((0, nch), np.float32)
    sec_base = 0
    fast_base = 0
    hi_base = 0
    with sf.SoundFile(str(take.audio_path)) as f:
        while True:
            block = f.read(60 * fs, dtype="float32", always_2d=True)
            if block.shape[0] == 0:
                break
            data = np.concatenate([carry, block]) if carry.shape[0] else block
            navail = data.shape[0]
            # mono reference: W (ambix), L/R mean (stereo), the channel (mono)
            if mode == "ambix":
                ref = data[:, take.wyzx[0]]
            elif mode in ("stereo", "binaural"):
                ref = 0.5 * (data[:, 0] + data[:, 1])
            else:
                ref = data[:, 0]
            nsec_blk = min(navail // fs, nsec - sec_base)
            nwin = (navail - nfft) // hop + 1 if navail >= nfft else 0
            if nsec_blk <= 0:
                break

            # fast levels on the mono reference (contiguous 125 ms frames)
            nfast_blk = min((nsec_blk * fs) // ffs, nfast - fast_base)
            wseg = ref[: nfast_blk * ffs].reshape(nfast_blk, ffs)
            F["fast_db"][fast_base:fast_base + nfast_blk] = 10 * np.log10(
                (wseg.astype(np.float64) ** 2).mean(1) + eps)
            wa, a_state = signal.sosfilt(a_sos, ref[: nfast_blk * ffs]
                                         .astype(np.float64), zi=a_state)
            F["fast_dba"][fast_base:fast_base + nfast_blk] = 10 * np.log10(
                (wa.reshape(nfast_blk, ffs) ** 2).mean(1) + eps)
            fast_base += nfast_blk

            # 20 ms broadband envelope (linear power, for modulation)
            nhi_blk = min((nsec_blk * fs) // hfs, nhi - hi_base)
            hseg = ref[: nhi_blk * hfs].reshape(nhi_blk, hfs)
            F["env_hi"][hi_base:hi_base + nhi_blk] = \
                (hseg.astype(np.float64) ** 2).mean(1)
            hi_base += nhi_blk

            if nwin > 0:
                idx = np.arange(nfft)[None, :] + hop * np.arange(nwin)[:, None]
                Wf = np.fft.rfft(ref[idx] * win)
                Pw = (Wf.real ** 2 + Wf.imag ** 2) / wsum2
                centers = (idx[:, 0] + nfft // 2) / fs
                if mode == "ambix":
                    iW, iY, iZ, iX = take.wyzx
                    Yf = np.fft.rfft(data[:, iY][idx] * win)
                    Zf = np.fft.rfft(data[:, iZ][idx] * win)
                    Xf = np.fft.rfft(data[:, iX][idx] * win)
                    IX = (Wf.conj() * Xf).real / wsum2
                    IY = (Wf.conj() * Yf).real / wsum2
                    IZ = (Wf.conj() * Zf).real / wsum2
                    Ev = (Xf.real ** 2 + Xf.imag ** 2 + Yf.real ** 2
                          + Yf.imag ** 2 + Zf.real ** 2 + Zf.imag ** 2) / wsum2
                elif mode in ("stereo", "binaural"):
                    Lf = np.fft.rfft(data[:, 0][idx] * win)
                    Rf = np.fft.rfft(data[:, 1][idx] * win)
                    PL = (Lf.real ** 2 + Lf.imag ** 2) / wsum2
                    PR = (Rf.real ** 2 + Rf.imag ** 2) / wsum2
                    CLR = (Lf.conj() * Rf) / wsum2      # complex cross-spectrum

            for s in range(nsec_blk):
                g = sec_base + s
                seg = data[s * fs:(s + 1) * fs]
                F["rms_w"][g] = np.sqrt((ref[s * fs:(s + 1) * fs]
                                         .astype(np.float64) ** 2).mean())
                F["peak"][g] = float(np.abs(seg).max())
                if nwin == 0:
                    continue
                sel = np.where((centers >= s) & (centers < s + 1))[0]
                if len(sel) == 0:
                    continue
                pw = Pw[sel].mean(0)
                for b, bi in enumerate(oct_idx):
                    F["oct_pow"][g, b] = pw[bi].sum()
                p = pw[spec_mask]
                F["centroid"][g] = float((freqs[spec_mask] * p).sum() / (p.sum() + eps))
                F["flatness"][g] = float(np.exp(np.log(p + eps).mean()) / (p.mean() + eps))
                np.add.at(F["logspec"][g], log_idx[log_idx >= 0], pw[log_idx >= 0])
                if mode == "ambix":
                    ix, iy, iz = (IX[sel].mean(0), IY[sel].mean(0),
                                  IZ[sel].mean(0))
                    ev = Ev[sel].mean(0)
                    for b, bi in enumerate(oct_idx):
                        F["I_band"][g, b] = (ix[bi].sum(), iy[bi].sum(),
                                             iz[bi].sum())
                    Ix, Iy, Iz = (ix[doa_mask].sum(), iy[doa_mask].sum(),
                                  iz[doa_mask].sum())
                    F["az"][g] = np.degrees(np.arctan2(Iy, Ix))
                    F["el"][g] = np.degrees(np.arctan2(Iz, np.hypot(Ix, Iy)))
                    etot = (pw[doa_mask].sum() + ev[doa_mask].sum()) / 2
                    inorm = float(np.sqrt(Ix ** 2 + Iy ** 2 + Iz ** 2))
                    F["diffuse"][g] = 1.0 - min(1.0, inorm / (etot + eps))
                elif mode == "stereo":
                    pl, pr = PL[sel].mean(0), PR[sel].mean(0)
                    clr = CLR[sel].mean(0)
                    sL, sR = float(pl[doa_mask].sum()), float(pr[doa_mask].sum())
                    # lateral balance -> +-90 deg (+ = left), coherence -> width
                    F["az"][g] = 90.0 * (sL - sR) / (sL + sR + eps)
                    coh = abs(clr[doa_mask].sum()) / (np.sqrt(sL * sR) + eps)
                    F["diffuse"][g] = 1.0 - min(1.0, float(coh))
                    for b, bi in enumerate(oct_idx):
                        F["I_band"][g, b] = (0.0, float(pl[bi].sum()
                                                        - pr[bi].sum()), 0.0)
                elif mode == "binaural":
                    # HRTF ear signals: level balance is head colouring, not
                    # direction, so azimuth comes from the interaural time
                    # difference instead (GCC-PHAT over the DOA band), and
                    # diffuseness from interaural coherence with the delay
                    # compensated -- magnitude coherence is invariant to
                    # per-channel linear filtering, so it survives the HRTF.
                    pl, pr = PL[sel].mean(0), PR[sel].mean(0)
                    clr = CLR[sel].mean(0)
                    sL, sR = float(pl[doa_mask].sum()), float(pr[doa_mask].sum())
                    phat = np.zeros_like(clr)
                    phat[doa_mask] = clr[doa_mask] / (np.abs(clr[doa_mask]) + eps)
                    r = np.fft.irfft(phat, nfft)
                    max_lag = max(1, int(round(ITD_MAX_S * fs)))
                    cand = np.concatenate([r[:max_lag + 1], r[-max_lag:]])
                    lag = int(np.argmax(cand))
                    lag = lag if lag <= max_lag else lag - (2 * max_lag + 1)
                    tau = lag / fs                     # + = right lags = left
                    F["az"][g] = float(np.degrees(np.arcsin(
                        np.clip(tau / ITD_MAX_S, -1.0, 1.0))))
                    comp = clr * np.exp(2j * np.pi * freqs * tau)
                    coh = abs(comp[doa_mask].sum()) / (np.sqrt(sL * sR) + eps)
                    F["diffuse"][g] = 1.0 - min(1.0, float(coh))
                minspec[g // 60] += pw
                mincnt[g // 60] += 1

            carry = data[nsec_blk * fs:].copy()
            sec_base += nsec_blk
            if sec_base >= nsec:
                break

    # Drop never-filled trailing frames. nfast/nhi count frames in the
    # fractional last second, but the block loop only fills whole-second
    # spans, so the preallocated zeros would survive as exactly 0 dBFS
    # (full scale) — a false full-scale click at the end of every take.
    F["fast_db"] = F["fast_db"][:fast_base]
    F["fast_dba"] = F["fast_dba"][:fast_base]
    F["env_hi"] = F["env_hi"][:hi_base]
    minspec[mincnt > 0] /= mincnt[mincnt > 0, None]
    F["minspec"] = minspec.astype(np.float32)
    F["freqs"] = freqs.astype(np.float32)
    F["logf"] = logf.astype(np.float32)
    F["start"] = np.float64(take.start)
    F["fs"] = np.int64(fs)
    F["fast_dt"] = np.float64(FAST)
    F["hi_dt"] = np.float64(HI_ENV)
    F["mode"] = np.str_(getattr(take, "mode", "ambix"))
    F["channels"] = np.int64(take.channels)
    return F


def extract_session(sess: Session, out_dir: str | Path, verbose=True) -> list[Path]:
    """Extract features for every take; save one npz per take. Returns paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for tk in sess.takes:
        out = out_dir / (tk.path.stem + ".npz")
        if not out.exists():
            F = extract_take(tk)
            np.savez_compressed(out, **F)
            if verbose:
                print(f"  extracted {tk.path.name} ({tk.duration:.0f}s)", flush=True)
        paths.append(out)
    return paths


def load_features(npz_paths: list[str | Path]) -> dict:
    """Concatenate per-take feature files onto one absolute time axis."""
    pairs = sorted(((np.load(str(p)), Path(p).stem) for p in npz_paths),
                   key=lambda pn: float(pn[0]["start"]))
    parts = [p for p, _ in pairs]
    out = {}
    out["t"] = np.concatenate([p["start"] + np.arange(len(p["rms_w"]))
                               for p in parts])
    # per-row take identity: overlapping takes (Zoom + phone on one clock)
    # interleave in time, so consumers must not slice rows by time range
    out["take_names"] = [name for _, name in pairs]
    out["take_of_row"] = np.concatenate(
        [np.full(len(p["rms_w"]), i, np.int32)
         for i, p in enumerate(parts)])
    fd = float(parts[0]["fast_dt"])
    # Caches written by 0.24.1 and earlier carry unfilled frames past the last whole
    # second of each take — preallocated zeros, i.e. exactly 0 dBFS (full
    # scale): a false click at every take boundary. Cap each take's fast
    # streams at the whole-second span actually filled by the extractor.
    kf = [min(len(p["fast_db"]), len(p["rms_w"]) * int(round(1 / fd)))
          for p in parts]
    out["t_fast"] = np.concatenate([p["start"] + fd * np.arange(k)
                                    for p, k in zip(parts, kf)])
    for key in ("fast_db", "fast_dba"):
        out[key] = np.concatenate([p[key][:k] for p, k in zip(parts, kf)])
    for k in ("rms_w", "peak", "oct_pow", "centroid",
              "flatness", "logspec", "I_band", "az", "el", "diffuse"):
        out[k] = np.concatenate([p[k] for p in parts])
    if all("env_hi" in p for p in parts):    # absent in pre-0.2 caches
        hd = float(parts[0]["hi_dt"])
        out["hi_dt"] = hd
        kh = [min(len(p["env_hi"]), len(p["rms_w"]) * int(round(1 / hd)))
              for p in parts]
        out["t_hi"] = np.concatenate(
            [p["start"] + hd * np.arange(k) for p, k in zip(parts, kh)])
        out["env_hi"] = np.concatenate([p["env_hi"][:k]
                                        for p, k in zip(parts, kh)])
    out["min_t"] = np.concatenate([p["start"] + 60 * np.arange(p["minspec"].shape[0])
                                   for p in parts])
    out["minspec"] = np.concatenate([p["minspec"] for p in parts])
    out["freqs"] = parts[0]["freqs"]
    out["logf"] = parts[0]["logf"]
    if "mode" in parts[0]:                   # absent in pre-0.13 caches
        out["mode"] = str(parts[0]["mode"])
        out["channels"] = int(parts[0]["channels"])
    return out


def band_psd(F: dict) -> tuple[np.ndarray, np.ndarray]:
    """Power spectral density of each ``logspec`` band, in full scale²/Hz.

    A ``logspec`` cell is the sum of the window-normalised FFT powers of
    the bins that fall in the band, so its value grows with the number of
    bins: white noise reads higher in every wider band. Dividing by the
    bin count and scaling to a one-sided density gives the mean power per
    hertz in the band, the quantity whose white-noise spectrum is flat.
    The reference is a mean square of 1, the full scale of the package's
    other dBFS levels, so ``10 * log10`` of the result is in dBFS/Hz:
    white noise of RMS ``r`` sampled at ``fs`` reads
    ``10 * log10(r**2 / (fs / 2))`` in every band.

    Returns ``(centres_hz, psd)``: the geometric band centres and an array
    shaped like ``F["logspec"]``. Bands too narrow to hold an FFT bin (the
    lowest few at 48 kHz) carry NaN, since nothing was measured there.
    """
    freqs = np.asarray(F["freqs"], float)
    logf = np.asarray(F["logf"], float)
    nband = len(logf) - 1
    df = float(freqs[1] - freqs[0])
    fs = df * 2 * (len(freqs) - 1)
    # the band assignment of the extractor, bin for bin
    idx = np.clip(np.searchsorted(logf, freqs) - 1, -1, nband - 1)
    count = np.bincount(idx[idx >= 0], minlength=nband).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(count > 0, 2.0 / (fs * count), np.nan)
    psd = np.asarray(F["logspec"], np.float64) * scale
    return np.sqrt(logf[:-1] * logf[1:]), psd
