"""Per-frame visual features: the light/vision analogue of the audio deposit.

**Scope, against the other three toolboxes.** This module is about *light* ---
how bright a room is, how that is distributed across the frame, and how both
move through a day. It is not video analysis in general: MGT owns pixels, as
its own `_soundscape.py` puts it, and motion from video is `mg_motion` there.
The one function here that touches motion, :func:`frame_delta`, is a proxy and
says so.


The AMBIENT project treats a room as an audio-*visual* subject, and a room's
*look* has a diurnal rhythm just as its sound does. This module extracts a
compact descriptor from a single video frame so a camera can log visual
*behaviour* rather than store imagery --- the same "features, not recordings"
privacy stance as :mod:`ambiscape.capture`. It is numpy-only (no camera or
OpenCV dependency); frame *grabbing* lives in the capture rig, the feature
*definitions* live here so they are versioned and tested with ambiscape.

Per frame (:func:`frame_features`):

- **brightness** / **brightness_sd** --- mean and spread of Rec.709 luma
  (0 = dark, 1 = bright): the room's overall light level and its unevenness;
- **r_frac / g_frac / b_frac**, **warm_cool_ratio** --- colour balance and a
  warm/cool proxy (daylight vs incandescent vs the blue of a screen);
- **saturation**, **colourfulness** --- how colourful the scene is
  (Hasler--Susstrunk colourfulness), near zero for a grey room;
- **spatial_entropy** --- entropy of a coarse brightness grid: 1 when the
  room is evenly lit, low when light is concentrated (a lamp, a window) ---
  the visual analogue of acoustic diffuseness;
- **bright_centroid_x / _y** --- the luma-weighted centre of light in the
  frame (0..1): *where* the light comes from, a visual direction-of-arrival.

:func:`frame_delta` is a motion proxy (mean absolute luma change between two
frames); :func:`summarize_vision` rolls a day of per-frame features into a
``vis_``-prefixed summary that joins the audio ``summary.json``.

For full video analysis (motion, pose, 360° handling) use MGT-python
(https://github.com/fourMs/MGT-python); this module deliberately stays a
lightweight, dependency-free companion.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-12
_LUMA = (0.2126, 0.7152, 0.0722)   # Rec.709


def _to_unit(rgb):
    x = np.asarray(rgb, float)
    if x.ndim != 3 or x.shape[-1] < 3:
        raise ValueError("expected an (H, W, 3) RGB frame")
    x = x[..., :3]
    if x.max() > 1.5:                # uint8 / 0..255 -> 0..1
        x = x / 255.0
    return np.clip(x, 0.0, 1.0)


def luma(rgb) -> np.ndarray:
    """Rec.709 luma of an RGB frame, in [0, 1]."""
    x = _to_unit(rgb)
    return x @ np.array(_LUMA)


def _grid_means(l: np.ndarray, g: int) -> np.ndarray:
    h, w = l.shape
    ys = np.linspace(0, h, g + 1).astype(int)
    xs = np.linspace(0, w, g + 1).astype(int)
    return np.array([[l[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].mean()
                      for j in range(g)] for i in range(g)])


def frame_features(rgb, grid: int = 3) -> dict:
    """Visual descriptor of one RGB frame (uint8 0..255 or float 0..1)."""
    x = _to_unit(rgb)
    R, G, B = x[..., 0], x[..., 1], x[..., 2]
    lum = x @ np.array(_LUMA)
    mr, mg, mb = float(R.mean()), float(G.mean()), float(B.mean())
    s = mr + mg + mb + EPS

    mx = x.max(-1)
    mn = x.min(-1)
    sat = float(np.where(mx > 0, (mx - mn) / (mx + EPS), 0.0).mean())
    rg = R - G
    yb = 0.5 * (R + G) - B
    colourfulness = float(np.sqrt(rg.std() ** 2 + yb.std() ** 2)
                          + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))

    gm = _grid_means(lum, grid)
    p = gm.ravel() / (gm.sum() + EPS)
    spatial_entropy = float(-(p * np.log(p + EPS)).sum() / np.log(grid * grid))

    h, w = lum.shape
    ys, xs = np.mgrid[0:h, 0:w]
    tot = lum.sum() + EPS
    cx = float((lum * xs).sum() / tot / max(w - 1, 1))
    cy = float((lum * ys).sum() / tot / max(h - 1, 1))

    return {
        "brightness": round(float(lum.mean()), 4),
        "brightness_sd": round(float(lum.std()), 4),
        "r_frac": round(mr / s, 4), "g_frac": round(mg / s, 4),
        "b_frac": round(mb / s, 4),
        "warm_cool_ratio": round(mr / (mb + EPS), 4),
        "saturation": round(sat, 4),
        "colourfulness": round(colourfulness, 4),
        "spatial_entropy": round(spatial_entropy, 4),
        "bright_centroid_x": round(cx, 4),
        "bright_centroid_y": round(cy, 4),
    }


def frame_delta(prev_rgb, cur_rgb) -> float:
    """Mean absolute luma change between two frames (motion proxy, 0..1).

    **A proxy, and MGT owns the real thing.** Quantity of motion from video
    belongs to the Musical Gestures Toolbox --- `mg_motion`, which thresholds,
    normalises per clip and works at the recording's own resolution --- and
    micromotion owns motion from markers and accelerometers. This function
    exists because :mod:`ambiscape.vision` is about a room's *light* over a
    day, and a summary of light wants a crude "did anything move" alongside
    it without pulling in a video toolbox.

    Use it for that and nothing else. For any measurement a result rests on,
    use MGT. Measured against `mg_motion` on a Sound Actions clip at 320x180
    it correlates 0.995, which is close enough to be tempting and is not a
    reason to prefer it: it has no threshold, so sensor noise and compression
    shimmer contribute, and it is on whatever grid the caller happens to pass.

    That last point is worth more than it looks. The same comparison against a
    hand-rolled pass at 160x90 gives 0.74, so between the two tests the
    dominant difference is **resolution**, not the threshold --- downsampling
    is itself a low-pass filter on motion. Anyone choosing a grid for a motion
    measure is choosing an answer.
    """
    return round(float(np.abs(luma(cur_rgb) - luma(prev_rgb)).mean()), 5)


def summarize_vision(features, motion=None) -> dict:
    """Roll a day of per-frame feature dicts into a ``vis_`` day summary."""
    rows = list(features)
    if not rows:
        return {"n_frames": 0}
    def col(k):
        return np.array([r[k] for r in rows if k in r], float)
    b = col("brightness")
    out = {
        "n_frames": len(rows),
        "vis_brightness_median": round(float(np.median(b)), 4),
        "vis_brightness_range": round(float(np.percentile(b, 90)
                                            - np.percentile(b, 10)), 4),
        "vis_colourfulness_median": round(float(np.median(col("colourfulness"))), 4),
        "vis_saturation_median": round(float(np.median(col("saturation"))), 4),
        "vis_warm_cool_median": round(float(np.median(col("warm_cool_ratio"))), 4),
        "vis_spatial_entropy_median": round(
            float(np.median(col("spatial_entropy"))), 4),
    }
    if motion is not None and len(motion):
        m = np.asarray(motion, float)
        out["vis_motion_mean"] = round(float(m.mean()), 5)
        out["vis_motion_p90"] = round(float(np.percentile(m, 90)), 5)
    return out


# ----------------------------------------------------------- multimodal wiring

def analyze_frames(frames, times=None) -> dict:
    """Per-frame features + motion + ``vis_`` summary for an iterable of frames.

    ``frames`` yields (H, W, 3) uint8/float RGB arrays; ``times`` (optional)
    gives each frame's timestamp in seconds on the session clock. Returns
    ``{"frames": [...], "summary": {...}}`` -- each per-frame row carries ``t``
    so the visual stream lines up with the audio feature timeline.
    """
    rows, motion, prev = [], [], None
    for i, fr in enumerate(frames):
        t = float(times[i]) if times is not None else float(i)
        row = {"t": round(t, 3), **frame_features(fr)}
        if prev is not None:
            row["motion"] = frame_delta(prev, fr)
            motion.append(row["motion"])
        rows.append(row)
        prev = fr
    return {"frames": rows, "summary": summarize_vision(rows, motion or None)}


def frame_series(source, fps: float = 1.0):
    """Yield ``(t_seconds, rgb)`` from a video file or a folder of images.

    A directory is read as its sorted image files (needs Pillow); any other
    path is decoded with ffmpeg at ``fps`` frames/second (raw RGB piped in
    memory -- no imagery written to disk), matching the module's
    features-not-recordings stance.
    """
    import subprocess
    from pathlib import Path
    p = Path(source)
    if p.is_dir():
        from PIL import Image
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        files = sorted(q for q in p.iterdir() if q.suffix.lower() in exts)
        for i, q in enumerate(files):
            with Image.open(q) as im:
                yield i / fps, np.asarray(im.convert("RGB"))
        return
    import json as _json
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height", "-of", "json", str(p)],
        capture_output=True, text=True)
    st = _json.loads(probe.stdout)["streams"][0]
    w, h = int(st["width"]), int(st["height"])
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(p), "-vf", f"fps={fps}",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    fsz, i = w * h * 3, 0
    try:
        while True:
            buf = proc.stdout.read(fsz)
            if len(buf) < fsz:
                break
            yield i / fps, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            i += 1
    finally:
        proc.stdout.close()
        proc.wait()


def render(result: dict, out_path, title: str = ""):
    """Brightness / colourfulness / motion over time -> a PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = result["frames"]
    t = [r["t"] for r in rows]
    fig, ax = plt.subplots(3, 1, figsize=(9, 6), sharex=True)
    ax[0].plot(t, [r["brightness"] for r in rows], color="0.25")
    ax[0].set_ylabel("brightness")
    ax[1].plot(t, [r["colourfulness"] for r in rows], color="tab:orange")
    ax[1].set_ylabel("colourfulness")
    mt = [(r["t"], r["motion"]) for r in rows if "motion" in r]
    if mt:
        ax[2].plot([a for a, _ in mt], [b for _, b in mt], color="tab:red")
    ax[2].set_ylabel("motion")
    ax[2].set_xlabel("time (s)")
    fig.suptitle(f"{title}: visual features" if title else "visual features")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def run_video(source, out_dir, fps: float = 1.0, merge=None) -> dict:
    """CLI driver: a video's visual features -> ``vision.json`` + ``vision.png``.

    If ``merge`` points at an existing ``summary.json`` (the audio analysis of
    the same room and occasion), the ``vis_`` keys are folded into it, so one
    row describes the audio-visual scene -- the multimodal join.
    """
    import json
    from pathlib import Path
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    series = list(frame_series(source, fps))
    result = analyze_frames((f for _, f in series), [t for t, _ in series])
    (out_dir / "vision.json").write_text(json.dumps(result, indent=2))
    render(result, out_dir / "vision.png", title=Path(source).name)
    if merge:
        mp = Path(merge)
        if mp.exists():
            s = json.loads(mp.read_text())
            s.update(result["summary"])
            mp.write_text(json.dumps(s, indent=2))
    return result["summary"]
