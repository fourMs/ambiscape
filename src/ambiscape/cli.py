"""Command-line interface.

    ambiscape probe   <session-folder>            # metadata only
    ambiscape analyze <session-folder> [-o DIR]   # features + figures + README
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main(argv=None):
    """Entry point for the `ambiscape` command. See the module docstring for the subcommands."""
    ap = argparse.ArgumentParser(prog="ambiscape",
                                 description="Long-duration ambisonic soundscape analysis")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe", help="show session metadata")
    p.add_argument("folder")
    a = sub.add_parser("analyze", help="extract features, figures, README")
    a.add_argument("folder")
    a.add_argument("-o", "--out", default=None,
                   help="output dir (default <folder>/analysis)")
    a.add_argument("--notes", default="", help="free-text session notes for README")
    a.add_argument("--no-resolve", action="store_true",
                   help="skip automatic machine on/off state resolution")
    tx = sub.add_parser("taxonomy",
                        help="render Schaeffer map + Schafer timeline from "
                             "<folder>/annotations.json")
    tx.add_argument("folder")
    tx.add_argument("-o", "--out", default=None)
    tx.add_argument("--activities", default=None, metavar="CSV",
                    help="human activity ground-truth CSV (SINS format: "
                         "'Class;Start time;Stop time', absolute timestamps) "
                         "to overlay on both figures")
    tx.add_argument("--layout", choices=["auto", "activity", "acoustic"],
                    default="auto",
                    help="timeline layout: 'auto' (default) is "
                         "activity-first whenever --activities is given, "
                         "acoustic-first otherwise; 'acoustic' keeps the "
                         "acoustic-first lane timeline even with activities")
    tx.add_argument("--object-window", nargs=2, type=float, default=None,
                    metavar=("MIN_S", "MAX_S"),
                    help="duration window for the Schaeffer map's sound "
                         "objects, in seconds (default 0.2 8): detected "
                         "events outside it are counted in the caption but "
                         "are not objects")
    ob = sub.add_parser("objects",
                        help="profile every clip in a folder as one sound "
                             "object (meso-band descriptors; the session "
                             "descriptors need a minute and return nothing "
                             "on clips)")
    ob.add_argument("folder")
    ob.add_argument("-o", "--out", default=None, metavar="CSV",
                    help="write a row per clip (default <folder>/objects.csv)")

    dr = sub.add_parser("draft",
                        help="pre-fill annotations.draft.json from detected "
                             "states and events (needs a prior analyze run)")
    dr.add_argument("folder")
    dr.add_argument("-o", "--out", default=None,
                    help="analysis dir with cached features "
                         "(default <folder>/analysis)")
    dr.add_argument("--max-tags", type=int, default=None, dest="max_tags",
                    help="PANNs windows to tag (default 40; 0 disables, "
                         "-1 tags every bed and listed event — slow on CPU)")
    dp = sub.add_parser("deposit",
                        help="export non-identifying 1 Hz feature TSVs "
                             "(StillStanding365 schema) to <folder>/deposit/")
    dp.add_argument("folder")
    sg = sub.add_parser("speechgate",
                        help="silero-vad privacy check: fraction of speech "
                             "in WAV file(s) before publishing")
    sg.add_argument("path", help="a WAV file, a folder of WAVs, or a session "
                                 "folder (its takes, decoded where needed)")
    sg.add_argument("--threshold", type=float, default=0.01,
                    help="max allowed speech fraction (default 0.01)")
    sg.add_argument("--json", default=None,
                    help="also write the results to this JSON file")
    rn = sub.add_parser("run",
                        help="the whole chain on one session folder, driven "
                             "by its session.json (see 'ambiscape init')")
    rn.add_argument("folder")
    rn.add_argument("--stage", action="append", default=None,
                    choices=("analyze", "birdnet", "speechgate", "iso", "tags",
                             "post", "report"),
                    help="run only this stage (repeatable; default all)")
    rn.add_argument("--no-ml", action="store_true",
                    help="skip BirdNET, the speech gate and the tags")
    it = sub.add_parser("init", help="write a session.json skeleton into a "
                                     "session folder")
    it.add_argument("folder")
    su = sub.add_parser("supply",
                        help="power-supply pickup or hum in the air: the "
                             "direction ratio of each mains line, per take "
                             "(B-format only)")
    su.add_argument("folder")
    su.add_argument("-o", "--out", default=None,
                    help="output dir (default <folder>/analysis)")
    su.add_argument("--nominal", type=float, default=50.0,
                    help="mains nominal Hz (50 Europe/Asia, 60 Americas)")
    su.add_argument("--bearing", type=float, action="append", default=None,
                    metavar="HZ", help="also the bearing of the line at HZ "
                                       "(repeatable)")
    bn = sub.add_parser("birdnet",
                        help="BirdNET bird-species detections, optionally on "
                             "hi-fi windows only (needs ambiscape[ml])")
    bn.add_argument("folder")
    bn.add_argument("-o", "--out", default=None)
    bn.add_argument("--lat", type=float, default=None)
    bn.add_argument("--lon", type=float, default=None)
    bn.add_argument("--min-conf", type=float, default=0.25)
    bn.add_argument("--hifi-max-diffuse", type=float, default=None,
                    help="skip windows whose median diffuseness exceeds this "
                         "(needs a prior analyze run; e.g. 0.75)")
    rh = sub.add_parser("rhythm",
                        help="strike-level rhythm analysis of quasi-periodic "
                             "pitched sources (needs a prior analyze run)")
    rh.add_argument("folder")
    rh.add_argument("-o", "--out", default=None)
    rh.add_argument("--sources", type=int, default=2,
                    help="max number of sources to track (default 2)")
    rh.add_argument("--stop", type=float, default=None,
                    help="end of the active section in seconds into the "
                         "session (default: auto from band activity)")
    rh.add_argument("--prior", default=None, metavar="JSON",
                    help="informed-prior file: JSON with 'partials_hz' (list), "
                         "optional 'groups' ({name:[hz,...]}), 'strike_k', "
                         "'min_gap_floor'. Bypasses blind partial detection / "
                         "clustering — for distant or low-SNR sources.")
    rh.add_argument("--k", type=float, default=None,
                    help="strike-picking threshold in MADs (overrides prior)")
    rh.add_argument("--min-gap", type=float, default=None, dest="min_gap",
                    help="floor for the minimum intra-cycle gap, s "
                         "(overrides prior)")
    mo = sub.add_parser("modspec",
                        help="multi-scale envelope modulation profile "
                             "(needs a prior analyze run)")
    mo.add_argument("folder")
    mo.add_argument("-o", "--out", default=None)
    wk = sub.add_parser("walk",
                        help="soundwalk mode: segment a moving recording "
                             "into sub-soundscape zones, describe each zone, "
                             "track step cadence (needs a prior analyze run)")
    wk.add_argument("folder")
    wk.add_argument("-o", "--out", default=None)
    wk.add_argument("--threshold-db", type=float, default=4.0,
                    dest="threshold_db",
                    help="feature-novelty contrast a zone boundary must "
                         "reach (default 4.0)")
    wk.add_argument("--min-zone", type=float, default=30.0, dest="min_zone",
                    help="shortest zone to report, s (default 30)")
    wk.add_argument("--gps", default=None, metavar="TRACK.gpx",
                    help="GPX track recorded during the walk: adds distance, "
                         "speed and position per zone, and a route map")
    wk.add_argument("--gps-offset", type=float, default=0.0,
                    dest="gps_offset",
                    help="seconds to add to session time before matching the "
                         "track (for a recorder clock the track does not "
                         "share; calibration.json clock_offset_s is applied "
                         "to the session already)")
    for dom, desc in (
            ("mechanical", "engines/machinery/traffic: low-freq fraction, "
                           "rumble, envelope periodicity"),
            ("anthrophony", "human speech/activity: voice band, syllabic "
                              "modulation, activity"),
            ("geophony", "wind/rain/water: diffuse low-band and flat "
                         "high-band indices")):
        # `anthropophony` is kept as a hidden alias so existing scripts and
        # shell history keep working; the spelling matches the soundscape-ecology
        # literature, which writes anthrophony.
        aliases = ["anthropophony"] if dom == "anthrophony" else []
        dp = sub.add_parser(dom, help=desc + " (needs a prior analyze run)", aliases=aliases)
        dp.add_argument("folder")
        dp.add_argument("-o", "--out", default=None)
    to = sub.add_parser("tonality",
                        help="tonal tracks, harmonicity, pitch-class profile "
                             "(needs a prior analyze run)")
    to.add_argument("folder")
    to.add_argument("-o", "--out", default=None)
    tn = sub.add_parser("tones",
                        help="DIN 45681-style prominent tones: spectral "
                             "peaks vs masking-band level, ΔL in dB, "
                             "time-aggregated — ventilation/appliance hums "
                             "(needs a prior analyze run)")
    tn.add_argument("folder")
    tn.add_argument("-o", "--out", default=None)
    tn.add_argument("--min-dl", type=float, default=6.0, dest="min_dl",
                    help="decibel prominence threshold ΔL (default 6, the "
                         "DIN 45681 decisive audibility criterion)")
    tn.add_argument("--min-fraction", type=float, default=0.1,
                    dest="min_fraction",
                    help="minimum fraction of minutes a tone must be "
                         "present in (default 0.1)")
    mu = sub.add_parser("music",
                        help="librosa tempogram + chromagram "
                             "(needs ambiscape[music]; reads audio directly)")
    mu.add_argument("folder")
    mu.add_argument("-o", "--out", default=None)
    mu.add_argument("--t0", type=float, default=0.0)
    mu.add_argument("--dur", type=float, default=None)
    bg = sub.add_parser("background",
                        help="render a background-only WAV: foreground "
                             "events capped at the running spectral "
                             "background (reads audio directly)")
    bg.add_argument("folder")
    bg.add_argument("-o", "--out", default=None)
    bg.add_argument("--margin-db", type=float, default=12.0, dest="margin_db",
                    help="cap above the background surface, dB: ~3 = strict "
                         "bed, ~12 keeps quiet keynotes like clock ticks "
                         "(default 12)")
    bg.add_argument("--t0", type=float, default=0.0)
    bg.add_argument("--dur", type=float, default=None)
    bg.add_argument("--out-wav", default=None, dest="out_wav",
                    help="output WAV path (default: "
                         "<analysis>/background_<take>_<margin>dB.wav)")
    bg.add_argument("--excerpt", type=float, default=None, metavar="SEC",
                    help="instead of rendering, export the SEC-second "
                         "bit-exact excerpt that best characterizes the "
                         "background (needs a prior analyze run)")
    bg.add_argument("--bst", default=None, metavar="CODE",
                    help="Broad Sound Taxonomy subcategory for the excerpt "
                         "(ss-i indoors, ss-u urban, ss-n nature, ss-s "
                         "synthetic); mandatory on Freesound upload since "
                         "April 2025, so passing it writes an upload sidecar "
                         "beside the WAV")
    bg.add_argument("--licence", default="CC BY 4.0",
                    help="licence recorded in the excerpt sidecar "
                         "(default 'CC BY 4.0')")
    bg.add_argument("--tags", default=None,
                    help="comma-separated tags for the excerpt sidecar")
    bg.add_argument("--any-bst", action="store_true", dest="any_bst",
                    help="allow a non-soundscape --bst code; by default a "
                         "whole-room excerpt must take one of the ss-* "
                         "categories")
    cb = sub.add_parser("calibrate",
                        help="derive and store the dBFS->dB SPL offset "
                             "from a field SPL-meter reading "
                             "(writes/merges calibration.json)")
    cb.add_argument("folder")
    cb.add_argument("--spl", type=float, default=None,
                    help="LAeq in dB(A) read at the mic position over the "
                         "--t0/--dur span")
    cb.add_argument("--offset", type=float, default=None,
                    help="store this dBFS->dB SPL offset directly (skip "
                         "derivation, e.g. from a 94 dB calibrator)")
    cb.add_argument("--t0", type=float, default=None,
                    help="span start, s from recording start (default 0)")
    cb.add_argument("--dur", type=float, default=None,
                    help="span length, s (default: whole recording)")
    cb.add_argument("--take", default=None,
                    help="take filename for a per-take offset "
                         "(multi-device sessions)")
    cb.add_argument("--method", default="",
                    help='provenance note, e.g. "SPL app on bench, LAeq '
                         'over first minute"')
    rs = sub.add_parser("resynth",
                        help="recreate the soundscape from layers of basic "
                             "synthesis models as a self-contained Web "
                             "Audio page (needs a prior analyze run)")
    rs.add_argument("folder")
    rs.add_argument("-o", "--out", default=None,
                    help="output dir (default <folder>/resynthesis)")
    lp = sub.add_parser("loop",
                        help="export a seamlessly loopable prototype "
                             "segment: the window most typical of the "
                             "session, tail cross-faded into the head "
                             "(needs a prior analyze run)")
    lp.add_argument("folder")
    lp.add_argument("-o", "--out", default=None)
    lp.add_argument("--dur", type=float, default=60.0,
                    help="window length scanned, s; the written loop is "
                         "dur - xfade long (default 60)")
    lp.add_argument("--xfade", type=float, default=1.0,
                    help="equal-power seam crossfade, s (default 1)")
    lp.add_argument("--take", type=int, default=None,
                    help="take index (default: the longest take)")
    lp.add_argument("--out-wav", default=None, dest="out_wav",
                    help="output WAV path (default: "
                         "<analysis>/loop_<take>_<dur>s.wav)")
    ca = sub.add_parser("carillon",
                        help="which bells a carillon/bell instrument played: "
                             "strike-note inventory via bell-template salience "
                             "(needs ambiscape[music])")
    ca.add_argument("folder")
    ca.add_argument("-o", "--out", default=None)
    ca.add_argument("--t0", type=float, default=0.0,
                    help="start of the concert in seconds into the take")
    ca.add_argument("--dur", type=float, default=None)
    ca.add_argument("--fmin", type=float, default=110.0,
                    help="lowest candidate strike note, Hz (default 110 = A2)")
    ca.add_argument("--octaves", type=float, default=5.0, dest="octaves",
                    help="CQT range in octaves above fmin (default 5)")
    ca.add_argument("--events", action="store_true",
                    help="also transcribe per-strike events (time + bell "
                         "note(s) per onset) into carillon.json")
    es = sub.add_parser("escapement",
                        help="tick-level regularity of clockwork/escapement "
                             "clicks: beat period, jitter vs wander, beat "
                             "error, Allan deviation (reads audio directly)")
    es.add_argument("folder")
    es.add_argument("-o", "--out", default=None)
    es.add_argument("--t0", type=float, default=0.0,
                    help="start of the analysed span, s into the take")
    es.add_argument("--dur", type=float, default=None)
    es.add_argument("--band", type=float, nargs=2, default=(2000.0, 9000.0),
                    metavar=("LO", "HI"),
                    help="click band in Hz (default 2000 9000)")
    es.add_argument("--k", type=float, default=3.0,
                    help="tick-picking threshold in MADs (default 3)")
    es.add_argument("--min-rate", type=float, default=0.3, dest="min_rate",
                    help="slowest tick rate considered, Hz (default 0.3)")
    es.add_argument("--max-rate", type=float, default=6.0, dest="max_rate",
                    help="fastest tick rate considered, Hz (default 6)")
    vi = sub.add_parser("vision",
                        help="per-frame visual features of a video (or image "
                             "folder): brightness, colour, light direction, "
                             "motion — the multimodal companion to the audio")
    vi.add_argument("source", help="a video file or a folder of image frames")
    vi.add_argument("-o", "--out", default=None)
    vi.add_argument("--fps", type=float, default=1.0,
                    help="frames per second to sample (default 1)")
    vi.add_argument("--merge", default=None,
                    help="an audio summary.json to fold the vis_ keys into")
    et = sub.add_parser("entrain",
                        help="sound-motion entrainment: join a body-motion "
                             "accelerometer series with the session and "
                             "compute level/QoM correlation, azimuth/sway "
                             "coupling, and per-band phase locking "
                             "(needs a prior analyze run)")
    et.add_argument("folder")
    et.add_argument("--motion", required=True,
                    help="CSV/TSV with a timestamp column (ISO 8601 or "
                         "seconds) and accelerometer x/y/z columns (g or "
                         "m/s^2; gravity is removed internally)")
    et.add_argument("-o", "--out", default=None)
    et.add_argument("--surrogates", type=int, default=200,
                    help="circular-shift surrogates per p-value "
                         "(default 200)")
    for name, help_ in (("spatial", "direct/diffuse split, pass-by events, "
                                    "azimuth organization timeline"),
                        ("schedule", "match event streams against civic "
                                     "time grids"),
                        ("timbre", "event timbre templates (rise/decay "
                                   "fingerprints, clustered)")):
        sp = sub.add_parser(name, help=help_ + " (needs a prior analyze run)")
        sp.add_argument("folder")
        sp.add_argument("-o", "--out", default=None)
    rs = sub.add_parser("resolve",
                        help="state-resolved descriptors: summarize each "
                             "machine on/off or day/night state separately "
                             "(needs a prior analyze run)")
    rs.add_argument("folder")
    rs.add_argument("-o", "--out", default=None)
    rs.add_argument("--by", choices=("machine", "diel", "handling"),
                    default="machine",
                    help="split by machine band on/off (default), wall-clock "
                         "day/night, or the handled ends against the rest")
    rs.add_argument("--handling-s", type=float, default=60.0,
                    help="seconds at each end for --by handling (default 60)")
    rs.add_argument("--band", default="250,1000",
                    help="machine band lo,hi Hz for --by machine "
                         "(default 250,1000)")
    rs.add_argument("--night", default="22,6",
                    help="night start,end hour for --by diel (default 22,6)")
    cap = sub.add_parser("capture",
                         help="always-on capture daemon: continuous feature "
                              "extraction to disk (audio discarded per block) "
                              "for month/year-long edge recording [capture]")
    cap.add_argument("root", nargs="?", help="output directory")
    cap.add_argument("--list-devices", action="store_true",
                     help="list audio input devices and exit")
    cap.add_argument("--device", default=None,
                     help="input device id/name (see --list-devices)")
    cap.add_argument("--block-seconds", type=float, default=3600.0,
                     help="seconds per capture block (default 3600 = hourly)")
    cap.add_argument("--channels", type=int, default=4)
    cap.add_argument("--fs", type=int, default=48000)
    cap.add_argument("--order", choices=("ambix", "fuma"), default="ambix")
    cap.add_argument("--keep-audio", action="store_true",
                     help="keep the per-block WAVs (default: discard)")
    cap.add_argument("--no-deposit", action="store_true")
    scn = sub.add_parser("scenes",
                         help="analyze each WAV in a folder as an independent "
                              "one-off scene (for contributed corpora where "
                              "files are separate recordings, not one session)")
    scn.add_argument("folder")
    scn.add_argument("-o", "--out", default=None,
                     help="output dir (default <folder>/analysis/scenes)")
    scn.add_argument("--recursive", action="store_true",
                     help="descend into subfolders")
    lg = sub.add_parser("longitudinal",
                        help="trend + seasonal analysis of dated session "
                             "summaries across a corpus (for year-scale study)")
    lg.add_argument("corpus", help="folder containing dated session subfolders")
    lg.add_argument("-o", "--out", default=None,
                    help="output dir (default <corpus>/analysis)")
    lg.add_argument("--key", action="append", default=None,
                    help="descriptor(s) to analyze (repeatable; default all); "
                         "a figure is written per --key given")
    lg.add_argument("--window-days", type=float, default=365.0,
                    help="trend window in days (default 365 = one year)")
    cat = sub.add_parser("catalog",
                         help="aggregate every <session>/analysis/summary.json "
                              "in a corpus into one CSV + Markdown table")
    cat.add_argument("corpus", help="folder containing session subfolders")
    cat.add_argument("-o", "--out", default=None,
                     help="CSV path (default <corpus>/analysis/catalog.csv)")
    cat.add_argument("--sort", default=None,
                     help="descriptor key to rank sessions by (prints ranking)")
    cat.add_argument("--states", action="store_true",
                     help="include per-state rows from each states.json")
    en = sub.add_parser("enf",
                        help="electric network frequency: track the mains hum "
                             "(50/60 Hz) across a session — electrification "
                             "descriptor + forensic grid trace")
    en.add_argument("folder")
    en.add_argument("-o", "--out", default=None,
                    help="output dir (default <folder>/analysis)")
    en.add_argument("--nominal", type=float, default=50.0,
                    help="mains nominal Hz (50 Europe/Asia, 60 Americas)")
    en.add_argument("--step", type=float, default=300.0,
                    help="seconds between windows (default 300)")
    en.add_argument("--win", type=float, default=60.0,
                    help="window length in seconds (default 60)")
    cmp_p = sub.add_parser("compare",
                           help="cross-session comparison of two or more "
                                "analyzed sessions of the same place: "
                                "clock-aligned timelines, per-state LTAS, "
                                "azimuth roses, descriptor tables")
    cmp_p.add_argument("folders", nargs="+", help="analyzed session folders")
    cmp_p.add_argument("-o", "--out", default=None,
                       help="output dir (default "
                            "<first>/../comparisons/<joined names>)")
    cmp_p.add_argument("--lines", default=None,
                       help="comma-separated Hz to check tonal-line "
                            "prominence at (a machine fingerprint, e.g. "
                            "146,258,650,820)")
    cmp_p.add_argument("--band", default=None,
                       help="F0:F1 Hz band for a clock-aligned band "
                            "timeline (e.g. 2000:8000 for dawn chorus)")
    cmp_p.add_argument("--hours", default=None,
                       help="H0:H1 clock hours restricting the band "
                            "timeline (> 24 = day 2, e.g. 27:34)")
    cmp_p.add_argument("--state", default="machine_on",
                       help="state name to shade / mask by "
                            "(default machine_on)")
    net = sub.add_parser("network",
                         help="multi-recorder acoustic network: pairwise "
                              "coupling, lags and graph measures across "
                              "the analysed node sessions of one building "
                              "on a common clock")
    net.add_argument("folder",
                     help="folder whose subfolders are the analysed node "
                          "sessions (one recorder per room)")
    net.add_argument("-o", "--out", default=None,
                     help="output dir (default <folder>/analysis)")
    net.add_argument("--win", type=float, default=120.0,
                     help="cross-correlation window, s (default 120)")
    net.add_argument("--max-lag", type=float, default=4.0, dest="max_lag",
                     help="lag search half-range, s (default 4)")
    net.add_argument("--threshold", type=float, default=0.35,
                     help="coupling needed for a graph edge (default 0.35)")
    arr = sub.add_parser("array",
                         help="spaced-microphone array analysis of one "
                              "multichannel WAV (SINS-style linear MEMS "
                              "node): GCC-PHAT TDOAs, bearing track, "
                              "coherence vs the diffuse-field curve")
    arr.add_argument("recording", help="multichannel WAV, one channel per mic")
    arr.add_argument("--geometry", default=None, metavar="JSON",
                     help='mic geometry file: {"mics": [[x, y], ...], '
                          '"c": 343} in metres (or a flat on-axis list)')
    arr.add_argument("--spacing", type=float, default=None, metavar="M",
                     help="uniform linear spacing in metres (alternative "
                          "to --geometry; mic count from the file)")
    arr.add_argument("-o", "--out", default=None,
                     help="output dir (default <recording dir>/analysis)")
    arr.add_argument("--frame", type=float, default=0.1,
                     help="GCC-PHAT frame length, s (default 0.1)")
    arr.add_argument("--hop", type=float, default=None,
                     help="frame hop, s (default half a frame)")
    arr.add_argument("--win", type=float, default=4.0,
                     help="coherence window, s (default 4)")
    arr.add_argument("--min-conf", type=float, default=0.2, dest="min_conf",
                     help="confidence needed for a frame to count as a "
                          "reliable bearing (default 0.2)")
    sw = sub.add_parser("sweep",
                        help="generate an exponential sine sweep + matched "
                             "inverse filter for impulse-response "
                             "measurement (Farina method)")
    sw.add_argument("-o", "--out", default="sweep.wav",
                    help="output WAV (default sweep.wav); the inverse "
                         "filter and a JSON parameter sidecar are written "
                         "alongside")
    sw.add_argument("--duration", type=float, default=10.0,
                    help="sweep length, s (default 10)")
    sw.add_argument("--f0", type=float, default=40.0,
                    help="start frequency, Hz (default 40)")
    sw.add_argument("--f1", type=float, default=18000.0,
                    help="end frequency, Hz (default 18000)")
    sw.add_argument("--fs", type=int, default=48000,
                    help="sample rate (default 48000)")
    sw.add_argument("--amplitude", type=float, default=0.5,
                    help="peak amplitude; 0.5 = -6 dBFS headroom (default)")
    rl = sub.add_parser("releases",
                        help="reverberation per octave band from the releases "
                             "of sustained notes (wind, brass, voice), without "
                             "an impulse response")
    rl.add_argument("recording", help="audio file; channels are averaged")
    rl.add_argument("--min-drop", type=float, default=25.0, dest="min_drop",
                    help="fall in dB a release needs before the next note "
                         "(default 25)")
    rl.add_argument("--json", default=None,
                    help="write the full result, per-release decays "
                         "included, to this JSON file")
    im = sub.add_parser("impulse",
                        help="deconvolve a recorded sweep to an impulse "
                             "response; octave-band T60/T20/T30, EDT, "
                             "C50/C80, D50, STI, IACC")
    im.add_argument("recording",
                    help="WAV of the sweep as played back in the room")
    im.add_argument("--inverse", default=None,
                    help="matched inverse-filter WAV (from 'ambiscape "
                         "sweep')")
    im.add_argument("--params", default=None,
                    help="sweep JSON sidecar to regenerate the inverse "
                         "from (default: sweep.json next to the recording)")
    im.add_argument("-o", "--out", default=None,
                    help="output IR path (default <recording dir>/ir.wav)")
    im.add_argument("--pre-ms", type=float, default=5.0, dest="pre_ms",
                    help="milliseconds kept before the direct sound "
                         "(default 5); earlier material — pre-ringing and "
                         "harmonic-distortion images — is trimmed")
    im.add_argument("--dur", type=float, default=None,
                    help="cap the IR tail, s (default: to the end)")
    au = sub.add_parser("auralize",
                        help="convolve dry audio with a measured impulse "
                             "response (partitioned FFT convolution)")
    au.add_argument("dry", help="dry (anechoic-ish) WAV to place in the room")
    au.add_argument("--ir", required=True, help="impulse-response WAV")
    au.add_argument("-o", "--out", default=None,
                    help="output WAV (default <dry stem>_wet.wav)")
    au.add_argument("--no-normalize", action="store_true",
                    help="keep raw convolution gain instead of matching "
                         "the dry input's peak")
    iso_p = sub.add_parser("iso",
                           help="ISO 12913-3 psychoacoustic indicators "
                                "(MoSQITo) on representative segments")
    iso_p.add_argument("folder")
    iso_p.add_argument("-o", "--out", default=None,
                       help="analysis dir (default <folder>/analysis)")
    iso_p.add_argument("--dur", type=float, default=30.0,
                       help="seconds per segment (default 30)")
    iso_p.add_argument("--offset", type=float, default=None,
                       help="dBFS->dB SPL offset override")
    sv = sub.add_parser("survey",
                        help="ISO 12913-2 Method A questionnaire responses "
                             "-> 12913-3 circumplex (per-respondent points, "
                             "mean, 95%% ellipse) + srv_ keys in summary.json")
    sv.add_argument("folder")
    sv.add_argument("--responses", required=True, metavar="CSV",
                    help="one row per respondent; columns = the eight "
                         "12913-2 scales (5- or 100-point, auto-detected), "
                         "extra columns kept")
    sv.add_argument("-o", "--out", default=None,
                    help="output dir (default <folder>/analysis)")
    dv = sub.add_parser("doavalidate",
                        help="validate the energy-based direction estimate "
                             "against DCASE STARSS annotations: per-frame "
                             "azimuth error on single-source frames, "
                             "circular statistics + error-rose figure")
    dv.add_argument("folder",
                    help="folder of FOA WAV clips (e.g. a STARSS foa_dev "
                         "fold)")
    dv.add_argument("--annotations", required=True, metavar="DIR",
                    help="folder of STARSS metadata CSVs matching the "
                         "clips by file stem")
    dv.add_argument("-o", "--out", default=None,
                    help="output dir (default <folder>/analysis)")
    dv.add_argument("--frame", type=float, default=0.1,
                    help="label frame length in seconds (default 0.1, "
                         "the STARSS grid)")
    tsc = sub.add_parser("timescales",
                         help="what each descriptor needs and what rooms do: "
                              "print the observation-window registry, or "
                              "render the timescale figure")
    tsc.add_argument("--figure", metavar="PNG", default=None,
                     help="render the figure to this path instead of "
                          "printing the table")
    tsc.add_argument("--csv", action="store_true",
                     help="print the registry as CSV for a report table")

    args = ap.parse_args(argv)

    if args.cmd == "doavalidate":
        from . import starss
        try:
            doc = starss.run_validation(args.folder, args.annotations,
                                        out_dir=args.out,
                                        frame_s=args.frame)
        except FileNotFoundError as e:
            print(e)
            return 1
        for stem, s in doc["per_clip"].items():
            print(f"  {stem}: {s['n_frames']} single-source frames, "
                  f"median |err| {s['median_abs_deg']}°")
        o = doc["overall"]
        print(f"  overall: n={o['n_frames']}, median |err| "
              f"{o['median_abs_deg']}° (IQR {o['iqr_deg']}°), bias "
              f"{o['bias_deg']}°, within 20°: {o['within_20deg']*100:.0f}%"
              f"; {doc['n_multi_excluded']} multi-source frame(s) excluded")
        out = Path(args.out) if args.out else Path(args.folder) / "analysis"
        print(f"wrote {out/'doavalidate.json'}, {out/'doavalidate.png'}")
        return 0

    if args.cmd == "survey":
        from . import survey as srv_mod
        doc = srv_mod.run_survey(args.folder, args.responses, out_dir=args.out)
        out = Path(args.out) if args.out else Path(args.folder) / "analysis"
        print(f"  {doc['n']} respondent(s) ({doc['scale']}"
              + (f", {doc['n_skipped']} skipped" if doc["n_skipped"] else "")
              + f"): pleasantness {doc['pleasantness_mean']:+.3f}, "
              f"eventfulness {doc['eventfulness_mean']:+.3f} "
              f"-> {doc['quadrant']} quadrant, dispersion {doc['dispersion']}")
        if "vs_measurement" in doc:
            from .survey import vs_table
            print("\n".join("  " + l
                            for l in vs_table(doc["vs_measurement"]).splitlines()))
        print(f"wrote {out/'survey.json'}, {out/'survey.png'}; "
              f"srv_ keys merged into {out/'summary.json'}")
        return 0

    if args.cmd == "deposit":
        from .deposit import export_session
        outs = export_session(args.folder)
        if not outs:
            print("no cached features — run 'ambiscape analyze' first")
            return 1
        for o in outs:
            print(f"wrote {o}")
        return 0

    if args.cmd == "speechgate":
        from .ml import speech_gate
        p = Path(args.path)
        names = {}
        if p.is_dir():
            try:
                from .io import open_session
                takes = open_session(p).takes
                files = [t.audio_path for t in takes]
                names = {str(t.audio_path): t.path.name for t in takes}
            except FileNotFoundError:
                files = sorted(p.glob("*.wav")) + sorted(p.glob("*.WAV"))
        else:
            files = [p]
        ok, doc = True, {}
        for f in files:
            r = speech_gate(f, threshold=args.threshold)
            verdict = "PASS" if r["passes"] else "FAIL"
            ok &= r["passes"]
            extra = ("" if r["passes"] else
                     f" (first speech at {r['first_speech_at_s']}s)")
            name = names.get(str(f), Path(f).name)
            print(f"  {verdict}  {name}: {r['speech_fraction']*100:.2f}% "
                  f"speech, {r['n_speech_segments']} segment(s){extra}")
            doc[name] = {"verdict": verdict,
                         "speech_pct": round(100 * r["speech_fraction"], 2),
                         "segments": r["n_speech_segments"]}
        if args.json:
            Path(args.json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json).write_text(json.dumps(
                {"threshold": args.threshold, "takes": doc, "n_takes": len(doc),
                 "segments_total": sum(v["segments"] for v in doc.values()),
                 "max_speech_pct": max((v["speech_pct"] for v in doc.values()),
                                       default=None)}, indent=1))
        return 0 if ok else 2

    if args.cmd == "run":
        from . import runner
        runner.run(args.folder, stages=args.stage, ml=not args.no_ml)
        return 0

    if args.cmd == "init":
        from . import runner
        try:
            print(f"wrote {runner.init_config(args.folder)}")
        except FileExistsError as e:
            print(f"error: {e}")
            return 1
        return 0

    if args.cmd == "supply":
        from . import enf as enf_mod
        from .io import open_session
        sess = open_session(args.folder)
        out = Path(args.out) if args.out else Path(args.folder) / "analysis"
        out.mkdir(parents=True, exist_ok=True)
        takes = {}
        for t in sess.takes:
            sig = enf_mod.supply_signature(t.audio_path, nominal=args.nominal,
                                           wyzx=t.wyzx)
            if args.bearing and sig["verdict"] != "not ambix":
                sig["bearings"] = [enf_mod.line_bearing(t.audio_path, f0, wyzx=t.wyzx)
                                   for f0 in args.bearing]
            takes[t.path.name] = sig
            f1 = sig.get("fundamental", {})
            print(f"  {t.path.name}: {sig['verdict']}"
                  + (f" (line {f1['prom_W_db']} dB in W, direction ratio "
                     f"{f1['line_minus_ring_db']} dB vs surround)" if f1 else ""))
        (out / "supply.json").write_text(json.dumps(
            {"nominal_hz": args.nominal, "min_prom_db": enf_mod.SUPPLY_MIN_PROM_DB,
             "pickup_db": enf_mod.SUPPLY_PICKUP_DB, "takes": takes}, indent=1))
        print(f"wrote {out / 'supply.json'}")
        return 0

    if args.cmd == "resolve":
        from .io import open_session
        from .features import load_features
        from . import resolve as rmod
        sess = open_session(args.folder)
        out = Path(args.out) if args.out else Path(args.folder) / "analysis"
        paths = sorted((out / "features").glob("*.npz"))
        if not paths:
            print(f"no cached features in {out} — run 'ambiscape analyze'")
            return 1
        F = load_features(paths)
        if args.by == "machine":
            lo, hi = (float(v) for v in args.band.split(","))
            states = rmod.machine_states(F, band=(lo, hi))
        elif args.by == "handling":
            states = rmod.handling_states(F, handling_s=args.handling_s)
        else:
            nlo, nhi = (int(v) for v in args.night.split(","))
            states = rmod.diel_states(F, sess, night=(nlo, nhi))
        res = rmod.resolve(F, states)
        doc = {"states": {k: {"intervals_s": states[k], **v}
                          for k, v in res.items()}}
        (out / "states.json").write_text(json.dumps(doc, indent=2))
        for label, s in res.items():
            print(f"  {label}: {s['duration_min']} min, Leq {s['leq_dbfs']} "
                  f"dBFS, psi {s['diffuseness_median']}, events/min "
                  f"{s['events_per_min']}, NDSI {s.get('ndsi')}")
        print(f"wrote {out/'states.json'}")
        return 0

    if args.cmd == "capture":
        from . import capture as cap_mod
        if args.list_devices:
            if not cap_mod.capture_available():
                print("sounddevice not installed — pip install "
                      "'ambiscape[capture]'")
                return 1
            print(cap_mod.list_devices())
            return 0
        if not args.root:
            print("usage: ambiscape capture <root> [options]  "
                  "(or --list-devices)")
            return 1
        if not cap_mod.capture_available():
            print("sounddevice not installed — pip install "
                  "'ambiscape[capture]'")
            return 1
        import signal
        daemon = cap_mod.CaptureDaemon(
            args.root, fs=args.fs, channels=args.channels,
            block_seconds=args.block_seconds, device=args.device,
            order=args.order, keep_audio=args.keep_audio,
            deposit=not args.no_deposit)
        signal.signal(signal.SIGTERM, lambda *a: daemon.stop())
        signal.signal(signal.SIGINT, lambda *a: daemon.stop())
        print(f"capturing to {args.root} — Ctrl-C to stop")
        daemon.run()
        daemon.finish()
        print("stopped; day rolled up")
        return 0

    if args.cmd == "scenes":
        from .io import open_recording
        from .features import extract_session, load_features
        from .resolve import full_summary
        folder = Path(args.folder)
        it = folder.rglob("*") if args.recursive else folder.iterdir()
        wavs = sorted(w for w in it if w.suffix.lower() == ".wav")
        if not wavs:
            print(f"no WAV files in {folder}")
            return 1
        out = Path(args.out) if args.out else folder / "analysis" / "scenes"
        n_ok = 0
        for w in wavs:
            try:
                sess = open_recording(w)
            except (KeyError, ValueError) as e:
                print(f"  skip {w.name}: no BWF timestamp ({e})")
                continue
            adir = out / sess.name / "analysis"
            F = load_features(extract_session(sess, adir / "features",
                                              verbose=False))
            summary = full_summary(F)
            summary["date"] = sess.takes[0].date
            parts = sess.name.split("_")
            if len(parts) >= 4:
                summary["city"], summary["setting"] = parts[2], "_".join(parts[3:])
            (adir / "summary.json").write_text(json.dumps(summary, indent=2))
            n_ok += 1
            print(f"  {sess.name}: Leq {summary['leq_dbfs']}, psi "
                  f"{summary['diffuseness_median']}, ev/min "
                  f"{summary['events_per_min']}, NDSI {summary.get('ndsi')}")
        print(f"{n_ok}/{len(wavs)} scenes -> {out}")
        print(f"  aggregate with:  ambiscape catalog {out}")
        return 0

    if args.cmd == "longitudinal":
        from . import longitudinal as lg_mod
        out = Path(args.out) if args.out else Path(args.corpus) / "analysis"
        doc = lg_mod.run_corpus(args.corpus, out, keys=args.key,
                                window_days=args.window_days)
        if not doc["descriptors"]:
            print(f"no dated summaries with >=3 points under {args.corpus} "
                  "— run 'ambiscape analyze' on the sessions first")
            return 1
        print(f"  {doc['n_sessions']} dated sessions, "
              f"{doc['date_range'][0]}..{doc['date_range'][1]}")
        for k, s in list(doc["descriptors"].items())[:12]:
            print(f"    {k}: trend {s['trend_per_year']:+}/yr, "
                  f"seasonal amp {s['seasonal_amplitude']} "
                  f"(peak month {s['peak_month']})")
        s = lg_mod.collect_series(args.corpus, keys=args.key)
        for k in (args.key or []):
            if k in s["series"]:
                lg_mod.render(s["dates"], s["series"][k],
                              out / f"longitudinal_{k}.png", key=k,
                              window_days=args.window_days)
                print(f"wrote {out}/longitudinal_{k}.png")
        print(f"wrote {out}/longitudinal.json")
        return 0

    if args.cmd == "timescales":
        from . import timescales as ts_mod
        if args.figure:
            out = ts_mod.figure(args.figure)
            print(f"wrote {out}")
            return 0
        rows = ts_mod.table()
        if args.csv:
            import csv as _csv
            import sys as _sys
            w = _csv.DictWriter(_sys.stdout, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
            return 0
        print(f"{'descriptor':<32} {'needs':>9}  {'kind':<5} {'source':<9} why")
        for r in rows:
            secs = r["min_s"]
            pretty = (f"{secs:.0f} s" if secs < 60 else
                      f"{secs/60:.0f} min" if secs < 3600 else
                      f"{secs/3600:.0f} h")
            print(f"{r['descriptor']:<32} {pretty:>9}  {r['kind']:<5} "
                  f"{r['source']:<9} {r['why'][:60]}")
        n_ass = sum(1 for r in rows if r["source"] == "asserted")
        print(f"\n{len(rows)} descriptors; {n_ass} of the windows are "
              f"asserted rather than measured.")
        return 0

    if args.cmd == "catalog":
        from . import catalog as cat_mod
        col = cat_mod.collect(args.corpus, include_states=args.states)
        if not col:
            print(f"no summary.json found under {args.corpus} — run "
                  "'ambiscape analyze' on the sessions first")
            return 1
        out = Path(args.out) if args.out else \
            Path(args.corpus) / "analysis" / "catalog.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        cat_mod.to_csv(col, out)
        (out.with_suffix(".md")).write_text(cat_mod.to_markdown(col))
        print(f"  {len(col)} sessions -> {out} and {out.with_suffix('.md')}")
        if args.sort:
            for name, val in cat_mod.rank(col, args.sort):
                print(f"    {val:>10.2f}  {name}")
        return 0

    if args.cmd == "enf":
        from . import enf as enf_mod
        from .io import open_session
        sess = open_session(args.folder)
        out = Path(args.out) if args.out else Path(args.folder) / "analysis"
        out.mkdir(parents=True, exist_ok=True)
        track = enf_mod.enf_track(sess, step_s=args.step, win_s=args.win,
                                  nominal=args.nominal)
        summary = enf_mod.enf_summary(track, nominal=args.nominal)
        doc = {"nominal_hz": args.nominal, **summary}
        (out / "enf.json").write_text(json.dumps(doc, indent=2, default=float))
        if len(track["t"]):
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            k0 = sorted(track["f"])[0]
            good = track["rise"][k0] >= 6.0
            th = (track["t"] - track["t"][0]) / 3600
            fig, ax = plt.subplots(figsize=(11, 3.6), dpi=130)
            ax.axhline(args.nominal, color="0.7", lw=0.8, ls="--")
            ax.plot(th[good], track["f"][k0][good], ".-", ms=4, lw=0.8,
                    color="#2a78d6")
            ax.set(xlabel="time (h)", ylabel=f"mains freq (Hz, ÷{k0})",
                   title=f"{sess.name} — ENF trace "
                         f"(mean {summary.get('mean_hz')} Hz, "
                         f"coverage {summary.get('coverage')})")
            ax.grid(alpha=0.25, lw=0.5)
            fig.tight_layout()
            fig.savefig(out / "enf.png")
            plt.close(fig)
        print(f"  nominal {args.nominal} Hz: mean {summary.get('mean_hz')} Hz, "
              f"coverage {summary.get('coverage')}, "
              f"rise {summary.get('median_rise_db')} dB, "
              f"harmonic agreement {summary.get('harmonic_agreement_mhz')} mHz")
        print(f"wrote {out/'enf.json'}"
              + (f" and {out/'enf.png'}" if len(track['t']) else ""))
        return 0

    if args.cmd == "compare":
        from . import compare as cmp_mod
        folders = [Path(f) for f in args.folders]
        if len(folders) < 2:
            print("compare needs at least two session folders")
            return 1
        out = Path(args.out) if args.out else \
            folders[0].parent / "comparisons" / "-vs-".join(
                f.name for f in folders)[:150]
        lines = [float(v) for v in args.lines.split(",")] if args.lines \
            else None
        band = tuple(float(v) for v in args.band.split(":")) if args.band \
            else None
        hours = tuple(float(v) for v in args.hours.split(":")) if args.hours \
            else None
        doc = cmp_mod.run_compare(folders, out, lines=lines, band=band,
                                  hours=hours, state=args.state)
        for name in doc["sessions"]:
            p = doc["pooled"][name]
            print(f"  {name}: LAeq {p.get('laeq_dbfs')} dBFS, "
                  f"L90 {p.get('L90')}, events/min {p.get('events_per_min')}, "
                  f"NDSI {p.get('ndsi')}")
        if "line_prominence" in doc:
            for name, ls in doc["line_prominence"].items():
                pr = ", ".join(f"{f}: {v['prominence_db']} dB"
                               for f, v in ls.items())
                print(f"    lines {name}: {pr}")
        print(f"wrote {out}/compare.json and "
              f"{len(doc['figures'])} figure(s)")
        return 0

    if args.cmd == "network":
        from . import network as net_mod
        out = Path(args.out) if args.out else Path(args.folder) / "analysis"
        doc = net_mod.run_network(args.folder, out_dir=out, win_s=args.win,
                                  max_lag_s=args.max_lag,
                                  threshold=args.threshold)
        print(f"  {len(doc['nodes'])} nodes, {doc['n_windows']} windows "
              f"of {args.win:.0f} s")
        print(f"  edge density median {doc['density_median']}, "
              f"hub {doc['hub_node']} "
              f"(strength {doc['strength_median'][doc['hub_node']]})")
        if doc.get("strongest_pair"):
            sp = doc["strongest_pair"]
            print(f"  strongest edge {sp['nodes'][0]} -> {sp['nodes'][1]}: "
                  f"coupling {sp['coupling']}, lag {sp['lag_s']} s")
        print(f"wrote {out}/network.json and {out}/network.png")
        return 0

    if args.cmd == "array":
        from . import array as arr_mod
        if (args.geometry is None) == (args.spacing is None):
            print("give exactly one of --geometry or --spacing")
            return 1
        if args.geometry:
            geom = args.geometry
        else:
            import soundfile as sf
            nch = sf.info(args.recording).channels
            geom = {"mics": [[k * args.spacing, 0.0] for k in range(nch)]}
        doc = arr_mod.run_array(args.recording, geom, out_dir=args.out,
                                frame_s=args.frame, hop_s=args.hop,
                                win_s=args.win, min_conf=args.min_conf)
        out = Path(args.out) if args.out else \
            Path(args.recording).parent / "analysis"
        npairs = len(doc["tdoa_median_ms"])
        print(f"  {doc['n_mics']} mics, {npairs} pairs, "
              f"{doc['n_frames']} frames of {doc['params']['frame_s']:.3f} s")
        if doc["bearing"]:
            b = doc["bearing"]
            print(f"  bearing median {b['median_deg']}° from the axis "
                  f"(IQR {b['iqr_deg']}°), confident frames "
                  f"{b['confident_fraction']:.0%} — front-back ambiguous, "
                  f"endfire-blind")
        else:
            print("  geometry not linear — no bearing track (TDOAs and "
                  "coherence only)")
        print(f"  gamma_array median {doc['gamma_array_median']} "
              f"(0 = direct wavefront, 1 = diffuse; spaced-omni proxy, "
              f"not the FOA psi)")
        print(f"wrote {out/'array.json'} and "
              f"{len(doc['figures'])} figure(s)")
        return 0

    if args.cmd == "birdnet":
        from .io import open_session
        from .ml import birdnet_available, birdnet_session
        if not birdnet_available():
            print("birdnetlib not installed — pip install 'ambiscape[ml]'")
            return 1
        sess = open_session(args.folder)
        out = Path(args.out) if args.out else Path(args.folder) / "analysis"
        F = None
        if args.hifi_max_diffuse is not None:
            from .features import load_features
            paths = sorted((out / "features").glob("*.npz"))
            if not paths:
                print(f"no cached features in {out} — run 'ambiscape analyze'")
                return 1
            F = load_features(paths)
        doc = birdnet_session(sess, F=F, lat=args.lat, lon=args.lon,
                              min_conf=args.min_conf,
                              hifi_max_diffuse=args.hifi_max_diffuse)
        out.mkdir(parents=True, exist_ok=True)
        (out / "birdnet.json").write_text(json.dumps(doc, indent=2))
        print(f"  {doc['n_windows_with_birds']}/{doc['n_windows_analyzed']} "
              f"windows with birds, {doc['n_species']} species")
        for s in doc["species"][:10]:
            print(f"    {s['common_name']} ({s['species']}): "
                  f"{s['n']}×, max conf {s['max_conf']}")
        print(f"wrote {out/'birdnet.json'}")
        return 0

    if args.cmd == "iso":
        from .features import load_features
        from .io import open_session
        from . import iso as iso_mod
        if not iso_mod.mosqito_available():
            print("MoSQITo not installed — pip install 'ambiscape[iso]'")
            return 1
        sess = open_session(args.folder)
        base = Path(args.out) if args.out else Path(args.folder) / "analysis"
        fdir = base / "features"
        paths = sorted(fdir.glob("*.npz"))
        if not paths:
            print(f"no cached features in {fdir} — run 'ambiscape analyze' first")
            return 1
        F = load_features(paths)
        res = iso_mod.segment_indicators(sess, F, args.folder,
                                         dur=args.dur, offset=args.offset)
        out = base / "iso_indicators.json"
        out.write_text(json.dumps(res, indent=2))
        if not res["calibrated"]:
            print("WARNING:", res["warning"])
        for kind, seg in res["segments"].items():
            if seg.get("also_kinds"):
                print(f"  note: {', '.join(seg['also_kinds'])} fall on the "
                      f"same window as {kind} — computed once")
            print(f"  {kind} ({seg['dur_s']} s) @ {seg['t0']}: "
                  f"N5 {seg['N5_sone_max_ear']} sone "
                  f"(max ear), sharpness {seg['left']['sharpness_median_acum']}"
                  f"/{seg['right']['sharpness_median_acum']} acum, "
                  f"FS {seg['left']['fluctuation_strength_vacil']}"
                  f"/{seg['right']['fluctuation_strength_vacil']} vacil "
                  f"[{seg['binaural_method']}]")
        print(f"wrote {out}")
        return 0

    if args.cmd == "tones":
        from .features import load_features
        from . import iso as iso_mod
        base = Path(args.out) if args.out else Path(args.folder) / "analysis"
        paths = sorted((base / "features").glob("*.npz"))
        if not paths:
            print(f"no cached features in {base} — run 'ambiscape analyze' first")
            return 1
        F = load_features(paths)
        tones = iso_mod.prominent_tones(F["minspec"], F["freqs"],
                                        min_fraction=args.min_fraction,
                                        min_dl_db=args.min_dl)
        doc = {"min_dl_db": args.min_dl, "min_fraction": args.min_fraction,
               "n_prominent_tones": len(tones), "tones": tones}
        (base / "tones.json").write_text(json.dumps(doc, indent=2))
        if not tones:
            print(f"  no persistent tones with ΔL ≥ {args.min_dl} dB")
        for tn in tones:
            print(f"  {tn['f_hz']:>8.1f} Hz: ΔL {tn['dL_median_db']} dB "
                  f"(max {tn['dL_max_db']}), present "
                  f"{tn['present_fraction']:.0%} ({tn['n_minutes']} min)")
        print(f"wrote {base/'tones.json'}")
        return 0

    if args.cmd == "draft":
        from .features import load_features
        from .io import open_session
        from .draft import draft_annotations
        base = Path(args.out) if args.out else Path(args.folder) / "analysis"
        fdir = base / "features"
        paths = sorted(fdir.glob("*.npz"))
        if not paths:
            print(f"no cached features in {fdir} — run 'ambiscape analyze' first")
            return 1
        F = load_features(paths)
        try:
            sess = open_session(args.folder)
        except (FileNotFoundError, ValueError):
            sess = None
        from .draft import MAX_TAGGED
        mt = MAX_TAGGED if args.max_tags is None else (
            None if args.max_tags < 0 else args.max_tags)
        out = draft_annotations(F, args.folder, session=sess, max_tagged=mt)
        doc = json.loads(out.read_text())
        n_obj = len(doc["objects"])
        n_tag = sum(1 for o in doc["objects"] for h in o.get("_hints", [{}])
                    if "tags" in h) + sum(1 for o in doc["objects"]
                                          if "_tags" in o)
        print(f"wrote {out} ({n_obj} draft objects, {n_tag} PANNs-tagged "
              f"windows) — edit, save as annotations.json, then run "
              f"'ambiscape taxonomy'")
        return 0

    if args.cmd == "rhythm":
        from .io import open_session
        from .rhythm import run_session
        sess = open_session(args.folder)
        out = Path(args.out) if args.out else Path(args.folder) / "analysis"
        if not (out / "features").exists():
            print(f"no cached features in {out} — run 'ambiscape analyze' first")
            return 1
        print(f"rhythm analysis: {sess.name}")
        kw = {}
        if args.prior:
            import json as _json
            prior = _json.loads(Path(args.prior).read_text())
            kw["partials"] = prior.get("partials_hz")
            kw["groups"] = prior.get("groups")
            kw["strike_k"] = prior.get("strike_k", 1.5)
            kw["min_gap_floor"] = prior.get("min_gap_floor")
        if args.k is not None:
            kw["strike_k"] = args.k
        if args.min_gap is not None:
            kw["min_gap_floor"] = args.min_gap
        summary = run_session(sess, out, n_sources=args.sources,
                              t_stop=args.stop, **kw)
        for src in summary["sources"]:
            print(f"  source {src['name']}: period {src['period_s']} s, "
                  f"{src['n_strikes']} strikes, az {src['azimuth_deg']} deg, "
                  f"partials {src['partials_hz'][:5]}...")
        print(f"wrote {out/'rhythm_overview.png'} and {out/'rhythm.json'}")
        return 0

    if args.cmd == "music":
        from .io import open_session
        from .music import run_session
        sess = open_session(args.folder)
        out = Path(args.out) if args.out else Path(args.folder) / "analysis"
        out.mkdir(parents=True, exist_ok=True)
        doc = run_session(sess, out, t0=args.t0, dur=args.dur)
        print(f"  global tempo {doc['tempo_bpm_global']} BPM "
              f"(period {doc['tempo_period_s']} s); top pitch classes "
              f"{', '.join(doc['top_pitch_classes'])}")
        print(f"wrote {out/'music.png'} and {out/'music.json'}")
        return 0

    if args.cmd == "background":
        from .io import open_session
        from .render import run_session
        sess = open_session(args.folder)
        out = Path(args.out) if args.out else Path(args.folder) / "analysis"
        out.mkdir(parents=True, exist_ok=True)
        if args.excerpt:
            from .features import load_features
            from .render import characteristic_excerpt
            if args.bst:
                # before the export, not after: a typo should not cost a
                # file on disk and a second run
                from .deposit import validate_bst_category
                try:
                    args.bst = validate_bst_category(
                        args.bst, soundscape_only=not args.any_bst)
                except ValueError as e:
                    print(f"error: {e}")
                    return 1
            feats = sorted((out / "features").glob("*.npz"))
            if not feats:
                print("no cached features - run 'ambiscape analyze' first")
                return 1
            F = load_features(feats)
            doc = characteristic_excerpt(sess, F, out, dur_s=args.excerpt,
                                         out_path=args.out_wav)
            print(f"  excerpt at {doc['clock']} "
                  f"({doc['t0_in_take_s']} s into take): spectral distance "
                  f"{doc['spectral_distance_db']} dB, eventful "
                  f"{doc['eventful_fraction']:.0%}")
            print(f"wrote {doc['out_path']}")
            if args.bst:
                from .deposit import BST_CATEGORIES, freesound_sidecar
                tags = ([t.strip() for t in args.tags.split(",") if t.strip()]
                        if args.tags else [])
                side = freesound_sidecar(
                    doc["out_path"], args.bst, licence=args.licence,
                    tags=tags, soundscape_only=not args.any_bst,
                    extra={"session": sess.name,
                           "excerpt_clock": doc["clock"],
                           "excerpt_dur_s": doc["dur_s"],
                           "excerpt_method": doc["_method_note"]})
                print(f"wrote {side} "
                      f"({args.bst}: {BST_CATEGORIES[args.bst]})")
                print("  run 'ambiscape speechgate' on the excerpt and record "
                      "the fraction before uploading")
            return 0
        print(f"background render: {sess.name}")
        doc = run_session(sess, out, margin_db=args.margin_db, t0=args.t0,
                          dur=args.dur, out_path=args.out_wav)
        print(f"  {doc['rendered_s']} s rendered, exceedance "
              f"{doc['exceed_fraction_before']:.2%} -> "
              f"{doc['exceed_fraction_after']:.2%}")
        print(f"wrote {doc['out_path']}")
        return 0

    if args.cmd == "calibrate":
        from .iso import derive_offset, write_calibration
        if args.offset is None and args.spl is None:
            print("give --spl (derive from a meter reading) or --offset")
            return 1
        if args.offset is not None:
            off = args.offset
        else:
            from .features import load_features
            feats = sorted((Path(args.folder) / "analysis" / "features")
                           .glob("*.npz"))
            if not feats:
                print("no cached features - run 'ambiscape analyze' first "
                      "(or pass --offset directly)")
                return 1
            doc = derive_offset(load_features(feats), args.spl,
                                t0=args.t0, dur=args.dur)
            off = doc["dbfs_to_dbspl"]
            print(f"  recording LAeq {doc['laeq_dbfs']} dBFS over "
                  f"{doc['span_s'][0]:.0f}-{doc['span_s'][1]:.0f} s; "
                  f"meter said {args.spl} dB(A)")
        p = write_calibration(args.folder, off, method=args.method,
                              take=args.take)
        where = f"take {args.take}" if args.take else "session"
        print(f"  offset {off} dB ({where})")
        print(f"wrote {p} — analyze/iso now report calibrated dB SPL")
        return 0

    if args.cmd == "resynth":
        from .features import load_features
        from .io import open_session
        from .resynth import run_session as resynth_run
        sess = open_session(args.folder)
        analysis = Path(args.folder) / "analysis"
        feats = sorted((analysis / "features").glob("*.npz"))
        if not feats:
            print("no cached features - run 'ambiscape analyze' first")
            return 1
        F = load_features(feats)
        doc = resynth_run(sess, F, analysis, out_dir=args.out)
        print(f"  layers: {', '.join(doc['layers'])}")
        print(f"wrote {doc['out_path']} — open in a browser and press start")
        return 0

    if args.cmd == "loop":
        from .features import load_features
        from .io import open_session
        from .render import prototype_loop
        sess = open_session(args.folder)
        out = Path(args.out) if args.out else Path(args.folder) / "analysis"
        out.mkdir(parents=True, exist_ok=True)
        feats = sorted((out / "features").glob("*.npz"))
        if not feats:
            print("no cached features - run 'ambiscape analyze' first")
            return 1
        F = load_features(feats)
        doc = prototype_loop(sess, F, out, dur_s=args.dur,
                             xfade_s=args.xfade, take=args.take,
                             out_path=args.out_wav)
        print(f"  loop at {doc['clock']} ({doc['t0_in_take_s']} s into "
              f"{doc['take']}): {doc['loop_len_s']} s, seam "
              f"{doc['seam_db']} dB, scores {doc['scores']}")
        print(f"wrote {doc['out_path']}")
        return 0

    if args.cmd == "carillon":
        from .io import open_session
        from .carillon import run_session
        sess = open_session(args.folder)
        out = Path(args.out) if args.out else Path(args.folder) / "analysis"
        out.mkdir(parents=True, exist_ok=True)
        print(f"carillon MIR: {sess.name}")
        doc = run_session(sess, out, t0=args.t0, dur=args.dur,
                          fmin=args.fmin, n_octaves=args.octaves,
                          events=args.events)
        rng = doc.get("range")
        print(f"  {doc['n_bells_detected']} bells detected"
              + (f", {rng['low']}–{rng['high']} ({rng['semitones']} semitones)"
                 if rng else "")
              + f"; pitch centre {', '.join(doc['top_pitch_classes'])}")
        print("  " + "  ".join(f"{b['note']}({b['freq_hz']:.0f})"
                               for b in doc["bells"]))
        print(f"wrote {out/'carillon.png'} and {out/'carillon.json'}"
              + (f" ({doc['n_events']} strike events)"
                 if "n_events" in doc else ""))
        return 0

    if args.cmd == "escapement":
        from .io import open_session
        from .escapement import run_session
        sess = open_session(args.folder)
        out = Path(args.out) if args.out else Path(args.folder) / "analysis"
        out.mkdir(parents=True, exist_ok=True)
        print(f"escapement: {sess.name}")
        doc = run_session(sess, out, t0=args.t0, dur=args.dur,
                          band=tuple(args.band), k=args.k,
                          min_rate=args.min_rate, max_rate=args.max_rate)
        print(f"  beat {doc['beat_period_s']} s ({doc['rate_bph']} beats/h), "
              f"{doc['n_ticks']} ticks, coverage {doc['coverage']}")
        if doc.get("n_valid_iois"):
            print(f"  jitter {doc['fast_sd_ms']} ms, wander "
                  f"{doc['slow_sd_ms']} ms, beat error "
                  f"{doc['beat_error_ms']} ms, drift "
                  f"{doc['rate_drift_ppm']} ppm")
        print(f"wrote {out/'escapement.png'} and {out/'escapement.json'}")
        return 0

    if args.cmd == "vision":
        from . import vision
        src = Path(args.source)
        out = Path(args.out) if args.out else (
            (src if src.is_dir() else src.parent) / "analysis")
        summary = vision.run_video(args.source, out, fps=args.fps,
                                   merge=args.merge)
        print(f"  {summary.get('n_frames', 0)} frames; "
              f"brightness {summary.get('vis_brightness_median')}, "
              f"motion {summary.get('vis_motion_mean')}")
        if args.merge:
            print(f"  merged vis_ keys into {args.merge}")
        print(f"wrote {out/'vision.json'} and {out/'vision.png'}")
        return 0

    if args.cmd == "entrain":
        from .io import open_session
        from .entrain import analyze_entrainment
        sess = open_session(args.folder)
        out = Path(args.out) if args.out else Path(args.folder) / "analysis"
        if not (out / "features").exists():
            print(f"no cached features in {out} — run 'ambiscape analyze' first")
            return 1
        doc = analyze_entrainment(sess, args.motion, out_dir=out,
                                  n_surrogates=args.surrogates)
        tc = doc["temporal"]
        print(f"  {doc['overlap_s']} s joined at {doc['motion_fs_hz']} Hz "
              f"motion rate")
        print(f"  level x QoM: r {tc['r']} (p {tc['p']})")
        dc = doc["directional"]
        if dc and dc.get("rho") is not None:
            print(f"  azimuth x sway: rho {dc['rho']} (p {dc['p']}, "
                  f"n {dc['n']})")
        best = doc["summary"]["ent_plv_max"]
        if best is not None:
            b = max(doc["plv"], key=lambda x: x["plv"])
            print(f"  PLV max {b['plv']} in {b['band_hz'][0]:g}-"
                  f"{b['band_hz'][1]:g} Hz (p {b['p']})")
        print(f"wrote {out/'entrain.png'} and {out/'entrain.json'}")
        return 0

    if args.cmd in ("spatial", "schedule", "timbre"):
        from .io import open_session
        sess = open_session(args.folder)
        out = Path(args.out) if args.out else Path(args.folder) / "analysis"
        if not (out / "features").exists():
            print(f"no cached features in {out} — run 'ambiscape analyze' first")
            return 1
        mod = {"spatial": "spatial", "schedule": "schedule",
               "timbre": "timbre"}[args.cmd]
        import importlib
        doc = importlib.import_module(f".{mod}", "ambiscape") \
            .run_session(sess, out)
        if args.cmd == "spatial":
            print(f"  azimuth R median {doc['azimuth_R_median']}, "
                  f"{len(doc['passbys'])} pass-by event(s)")
        elif args.cmd == "schedule":
            for m in doc["events"][:3]:
                print(f"  period {m['period_s']:.0f}s: R={m['R']} "
                      f"phase {m['phase_s']}s over {m['n_cycles']} cycle(s)")
        else:
            print(f"  {doc['n_events_fingerprinted']} events -> "
                  f"{doc['n_classes']} timbre class(es), "
                  f"{doc['n_unclustered']} unclustered")
        print(f"wrote {out}/{args.cmd}.json")
        return 0

    if args.cmd in ("modspec", "tonality"):
        from .io import open_session
        sess = open_session(args.folder)
        out = Path(args.out) if args.out else Path(args.folder) / "analysis"
        if not (out / "features").exists():
            print(f"no cached features in {out} — run 'ambiscape analyze' first")
            return 1
        if args.cmd == "modspec":
            from .modulation import run_session
            prof = run_session(sess, out)
            for scale, st in prof["scales"].items():
                print(f"  {scale}: peak {st['peak_freq_hz']} Hz "
                      f"(period {st['peak_period_s']} s, "
                      f"+{st['peak_prominence_db']} dB), "
                      f"depth {st['modulation_depth']}")
            print(f"wrote {out/'modulation_profile.png'} and "
                  f"{out/'modulation.json'}")
        else:
            from .tonality import run_session
            doc = run_session(sess, out)
            print(f"  {len(doc['tracks'])} tonal tracks; tonalness median "
                  f"{doc['tonalness_median']}, inharmonicity median "
                  f"{doc['inharmonicity_median']}, top pitch classes "
                  f"{', '.join(doc['top_pitch_classes'])}")
            print(f"wrote {out/'tonality.png'} and {out/'tonality.json'}")
        return 0

    if args.cmd == "walk":
        from . import features as feats
        out = Path(args.out) if args.out else Path(args.folder) / "analysis"
        if not (out / "features").exists():
            print(f"no cached features in {out} — run 'ambiscape analyze' first")
            return 1
        F = feats.load_features(sorted((out / "features").glob("*.npz")))
        from .walk import analyze_walk, write_walk
        track, epoch0 = None, 0.0
        if args.gps:
            import datetime as _dt
            from .geo import load_gpx
            from .io import open_session
            track = load_gpx(args.gps)
            day0 = open_session(args.folder).day0
            midnight = _dt.datetime.combine(day0, _dt.time()).astimezone()
            epoch0 = midnight.timestamp() + args.gps_offset
        r = write_walk(F, args.folder, out, track=track, epoch0=epoch0)
        for i, z in enumerate(r["zones"], 1):
            print(f"  zone {i}: {z['t0']:.0f}-{z['t1']:.0f}s "
                  f"Leq {z['leq_dbfs']} dBFS, {z['regime']}, "
                  f"{z['steps_per_min'] or '-'} steps/min")
        print(f"wrote {out}/walk.md, walk_zones.tsv and route_profile.png")
        return 0

    if args.cmd == "anthropophony":
        args.cmd = "anthrophony"          # the pre-0.22.0 spelling
    if args.cmd in ("mechanical", "anthrophony", "geophony"):
        from . import features as feats
        from .io import open_session
        sess = open_session(args.folder)
        out = Path(args.out) if args.out else Path(args.folder) / "analysis"
        if not (out / "features").exists():
            print(f"no cached features in {out} — run 'ambiscape analyze' first")
            return 1
        F = feats.load_features(sorted((out / "features").glob("*.npz")))
        from . import anthrophony, geophony, mechanical
        mod = {"mechanical": mechanical, "anthrophony": anthrophony,
               "geophony": geophony}[args.cmd]
        summ = getattr(mod, f"summarize_{args.cmd}")(F)
        (out / f"{args.cmd}.json").write_text(json.dumps(summ, indent=2))
        for k, v in summ.items():
            print(f"  {k}: {v}")
        print(f"wrote {out}/{args.cmd}.json")
        return 0

    if args.cmd == "sweep":
        from .impulse import write_sweep
        r = write_sweep(args.out, duration=args.duration, f0=args.f0,
                        f1=args.f1, fs=args.fs, amplitude=args.amplitude)
        print(f"  {args.duration:g} s exponential sweep, "
              f"{args.f0:g}-{args.f1:g} Hz @ {args.fs} Hz, peak "
              f"{20*np.log10(args.amplitude):.1f} dBFS")
        print(f"wrote {r['sweep']}, {r['inverse']} and {r['params']}\n"
              f"  play {Path(args.out).name} in the room, record it, then: "
              f"ambiscape impulse <recording.wav> --params {r['params']}")
        return 0

    if args.cmd == "releases":
        import soundfile as sf
        from .analysis import decay_from_releases
        x, fs = sf.read(args.recording, dtype="float32", always_2d=True)
        out = decay_from_releases(x.mean(1), fs, min_drop_db=args.min_drop)
        print(f"  {out['n_releases']} releases with a free decay")
        for key, b in out["bands"].items():
            if b["n"]:
                lo, hi = b["T60_ci90"]
                print(f"  {key} Hz: T60 {b['T60_median']:.2f} s "
                      f"(90% interval {lo:.2f}-{hi:.2f}, n {b['n']}), "
                      f"shortest tenth {b['T60_p10']:.2f} s")
            else:
                why = ", ".join(f"{k} {v}" for k, v in out["refused"][key].items() if v)
                print(f"  {key} Hz: no estimate ({why or 'no releases'})")
        if args.json:
            Path(args.json).write_text(json.dumps(out, indent=1, default=float))
            print(f"wrote {args.json}")
        return 0

    if args.cmd == "impulse":
        from .impulse import IACC_SIGN_FLOOR, measure
        doc = measure(args.recording, inverse=args.inverse,
                      params=args.params, out_path=args.out,
                      pre_ms=args.pre_ms, dur=args.dur)
        print(f"  direct sound at {doc['direct_in_recording_s']} s; IR "
              f"{doc['ir_s']} s, {doc['channels']} ch @ {doc['fs']} Hz")
        for c, b in doc["bands"].items():
            extra = "".join(f", {k} {b[k]}" for k in ("T30", "T20")
                            if k in b)
            print(f"  {c} Hz: T60 {b.get('T60')} s{extra}, "
                  f"EDT {b.get('EDT')}, C50 {b.get('C50')} dB, "
                  f"C80 {b.get('C80')} dB, D50 {b.get('D50')}")
        if doc.get("sti") is not None:
            print(f"  STI {doc['sti']} (indirect method, male weights; "
                  f"noise-free assumption — reverberation only)")
        if doc.get("iacc_early") is not None:
            print(f"  IACC(early, 0-80 ms) {doc['iacc_early']} broadband")
        if doc.get("iacc_e3") is not None:
            print(f"  IACC_E3 {doc['iacc_e3']} (mean of the 500/1k/2k "
                  f"octave bands — compare hall literature against this, "
                  f"not the broadband value)")
            print("    " + ", ".join(f"{c} Hz {v}"
                                     for c, v in doc["iacc"].items()))
            # Only worth saying when the correlation is strong enough for
            # its sign to mean anything: the sign of a near-zero peak is
            # noise, and decorrelated ears would otherwise read as
            # "anti-phase" on every band.
            neg = [c for c, v in doc.get("iacc_signed", {}).items()
                   if v <= -IACC_SIGN_FLOOR]
            if neg:
                print(f"    anti-phase at the ears in {', '.join(neg)} Hz "
                      f"— the modulus hides this")
        out_dir = Path(doc["ir_path"]).parent
        print(f"wrote {doc['ir_path']} and {out_dir/'impulse.json'}")
        return 0

    if args.cmd == "auralize":
        import soundfile as sf
        from .impulse import auralize
        dry, fs = sf.read(args.dry, dtype="float64", always_2d=True)
        ir, fs_ir = sf.read(args.ir, dtype="float64", always_2d=True)
        wet, gain_db = auralize(
            dry, fs, ir, fs_ir,
            normalize=None if args.no_normalize else "match")
        out = Path(args.out) if args.out else \
            Path(args.dry).with_name(Path(args.dry).stem + "_wet.wav")
        sf.write(str(out), wet.astype(np.float32), fs, subtype="FLOAT")
        print(f"  {wet.shape[1]} ch, {len(wet)/fs:.2f} s"
              + (f" (IR resampled {fs_ir} -> {fs} Hz)" if fs_ir != fs
                 else "")
              + f", make-up gain {gain_db} dB")
        print(f"wrote {out}")
        return 0

    if args.cmd == "taxonomy":
        from .taxonomy import render
        if args.activities and not Path(args.activities).exists():
            print(f"note: activities file {args.activities} not found; "
                  "rendering without the overlay")
        paths = render(args.folder, out_dir=args.out,
                       activities=args.activities, layout=args.layout,
                       object_window=args.object_window)
        for p in paths:
            print(f"wrote {p}")
        return 0

    if args.cmd == "objects":
        import csv as _csv
        from .objects import profile_clips
        rows = profile_clips(args.folder, verbose=True)
        if not rows:
            print("no readable clips found")
            return 1
        out = Path(args.out or Path(args.folder) / "objects.csv")
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(out, "w", newline="") as fh:
            w = _csv.DictWriter(fh, fieldnames=keys, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        few = sum(1 for r in rows if (r.get("n_frames") or 0) < 5)
        print(f"wrote {out} ({len(rows)} clips)")
        if few:
            print(f"  note: {few} clip(s) gave under five spectrogram rows; "
                  f"their spectral fields are indicative only")
        return 0

    from .io import open_session
    sess = open_session(args.folder)

    if args.cmd == "probe":
        print(f"session {sess.name}: {len(sess.takes)} take(s), "
              f"{sess.duration/60:.1f} min total")
        for tk in sess.takes:
            print(f"  {tk.path.name}: {tk.date} {tk.clock}, "
                  f"{tk.duration/60:.1f} min, {tk.channels}ch @{tk.samplerate}")
        return 0

    from . import features, figures, report
    out = Path(args.out) if args.out else sess.folder / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    print(f"analyzing {sess.name} ({sess.duration/60:.1f} min)")
    paths = features.extract_session(sess, out / "features")
    F = features.load_features(paths)
    from .resolve import full_summary
    summary = full_summary(F)                    # same descriptor set as scenes/capture
    summary["date"] = sess.takes[0].date         # for longitudinal analysis
    from .iso import load_calibration, apply_calibration
    cal = load_calibration(sess.folder)
    if cal and "dbfs_to_dbspl" in cal:
        summary = apply_calibration(summary, cal)
    figures.overview(F, out / "overview.png", title=sess.name, clock=sess.clock)
    figures.ltas_percentiles(F, out / "ltas_percentiles.png", title=sess.name)
    if np.isfinite(np.asarray(F["az"], float)).any():   # skip for mono
        figures.directogram(F, out / "directogram.png", title=sess.name)
    states_doc = None
    if not args.no_resolve:
        from . import resolve as rmod
        st = rmod.auto_states(F)
        if st:
            res = rmod.resolve(F, st)
            states_doc = {"states": {k: {"intervals_s": st[k], **v}
                                     for k, v in res.items()}}
            (out / "states.json").write_text(json.dumps(states_doc, indent=2))
            print(f"  resolved {len(res)} states -> {out/'states.json'}")
    report.write_readme(sess, summary, out, notes=args.notes,
                        states=states_doc)
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"wrote {out} and {sess.folder/'README.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
