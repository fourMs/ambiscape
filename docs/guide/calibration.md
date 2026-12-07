# Recorder floor, calibration and ISO indicators

A level read from a recording is in dBFS and includes the recorder's own
noise. Separating the source from the recorder and tying dBFS to dB SPL
both come before any comparison of levels, and the ISO 12913-3
psychoacoustic indicators need the calibration for absolute values.

## Measuring the source, not the source plus the recorder

Every level a recorder reports is `P = S + N`, what the room did plus what
the machine contributed. Nothing in the number says which is which, and
reading `P` as `S` is the most common source of error in this kind of
analysis. It has produced a "loudest room" rule that ranked floor depth,
a speech comparison that ranked microphone sensitivity, a dead-channel verdict
on a quiet bedroom, and a daily rhythm that turned out to be a converter
warming up.

```python
from ambiscape import analysis

sig_db, floor_db, measurable = analysis.floor_corrected_level(fast_dba, dt=0.125)
summary = analysis.summarize_floor_corrected(sig_db, measurable)
# {'level_db': -37.8, 'coverage': 0.32, 'n_measurable': 137_216, 'reason': ''}
```

The method has three parts:

1. **Track the floor over time** (`track_noise_floor`). One figure per session
   cannot be right when the floor moves. A floor-dominated node in the SINS corpus
   swings 10.7 dB between night and midday as its electronics warm, which is
   larger than most differences such a figure is used to interpret. Minimum
   statistics after Martin (2001): the running minimum of power over a window
   long enough to contain a real gap, lifted by a bias compensation because
   the minimum of a fluctuating estimate sits below the mean of what it
   estimates.
2. **Subtract in power.** Noise adds as energy, so subtracting decibels is a
   category error.
3. **Censor and count; never clamp.** A frame that does not clear the floor
   carries no information about the source, so it comes back as `nan` and
   `measurable=False`. `coverage` travels with every level, and no level is
   returned below 10 %.

!!! danger "Clamping is worse than doing nothing"

    Setting sub-floor frames to zero and averaging what is left loses
    precision and also converts a bias in level into a bias in
    **sampling**. The frames that survive censoring are the loud ones, so a
    quiet span reports as loud. Measured on a real living-room node, dropping
    sub-floor hours and averaging the survivors made its *midday quieter than
    its night*, which is impossible for an occupied room. The mistake is
    invisible in the output, and only the coverage figure exposes it.

!!! danger "A fridge is not noise: run `steady_sources` first"

    Minimum statistics looks for the quietest moment in each window, so
    anything steady for longer than the window is absorbed into the floor and
    subtracted away. For a ventilation plant, a fridge or a circulation pump
    this is wrong, since they are steady for minutes at a time and are
    usually the thing being studied.

    Unlike the recorder, *they turn off*. Self-noise does not, and
    `steady_sources` uses that difference:

    ```python
    analysis.steady_sources(fast_dba, dt=0.125, short_s=120.0, long_s=7200.0)
    # {'self_noise_db': -62.1, 'steady_excess_db': 6.3, 'machine_duty': 0.07,
    #  'machine_detected': True, 'steady_source_unresolved': False}
    ```

    The floor is tracked twice, over minutes and over hours. The short window
    absorbs a running machine. The long one does not, because the machine's
    off-phase falls inside it. The difference is the machinery, and `machine_duty`
    says how much of the time it runs. Set `long_s` longer than the machine's full
    cycle. A domestic fridge turns over in roughly three quarters of an hour,
    so two hours is a safe default.

    **When it cannot help.** A plant that runs continuously for longer than
    `long_s` is indistinguishable from self-noise by level alone. In that case
    `steady_source_unresolved` flags that a constant source cannot be ruled out
    and is inside `self_noise_db`. Too short a `long_s` fails quietly.
    `machine_duty` is understated first, a fridge running 60 % of the time
    reported at 17 %, and only then does the floor climb towards the machine.
    If the duty looks implausibly low for an audible machine, lengthen the
    window before believing the floor.

*What coverage is for.* A level computed over 4 % of a session and one
computed over 96 % are different kinds of statement, and the level alone
cannot tell them apart. In the corpus this came from, a node reading a
plausible 6.6 dB below the living room cleared its own floor on 5 % of frames.
The raw number invited a comparison the data could not support. Per hour,
coverage also shows *when* a node can be measured at all. A live living room
runs 85–90 % through the evening, while a floor-dominated node never exceeds
18 % at any hour of the day.

## Calibration

`calibration.json` in the session folder defines the offset `O` such that a
signal at −X dBFS corresponds to (O − X) dB SPL:

```json
{"dbfs_to_dbspl": 94.0, "method": "SPL meter vs running HVAC"}
```

With it, `analyze` adds `leq_db_spl`, `laeq_db_spl`, `L10/L50/L90_db_spl`
to the summary (ISO 1996-comparable), and the ISO indicators below run in
true pascals.

### Deriving the offset in the field (`ambiscape calibrate`)

The offset is rarely known, but any SPL meter (or a phone SPL app held
next to the microphone) gives a reading to anchor to later:

```bash
ambiscape calibrate SESSION/ --spl 62.5 --t0 0 --dur 60 \
    --method "Phone SPL app on the bench, LAeq over the first minute"
ambiscape calibrate SESSION/ --offset 94.0 \
    --method "1 kHz calibrator, 94 dB"          # skip derivation
```

The first form computes the recording's own LAeq (dBFS) over the stated
span from the cached features and stores `meter reading − recording LAeq`
as the offset. Note the reading and the time window in the field notes
and run the command at any later time. Existing keys in `calibration.json` (clock
corrections etc.) are preserved.

Multi-device sessions (a Zoom and a phone running side by side) need
different offsets per device: pass `--take <filename>` to store the
offset in a per-take map, which the ISO indicators resolve per segment:

```json
{"dbfs_to_dbspl": 83.2,
 "dbfs_to_dbspl_takes": {"260728_100056-station.m4a": 77.0}}
```

At every session, note one SPL-app LAeq reading and the time it was taken.
It takes ten seconds and turns an uncalibrated dBFS table into dB SPL,
retroactively.

The same file may carry a clock correction:

```json
{"clock_offset_s": 665.0,
 "method": "ringing of the town bells ends 21:30:00 sharp"}
```

`clock_offset_s` seconds are added to every take's start time when the
session is opened (positive = the recorder clock was slow), so figures,
annotations, and reports all agree on corrected wall-clock time. Recorder
clocks drift, so calibrate them against any event of known time, such as a
scheduled bell, a radio time signal, or a phone alarm captured on the
recording. Both keys are optional and independent.

## ISO 12913-3 indicators (`ambiscape iso`)

Computes, per ear, on each representative segment (`--dur` seconds each,
default 30; `--offset` overrides the calibration offset):

- **N5, N50**: ISO 532-1 time-varying loudness percentiles (sone),
- **sharpness**: DIN 45692 (acum),
- **roughness**: Daniel & Weber (asper),
- **fluctuation strength** (vacil, approximate),

the first three via [MoSQITo](https://github.com/Eomys/MoSQITo), whose
loudness implementation follows the 1 kHz / 60 dB ≙ 4 sone reference.
Fluctuation strength is computed locally. Results are written
to `analysis/iso_indicators.json`, one block per segment with per-ear
values, the `binaural_method` used, and a `calibrated` flag.
Ear signals come from ambiviz's HRIR
binauralizer when installed, else a documented ±90° cardioid-pair fallback
(no pinna cues). Uncalibrated sessions run with an assumed offset and are
flagged. Segment-to-segment ratios stay meaningful, while absolute sones do
not.

!!! note "Cost"
    MoSQITo runs ~5× slower than realtime. Defaults are 30 s per segment
    with roughness on a central 10 s slice (roughness is a texture measure
    and stabilises within seconds).

The toolbox does not claim full 12913-2 conformance, since that also
implies a calibrated Class-1 chain, which consumer recorders are not. The
claim is *"ISO 12913-informed collection and 12913-3-style
indicators"* with the protocol documented. The questionnaire half of
12913-2 (Method A responses projected onto the 12913-3 circumplex) is
covered by the [perceptual survey](survey.md) module. Two related rating
families live on the [ratings & global indices](indices.md) page:
NR/NC/RC room criteria (`iso.room_criteria`) and DIN 45681-style
prominent tones (`ambiscape tones`, `iso.prominent_tones`).

### Fluctuation strength (approximation)

MoSQITo (≤ 1.2.x) offers no fluctuation strength, and no standard exists
for it, so `iso.fluctuation_strength` implements the Fastl & Zwicker
envelope-modulation model in spirit: per Zwicker critical band, the
< 32 Hz envelope level depth ΔL is weighted by the band-pass
modulation-frequency weighting that peaks at *4 Hz* (the slow wobble
sitting between level drift and roughness) and by the coherence of the
dominant modulation, then summed over Bark bands and scaled so the classic
reference (a 1 kHz tone, 100 % AM at 4 Hz) reads *1 vacil*. Treat
absolute values as indicative and same-pipeline comparisons as the
meaningful output, since masking-based depth and level dependence are
simplified. It is pure numpy/scipy (no `[iso]` extra needed on its own)
and also feeds the always-available `fluctuation_index` in the `analyze`
summary, computed from the cached 20 ms broadband envelope without an
audio pass.
