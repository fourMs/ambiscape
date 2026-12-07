# Environmental rhythm (modulation profile)

A soundscape is rhythmic on very different time scales at once: bell strikes
and footsteps beat at a few hertz, traffic waves and surf breathe over tens
of seconds, and machines and human activity switch on a duty cycle of
minutes to hours. `ambiscape modspec` measures all three from the cached
envelopes, with no second pass over audio, as a modulation profile: a
log-frequency modulation spectrum per scale, plus a rhythm spectrogram of
the whole session.

![Envelope modulation spectra by scale (micro/meso/macro) of the two-minute demo scene; the rhythm spectrogram needs a 10-minute window and is left out (documentation demo data).](../img/modulation_profile.png)

```bash
ambiscape modspec <session-folder>   # needs a prior analyze run
```

Writes `modulation.json` (per-scale dominant modulation frequency, period,
prominence and band modulation depth, plus the raw spectra) and
`modulation_profile.png` (the spectra by scale over a 10-minute-window
rhythm spectrogram, in dB relative to each window's median). A session
shorter than one window gets the spectra alone, with a line saying why the
spectrogram is missing.

## The three scales

- **micro** (0.5–20 Hz) from the 20 ms broadband envelope: strike
  patterns, footstep cadence, flutter. This needs the high-rate `env_hi`
  cache (extractor ≥ 0.2). On older caches micro falls back to the fast
  level and tops out at 4 Hz (flagged as `micro_limited` in the JSON).
- **meso** (0.01–0.5 Hz) from the 125 ms fast level: traffic waves, surf,
  wind gusts, conversational turn-taking.
- **macro** (below 0.01 Hz, floor set by session length) from the 1 s RMS:
  ventilation and appliance duty cycles, diel activity.

Each scale comes from a different cached envelope, since no single
envelope rate resolves both a footstep and a fridge that runs for eight
minutes in every thirty-six.

## One spectrum, one normalisation

All three scales are computed identically: the source stream is converted
to a linear-power envelope, normalised to unit mean, and its Welch power
spectral density taken (Welch bins averaged into a log-frequency grid).
The three curves therefore share one axis (PSD in dB re 1/Hz of the
unit-mean power envelope) and are directly comparable in level, with no
per-band offsets. Each scale is also computed half a decade past
its nominal band edges, so adjacent scales overlap. In the figure the
overlap is drawn faint and the nominal band solid, and the curves joining
where they meet show that the shared normalisation holds
(on the SINS reference sessions, adjacent scales agree to within a couple
of dB in the overlaps). The reported statistics are taken within
the nominal band only.

Each scale reports `peak_freq_hz`, `peak_period_s`, `peak_prominence_db`
(peak over the band median) and `modulation_depth` (band-integrated
modulation power of the unit-mean envelope). A sharp, prominent peak means
periodic structure, and a flat spectrum means the level wanders.

## In Python

```python
from ambiscape import modulation

prof = modulation.profile(F)          # F = load_features(...)
prof["scales"]["meso"]
# {'peak_freq_hz': 0.033, 'peak_period_s': 30.0,
#  'peak_prominence_db': 7.4, 'modulation_depth': 0.21}
```

`modulation.modulation_spectrogram(env, dt)` returns the windowed version
directly, as `(t_centers, mod_freqs, S)`, for building the rhythm
spectrogram from a custom envelope.

## The rhythm is the signal

The modulation profile reads rhythm within a session. Over hours and days
the same reading separates a source from the
[recorder's floor](calibration.md#measuring-the-source-not-the-source-plus-the-recorder),
by asking what here ever changes. A recorder's own hiss is stationary. Everything else
in a room turns over eventually: a fridge in tens of minutes, a ventilation
plant in hours, a household in a day, a heating system across a season.
Whether something is signal or noise is therefore a question about *periodicity
across timescales*, and the period that answers it also names the source.

```python
analysis.dominant_cycles(level_db, dt=10.0, min_period_s=120, max_period_s=4*3600)
# [{'period_s': 3720.0, 'strength': 0.42, 'band': 'cyclic'}]
```

Periods are placed on the band ladder of `ambiscape.timescales`, which
reaches past a day so that a fridge cycle and a season fall in different
bands:

| band | span | what lives there |
|---|---|---|
| `meso` | 0.5–5 s | the sound object |
| `macro` | 5 s–10 min | an activity, a passage |
| `cyclic` | 10 min–6 h | machinery, a meal, a rehearsal |
| `circadian` | 6 h–3 days | the household's day |
| `seasonal` | 3 days–1 year | heating, weather, term time |
| `archival` | > 1 year | the building's life |

On a domestic sensor network this separates the rooms from the recording devices
without any calibration. On a given day the living room and the kitchen
independently show a 62-minute cycle, while the floor-dominated nodes are
stationary at every scale. *A node with no rhythm has nothing in it but its
own electronics.*

Check persistence before generalising. That 62-minute cycle held for
the day it was measured on and not for the week. Across six 24-hour windows
only one carried it, and six-hour windows returned periods scattered from 30
to 60 minutes. Two nodes agreeing is strong evidence for *that day*. To
characterise a building, a machine rhythm has to be shown to be stable: look
in several windows and see whether the period holds.

!!! warning "Validated for machinery; provisional for anything daily"

    On real recordings `dominant_cycles` reliably finds machinery, such as two
    rooms of a domestic network agreeing on a 62-minute cycle. *At `circadian` and
    longer it is not yet trustworthy.* Over six days of real data it returned
    a 48-hour harmonic instead of the 24-hour fundamental, and a spurious
    two-hour peak on a floor-dominated node. Six days is only five repetitions of a
    daily cycle, and the estimate moves with how the series is smoothed.

    For anything circadian, prefer a direct test of how the quantity varies by
    hour of day, and treat a long period from this function as a hypothesis,
    not a finding.

!!! warning "The recorder has a rhythm too"

    Periodicity alone does not mean "this is the room". A converter warms and
    cools with the building, so a node that spends most of its week at its own
    floor still varies across the day, and the variation is the electronics.
    In the corpus behind this, such a node cleared its own floor
    in 8 % of night hours, 83 % of midday hours and 17 % of evening hours, the
    opposite phase to a household, which peaks in the evening. Five of the
    twelve nodes there behave this way, and all five are working microphones
    in quiet or isolated rooms. (That comes
    from the by-hour test, not from `dominant_cycles`. See the caution above.) A household
    also leaves faster marks, such as a kettle, a shower or a fridge, which
    `cycle_profile` reports as `has_sub_daily_cycle`. A diurnal rhythm with
    nothing underneath it comes from the recorder, not a home.

### Do the periods nest?

Metre needs periods in small whole-number ratios, so that one cycle fits a whole number of times
inside the next. `period_ratios` tests this for any set of periods. Every pair is matched to the
nearest ratio built from 2 and 3 (2, 3, 4, 6, 8, 9, 12, 16 and on, and 3/2, 4/3, 8/3 and 9/4
below 4), and called commensurate when it is within a tolerance of it.

```python
analysis.period_ratios([1440, 32400, 86400])
# pairs: 22.5 (nearest 24, off by 6.7 %), 60 (nearest 64, off by 6.7 %), 2.667 (8/3, exact)
# chance_per_pair: 0.28
```

Read `n_commensurate / n_pairs` against `chance_per_pair`, the share of random ratios that pass
the same test. Nestable ratios crowd together as they grow, so at the default 3 % tolerance
about a quarter of random pairs between 1 and 64 pass by luck.

!!! warning "Separate the sources before asking"

    Do not feed this from `dominant_cycles` alone. It keeps one period per band, and drops peaks
    near a low whole multiple of a shorter one as harmonics, so two machines in the same band
    reach it as one period, whatever their ratio. A single level series cannot tell one
    machine's harmonics from two machines in a whole-number ratio either. Take the periods from
    sources that are already separate: each machine's on/off cycle from `resolve`, a band-limited
    level, a direction, or a timetable.

### Anomaly is the complement of rhythm

An outlier detector run on a kitchen flags the fridge thirty times a day,
although what makes the fridge normal is that it repeats.

```python
analysis.cycle_residual(level_db, dt=10.0)
# {'period_s': 2700.0, 'residual_std_db': 0.41, 'anomalies': [...]}
```

The function finds the cycle, folds the series onto its phase to get what the
room usually does at that point in the cycle, and subtracts that. What survives
is what the room did *not* repeat. A spike has no period and cannot be folded
away, while a machine can. Rhythm and anomaly are two readings of one series,
and finding the first makes the second meaningful.

The function has three limits. It models one cycle, not several at once. A
*change* in the cycle, such as a fridge whose period drifts as it fails, appears
as residual, although it is usually the more interesting finding. And with
no cycle found it falls back to the plain series, where slow drift reads as
anomalous.
