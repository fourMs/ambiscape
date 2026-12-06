# Cross-session comparison

The catalogue shows *how places differ*. `compare` shows *how one place
differed between visits*, by laying two or more analysed sessions of one
room onto a common clock, so machines, weather, parties and silences read
against each other. It works entirely from the cached 1 Hz features and the
`summary.json` / `states.json` of a prior `analyze` run, and no audio is reopened.
For several recorders running *simultaneously* in different rooms of one
building, [`network`](network.md) reads the sessions as a coupling graph.

```bash
ambiscape compare 2026-07-15-loft 2026-07-19-loft-night 2026-07-19-loft-day \
    --lines 146,258,650,820 --band 2000:8000 --hours 27:34
#   ... LAeq per session, tonal-line prominence per session ...
#   wrote .../comparisons/<names>/compare.json and 4 figure(s)
```

## What it produces

Always:

- **Clock-aligned LAeq timelines**: per-minute level on a shared hour-of-day
  axis. Sessions whose spans bridge (a night flowing into the next morning)
  share a row and line up end to end, and separate visits get their own rows. The
  `--state` intervals are shaded.
- **Per-state LTAS overlay**: median band spectra split by each session's
  detected states, so a machine's broadband signature (or its absence) is
  visible at a glance.
- **Azimuth roses**: foreground energy by azimuth, one panel per session.
  Mic frames usually differ between visits, so compare *shapes*, not bearings.
- **Descriptor tables**: pooled and state-resolved, in `compare.json`.

Optional:

- `--lines A,B,C`: tonal-line prominence per session, meaning how far each named
  frequency (a machine fingerprint) stands out of the per-minute minimum
  spectrum. A machine that ran keeps several dB; one that never ran, ≲ 1 dB.
- `--band F0:F1 [--hours H0:H1]`: a band timeline on the clock axis (2–8
  kHz for a dawn chorus or rain hiss, 100–300 Hz for party bass), optionally
  restricted to a clock window (hours > 24 = day 2).

![Azimuth roses from `ambiscape compare` for two visits to one room: the morning's foreground energy comes from the direction of the two bells, the evening's from the voices on the other side (documentation demo data).](../img/compare_roses.png)

## Programmatic helpers

`ambiscape.compare` also exposes the pieces directly:
`load_comparison`, `laeq_timeline`, `clock_rows`, `ltas_by_state`,
`line_prominence`, `band_level`, `floor_difference` (a near-floor source
detector, for a quiet fan's band shelf that never reaches a level step), and
`duty_cycle` (period, duty and regularity of a cycling source such as a
fridge, and its *absence* from a new mic position). See the API reference.

## Cross-node day figures (uncalibrated multi-room deployments)

For several *uncalibrated* recorders covering the same day of one building
(the SINS deployment style), `xnode_day_matrix`, `xnode_floor`,
`xnode_gain_offsets`, `xnode_loudest` and `xnode_figure` build a day heatmap
plus a loudest-room strip from per-node full-day 1 Hz level arrays:

- **Heatmap**: clock-binned power means shown as *dB above each node's own
  day median*, since raw dB from uncalibrated devices are not
  comparable. Bins without data (a node not yet recording, a gap between
  takes) render as neutral grey, never as a colour of their own.
- **Loudest-room strip**: a bin is awarded to a node only when *both*
  rules hold, and stays empty otherwise:
    1. *Margin rule*: the node's *level* beats every other node's by more
       than `margin_db` (default 3 dB), after subtracting the per-node gain
       offsets in `gain_offsets_db`. Uncalibrated nodes differ by sensor
       gain, so a fractional-dB "win" says nothing about the sound. Without
       this rule, a quiet night renders as a solid row for whichever node
       has the hotter gain.
    2. *Floor rule*: the node's absolute level clears its own noise floor
       by at least `floor_clear_db` (default 3 dB). The floor comes from
       `xnode_floor`, a low percentile of the day's 1 Hz levels, raised by
       `adjust_db` when the session's analysis flagged `floor_suspect`. That
       flag means the recorded floor is recorder self-noise, so marginal
       excursions above it measure the recorder, not the room.

Both rules are restated in the figure's caption line.

Pass gain offsets whenever they are known. `xnode_gain_offsets` derives them
from the nodes' own floors: recorders in one building hear the same diffuse
field when the place is empty, so their measured floors should agree and the
spread between them reads as sensor gain. Measure those floors *without* the
`floor_suspect` adjustment, which is a deliberate handicap for the floor rule
and would otherwise charge a suspect node 3 dB of gain it does not have. The
estimate conflates gain with position, since a node in a quieter corner
also shows a lower floor. It assumes an empty building is diffuse enough
for position not to matter, which is worth testing in a given deployment.

The margin rule works on level, never on the heatmap's normalisation. A
node's level minus its *own* day median is
largest for the node whose day departs furthest from its own baseline, which
is the peakiest node and may be the quietest one in the building. Ranking on
it lets a quiet recorder with a sharp evening take every awarded bin from
louder neighbours (observed on a four-node domestic day, where one node took
110 of 113 awarded bins while having the lowest floor of the four).

Fast feature caches written by ambiscape ≤ 0.24.1 carry a few *unfilled*
125 ms frames past the last whole second of each take, stored as exactly
0 dBFS (full scale). Left in, they would read as a false click at every take
boundary and paint thin bright columns onto such heatmaps. `extract_take`
does not write those frames, and `load_features` drops them from old caches
on load, so descendants of the fast streams (this module, `network`, LAeq
timelines) are clean without re-analysis.
