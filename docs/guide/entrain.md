# Sound–motion entrainment

Does a body in the room move *with* the room's sound? `ambiscape entrain`
joins an analysed session with a body-motion accelerometer series on one
common clock and computes three entrainment measures, following the
crossmodal method of Guo, Riaz & Jensenius (CMMR 2025), which is the AMBIENT
project's sound–motion join.

```bash
ambiscape entrain <session-folder> --motion motion.csv   # needs a prior analyze run
```

`--surrogates N` sets the number of circular-shift surrogates per p-value
(default 200), and `-o` picks the output directory.

There is no audio pass: the sound side comes from the cached 125 ms fast
level and per-second azimuth. Writes `entrain.json` and `entrain.png`
(aligned level/QoM timelines, an azimuth-vs-sway rose, and PLV by
modulation band with the surrogate significance floor), and folds
`ent_`-prefixed descriptors into an existing `summary.json`. This is the same
multimodal join as the [vision module](vision.md), so the corpus catalogue
picks them up.

![Entrainment overview: aligned level and QoM timelines, azimuth-versus-sway rose, and per-band PLV with the surrogate floor.](../img/entrain.png)

`entrain.json` holds four blocks (`temporal`, `directional`, `plv`, and
`summary`) plus a `_method_note`. The `summary` block is what lands in
`summary.json`: `ent_overlap_min`, `ent_r_level_qom` and `ent_r_p`,
`ent_az_sway_rho` and `ent_az_sway_p`, and `ent_plv_max` with
`ent_plv_max_band_hz` and `ent_plv_max_p`.

## Motion input

A device-agnostic CSV/TSV: one timestamp column (ISO 8601 or plain
seconds) plus accelerometer x/y/z columns, in any consistent unit (g or
m/s²). Gravity is removed internally and the measures are scale-free, so
the unit never enters a result. Column names are matched loosely
(`acc_x`, `ax`, `X (g)` all work). ISO timestamps land on the session's
absolute clock. Both devices are assumed set to the same local time, and
`calibration.json` clock offsets correct a drifting recorder. A plain
seconds column that does not overlap the audio span is taken as relative
and aligned to the start of the audio.

Quantity of motion (QoM) is jerk magnitude after gravity removal (a
0.25 Hz low-pass), per Riaz's micromotion method, and the horizontal
plane is defined by the gravity estimate itself, so the sensor can sit at
any orientation on the body.

## The three measures

- **Temporal correlation** (`temporal_correlation`): Pearson r between
  the 125 ms fast level (dB) and log-QoM. Significance comes from
  *circular time-shift* surrogates. Naive shuffling would
  destroy the autocorrelation both series have and overstate
  significance.
- **Directional correlation** (`directional_correlation`): the
  Jammalamadaka–SenGupta circular correlation between the audio's azimuth
  and the direction of horizontal micromotion (the per-frame principal
  axis, an axial quantity, angle-doubled before correlating). It is
  rotation-invariant, so the mic frame and the sensor frame need no
  alignment. The *sign* of rho depends on frame handedness, so judge
  coupling by |rho| and p. Only frames above median energy in both
  streams enter the statistic. Requires directional audio (ambisonic, or
  stereo's lateral cue) and is skipped for mono.
- **Phase-locking value** (`plv`): per modulation band from 0.1 to 4 Hz,
  the Hilbert-phase locking between the audio's envelope modulation and
  the motion oscillation, each band with its own surrogate p-value and
  null 95th percentile. The surrogate logic has one consequence: a
  *strictly* periodic pair (a metronome and a metronomic swayer) is
  indistinguishable from its own time-shifted surrogates. PLV
  significance therefore speaks to locking onto *wandering* real-world modulation,
  which is the conservative behaviour.

!!! warning "Rotation invariance is not reflection invariance"
    Mirroring one of the two angle series flips the coefficient's sign and
    leaves its magnitude exactly unchanged, so judging by |rho| places the
    blind spot precisely where a handedness error lands. A recorder mounted
    upside down writes Y inverted and its horizontal bearing becomes its own
    mirror image. No offset recovers that, and neither does a search over
    rotations, because a reflection is not in the set being searched. Such a
    search returns a poor best fit and no complaint. Settle handedness
    from how the rig was mounted, and from whether the recorder already
    compensated for it.

!!! warning "Whose frame is the azimuth in?"
    A recorder travelling on the same body as the sensor is partly measuring
    that body's posture, and will correlate with its motion for reasons that
    have nothing to do with the soundscape. Settle that first with
    [`spatial.frame_reference_test`](spatial.md#which-frame-is-the-bearing-in).
    A directional correlation from a body-referenced rig is not a fact about
    the room.

!!! warning "A best-over-shifts figure is positive by construction"
    The circular shifts in this module are the null and never the answer.
    The best-fitting shift's statistic is easily quoted in their place,
    and that number rises with the number of shifts tried and with how smooth
    the two series are. On a year of daily recordings, the best of 72
    circular shifts scored *higher* on deliberately mismatched day pairs than
    on real ones (0.599 against 0.494), after three separate hypotheses
    about the apparatus had been tested and none of them was the problem. If
    a maximum over alignments must be reported, run the same search over
    pairs known not to belong together and quote the difference.

## In notebooks

```python
import ambiscape as asc
from ambiscape import entrain

sess = asc.open_session("2026-07-15-Haarlem-loft")
J = entrain.join(sess, "motion.csv")        # common-clock series dict
doc = entrain.analyze_entrainment(sess, "motion.csv")
doc["summary"]                              # ent_* rows for summary.json
```

`join` returns the aligned series themselves (`t`, `level_db`, `qom`,
`az_deg`, `sway_deg`, `sway_pow` at 8 Hz) for custom analyses beyond the
three standard measures.

## An action begins before its sound

A sound-producing action does not start when the sound does. An intention
becomes a signal in the nervous system, then activity in muscle and fibre,
then motion in the arm and the object, and only at the end does the air move.
A sound object therefore *embeds* an action, and the silence before the attack
is the part of the event a microphone cannot capture.

```python
r = analysis.onset_lead(motion_series, audio_energy, dt=1/25)
# {'lead_s': 0.72, 'first_onset_s': 0.44, 'second_onset_s': 1.16, 'leads': 'first'}
```

`lead_s` is the main output. The two onset times are returned for
inspection and are not reliable *times* at the default `rise` (see the third
design point below).

Measured on 180 clips of a corpus recorded with both video and audio, *motion
leads sound by a median 0.72 s, in 84 % of clips.* The remaining sixth is
real and not error. An object already moving when it is struck, or an
action performed out of frame, has no visible beginning to find.

The function rests on three design points.

*Same rule, both series.* Each onset is the first point passing a fixed
fraction of that series' *own* floor-to-peak range. A rule with an absolute
threshold would compare the units (pixels against acoustic energy) and not
the events.

*The default rise may find a different onset than intended.* By default an onset is
the first point passing a quarter of that series' floor-to-peak range. On
a recording of a person, that point is reached by the action's own handling
noises, such as an object picked up or a step, well before the sound the clip
is of. On the Sound Actions clips the default lands a median 1.78 s earlier than
hand-checked onsets and agrees within a quarter second on 17 % of them, where
`rise=0.75` lands +0.01 s and agrees on 77 %. The difference lies in which
sound counts as the onset.

*That evidence is about audio, and motion behaves the opposite way.* The same rule
goes to the motion series in `onset_lead`, and there a high fraction is late.
Checked against onsets marked by eye from video frames, `0.10` and `0.25` land
within a median 0.06 s of what a viewer calls the beginning, while `0.50` and
`0.75` are late on every clip checked, by a median 0.46 s and 0.66 s. Audio
carries a noise floor that a low fraction fires on, and motion has a still
lead-in that a high fraction sits through. Raise `rise` for an audio onset time
and leave it low for a motion one. Where a lead uses both, report it as a
difference between two differently defined onsets, without assuming the bias
cancels.

*It takes series, not files.* Motion is computed elsewhere, and this function
is the seam between toolboxes, not a video function hidden in an audio one.
This makes audio–video analysis more than two analyses side by side, since the
lead belongs to the *action* and neither data type carries it alone.
