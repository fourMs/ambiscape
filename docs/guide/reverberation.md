# Reverberation

A field recording says how long the room it was made in rings: the
reverberation time T60, the time a sound takes to fall by 60 dB. Three
functions read it from what a recording already holds: claps and other
impulses, the sharp onsets of any passage, and the releases of sustained
notes. Check the safeguards of each before quoting a reverberation time
from a recording.

## Reverberation from claps (`decay_time`)

Any sufficiently loud impulse, whether a deliberate calibration clap, a
balloon pop or an incidental bang, yields octave-band T60 estimates via
truncated Schroeder integration. Three safeguards protect the estimate
against failure modes common in field recordings:

1. **noise-floor truncation**: the decay fit runs from −5 dB down to
   `max(−35 dB, floor + 8 dB)`, so a high ambient floor cannot masquerade
   as long reverberation;
2. **re-attack truncation**: integration stops at the first point where the
   envelope rises ≥ 8 dB above its running minimum, since movement right
   after a clap otherwise contaminates the tail;
3. **unmeasured range**: T20 and T30 are withheld unless the decay was
   observed as far as −25 / −35 dB before the signal ends. A trimmed
   impulse response from an archive has no noise floor for safeguard 1 to
   find, so the fixed-range fits would otherwise extrapolate past the end
   of the file; T60 (adaptive range) and EDT still stand.

!!! warning "Camera audio can replace a recorder for T60 but not for the rest"

    Measured over a full year: a GoPro MAX and a Zoom H3-VR recording the
    same room and the same clap, 369 paired events, aligned by envelope
    cross-correlation and each window verified to contain a transient before
    it was measured. Reading the camera's *4-channel PCM ambisonic* track:

    | | camera − recorder | 95 % limits of agreement |
    |---|---|---|
    | **T60** | **+0.03 s** | −0.39 to +0.40 s |
    | EDT | **+0.31 s** | |
    | C50 | **−4.0 dB** | |

    Reverberation time survives the substitution in the median almost
    exactly. The early field does not: the camera reports a slower early
    decay and a room about 3.6 dB less clear than it is.

    **Read the limits as well as the median.** Those T60 limits span about
    0.8 s, against a median room of half a second. The camera is *unbiased and imprecise*: a distribution of T60
    computed from camera audio lands where the recorder's would, and any
    single measurement may be far out. Per event the camera falls within the
    ±20 % usually granted to a clap-derived estimate on 77 % of days. Use
    camera audio to populate a distribution, not to certify a room.

    **Read the right track**, which matters for precision more than accuracy. A GoPro MAX
    `.360` carries both a processed stereo AAC mix and a 4-channel PCM
    ambisonic stream, and `ffmpeg` returns the stereo one by default.
    On bias the two layers are near-identical (C50 −3.6 dB against −3.8 dB).
    They differ in spread, the stereo mix giving T60 limits of −0.59
    to +0.53 s against the ambisonic stream's −0.39 to +0.40. The small
    `.LRV` proxy carries *only* the stereo mix, so it cannot stand in for
    ambisonic work.

    Measure the stereo layer on its mid signal (L+R)/2 and the ambisonic
    layers on W, with windows centred on the clap transient. A single
    directional channel collects a different share of the direct sound,
    which is exactly what C50 measures.

    Cameras are often the recorder with
    full coverage, and consumer cameras do not document their processing, so
    treat any camera-derived clarity or early-decay figure as unusable and
    any camera-derived T60 as sound. *Do not mix the two sources in one
    distribution without checking*, and do not assume the result transfers
    to another camera model. It was measured on one, and the processing is
    undocumented and may change with firmware.

    The recorders here are unsynchronised (the
    measured offsets ran from −51 s to +14 s), so pairing by timestamp
    compares different events. Waveform correlation cannot verify a pair
    either, since the camera's coding changes the waveform of the same clap
    (peaks of 0.03–0.14 on every day tried). Align on the level envelope.

    **Verify the alignment on the signal, not on the correlation peak.** The
    envelope correlation reports a peak height relative to its own median,
    and that number can be large and wrong. Aligning the proxy `.LRV`
    in place of the `.360` agreed exactly with the full file on three days
    out of four. On the fourth it returned an offset 60 s out, with a peak
    standing 50× above median, well past any plausible threshold. The
    decisive check is to cut the window at the predicted position and test
    whether a transient is there at all. A real clap window shows 25–45 dB
    between the 20 ms after the onset and the 20 ms before it, and a
    mis-aligned one shows about zero. Gate on that, not on the correlation's
    self-report. (The proxy is 60× faster to read, but treat it as a hint
    to be confirmed against the full file.)

!!! warning "Trimmed IRs: regenerate anything measured before 0.28.1"

    `ir_metrics` prepends silence when the peak sits near the start of the
    buffer, so the estimator has samples before it. Until 0.28.1 the noise
    floor was then measured *on that silence*: a trimmed IR with a real
    45 dB floor reported 173 dB of dynamic range, which satisfies all the
    guards above and lets T20/T30 be fitted over noise without complaint.

    Since 0.28.1 the floor is read from the quietest part of the decay
    instead, and `dr_db` tracks the real signal-to-noise ratio. Numbers
    change for trimmed material only. An IR with genuine pre-roll was
    never affected.

Report T20/T30-style extrapolations only when they agree. Treat impact
sources as ±20 % (they ring structurally, which reads as extra decay,
especially below 250 Hz). A balloon pop at ≥ 2 m with 5 s of stillness
around it approaches ISO 3382-2 survey grade.

For a deliberate measurement, a swept sine buys far more dynamic range
than any clap and adds STI, IACC and auralisation, described in
[Impulse response & auralization](impulse.md).

## Reverberation without an impulse response (`decay_from_transients`)

Most recordings worth characterising were not made with a clap or a sweep: a concert heard
from a performer's head-worn microphone, a session in a hall, a soundwalk through a station. They
do contain hundreds of sharp onsets, and after each the sound decays as the room's until the next
sound arrives. `decay_from_transients` uses them.

```python
import ambiscape as asc
import soundfile as sf

x, fs = sf.read("concert.wav")
out = asc.decay_from_transients(x, fs)
out["T60_mid"], out["n_mid"]            # median over the 500–2000 Hz bands, and how many decays
out["T60_median"], out["T60_iqr"]       # per octave band
out["candidates"]                       # the transient times it used
```

`transient_candidates` picks the sharpest rises (10 ms level at least 12 dB above the median of
the preceding half second, at least 2 s apart, strongest first). Each gets a 2 s excerpt with
0.5 s of pre-roll and goes through `decay_time`, whose truncated-Schroeder fit stops at the next
re-attack and at the noise floor. The result is a distribution, and the interquartile range
is part of the answer. On a black-box theatre stage, 178 decays gave a mid-band median of 0.43 s
with an IQR of about 0.5 s. In a concert hall recorded during dense piano playing, the median rose
from 0.5 s to 1.0 s across three takes because the denser takes left fewer clean decays.

Read the number as *coarse*, prefer the sparse passages, and measure a sweep
(`ambiscape sweep`, `ambiscape impulse`) whenever the room can be entered with a loudspeaker.
The function returns empty lists and NaN, not an error, when no transient qualifies.

## Reverberation from note releases (`decay_from_releases`)

A wind or brass player, or a singer, excites a room the way the ISO 3382 interrupted-noise
method does: a sustained sound that stops. When the player stops the air, the room decays on
its own until the next note. `decay_from_releases` finds those releases and reads the decay
after each of them, octave band by octave band.

```python
import ambiscape as asc
import soundfile as sf

x, fs = sf.read("practice.wav", always_2d=True)
out = asc.decay_from_releases(x.mean(1), fs)
out["T60_mid"], out["n_mid"]                       # median over 500–2000 Hz, and how many decays
b = out["bands"]["1000-2000"]
b["T60_median"], b["T60_ci90"], b["n"]             # per band, with a bootstrap 90 % interval
out["refused"]["1000-2000"]                        # why the other releases were not used
```

From the command line, `ambiscape releases practice.wav` prints the same table.

A release counts when the level between 250 Hz and 4 kHz has held within ±3 dB for 0.15 s,
at least 35 dB above the running floor, and then falls by at least 25 dB before the next note
(`release_candidates`). In each band, the fall is normalised to the band's own sustained
level and a 20 dB range of it is fitted and extrapolated to 60 dB, as for a T20. The fit
starts at −5 dB and moves down in 5 dB steps until two consecutive ranges agree within a
factor of 1.2, because players often taper a note before they stop it, and a taper makes the
top of the fall slower than the room, never faster. The bottom of every range stays 10 dB
above the band's floor.

Most releases are refused, and the refusals are part of the answer. A release is refused
when the next note arrives before 20 dB of decay (`gap`), when the band was not itself
sustained or no range falls in a straight line (`shape`: breath noise, a second source, a
fade that never stopped), when the floor leaves too little range (`range`), or when the fall
is faster than the analysis resolves (`resolution`). A band with fewer than five accepted
decays reports NaN.

Three design choices keep a dry recording from returning a plausible number:

1. **reversed-time filtering**: each band is filtered with the signal running backwards, so
   the filter's own ringing lands before the release and not in the decay (Jacobsen and
   Rindel's method for short decays);
2. **a measured resolution**: the analysis chain is run on noise switched off into silence,
   and its own decay, `T_sys`, is reported per band. A decay shorter than twice `T_sys`, or
   shorter than 0.1 s, is refused as a dry release;
3. **nothing rather than a boundary**: no qualifying release gives NaN and zero counts.

The tests convolve a dry train of harmonic notes with a noise impulse response whose T60
falls from 1.3 s at 125 Hz to 0.5 s at 8 kHz. The median comes back within 15 % in every
octave band, and it moves by less than 10 % when the required fall is raised from 25 to
35 dB. The same notes without the room, notes that run into each other, gaps of 80 ms, and a
noise floor 15–30 dB below the notes all return nothing.

Read the result with three things in mind:

- **the source rings too**: a brass instrument's air column keeps sounding briefly after the
  lips stop, and in the lowest octave bands that ring-down is not negligible next to a small
  room. `T60_p10`, the shortest tenth of the accepted decays, bounds the instrument and the
  analysis together from above;
- **a fade cannot be told from a room by level alone**: a note faded to nothing at the
  room's own rate looks like a release. The plateau condition and the settling rule remove
  most fades, and the interquartile range shows what is left;
- **the recorder's processing counts**: automatic gain, noise suppression and a noise gate
  in a phone act on exactly the quiet tail that the method reads. Before trusting a phone,
  compare it with a recorder without processing on the same releases, by passing the aligned
  times as `releases=`.

`drop_30ms_db`, how far the level falls in the first 30 ms after the release, grows with the
direct-to-reverberant ratio, so between sessions in one room it says whether the microphone
stood nearer to the player or further away.
