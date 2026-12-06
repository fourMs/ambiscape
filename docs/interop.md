# Working with the other fourMs packages

ambiscape handles sound. When a question involves bodies, video or music corpora, another package
owns it. The packages meet at file boundaries and do not import one another.

## Who owns what

| Package | Owns | Weight |
|---|---|---|
| `ambiscape` | spatial audio in, soundscape features out | numpy, scipy, soundfile, matplotlib |
| [`micromotion`](https://fourms.github.io/micromotion/) | motion time series: mocap, IMU, force plate | numpy, scipy, pandas |
| `musicalgestures` (MGT) | video in, visual features out | ~282 MB: opencv, librosa, numba, scikit-image, ffmpeg |
| `musiscape` | music collections and long music recordings; its `tagging` module segments a concert from `ambiscape.ml.tag_frames` posteriors | + librosa, micromotion |
| [`avsegmenter`](https://github.com/fourMs/avsegmenter) | whole concert and lecture recordings: `ml.tag_frames` for the segment classes, `extract_take`/`segmentation` for level and novelty, then players and archival metadata | + MGT, musiscape, torch |

The dependency arrow points from the heavy packages to the light ones. ambiscape does not import
MGT, micromotion or musiscape. MGT's `_soundscape.py` consumes ambiscape's *output* and adapts it at
the seam. We keep it that way so that analysing a field recording does not require a computer-vision
stack, and analysing accelerometer data does not require an audio one.

## The file boundary

Where the packages hand audio to one another, two conventions carry what the
audio itself cannot.

A **leading `YYYYMMDD_HHMMSS` in the filename**, in local wall-clock time.
`open_session` takes a recording's start from its BWF timestamp if there is
one, else from this stamp, else from the file's modification time. That last
fallback silently dates a segment to when it was written, not when it was
recorded. Anything writing audio for another tool should write the stamp, as
`io.export_segment` does.

**FLAC for exchanged audio that is not archival.** Lossless, roughly half
the size of WAV, and read natively on every side. WAV keeps its place for
bit-exact excerpts, where the BWF chunk and the source's own PCM subtype are
the point.

## Crossing to micromotion

**One function defers to micromotion.** Since 0.40.0
`ambiscape.circstats.circ_corr` is a re-export of
`micromotion.circular.circ_corr`, because micromotion owns circular statistics
in this family. It returns that package's dict, so callers read
`circ_corr(a, b)["r"]` and also get a `p`. The import is lazy and the
dependency is the `circular` extra (`pip install ambiscape[circular]`), so
ambiscape still installs on its own. Only `entrain.directional_correlation`
needs micromotion present. One implementation of the Jammalamadaka–SenGupta
formula keeps one name from returning two different types.

The common case is a recording where a body and its surroundings were captured together, and the
question is whether they relate. ambiscape produces the per-second sound side and micromotion the
per-second motion side. The join happens in the analysis itself, on a shared clock.

Two pitfalls on this join:

*Simultaneous recordings do not share a clock.* Devices started separately drift, and phone apps
in particular can suspend and drop time from the timeline entirely, leaving no gap. See micromotion's [formats guide](https://fourms.github.io/micromotion/formats/) for
what Physics Toolbox does to its own timestamps. Align on a physical event that appears in both
signals, such as a tap that registers in the accelerometer *and* the microphone, not on file
timestamps.

*A cross-modal null needs a positive control.* If motion does not track sound, the question
is whether the pipeline could have detected it. Correlating two *environmental* channels, say
ambiscape's loudness against a visual-change trace, gives that control cheaply: if they track each
other and the body tracks neither, the null is about the body.

## Crossing to MGT

MGT reads the video that ambiscape's session folder usually sits beside, whether that is 360
recordings, action cameras or room video. For GoPro `.360` and similar, MGT's `flatten_gopro360`
handles the projection.

A GoPro MAX carries four audio channels which can be read as pseudo-ambisonics giving horizontal
direction, so a session with no dedicated ambisonic recorder may still have a usable sound field.
Check this before writing a day off as audio-less.

## When the overlap is real

Some functionality exists in more than one package. Prefer the package whose *domain* the question
belongs to, and state in the analysis which implementation produced a number. Two implementations
of "the same" measure rarely agree exactly, and a figure without its provenance cannot be reproduced
or compared.

## Outside the fourMs family

Two packages in the wider toolbox landscape meet this one at a DataFrame. [Kinetics Toolkit](https://kineticstoolkit.uqam.ca/) keeps data, time and events in a `TimeSeries` with `to_dataframe` and `from_dataframe`; read a C3D there, convert, and hand the frame to this package's functions. [mopipe](https://github.com/au-imclab/mopipe) composes motion-capture processing as typed nodes over pandas. A function from this package can be wrapped as one node, since the functions take and return arrays or frames and hold no state.
