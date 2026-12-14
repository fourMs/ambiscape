# ambiscape

![Header collage of ambiscape outputs made from synthetic and public example sound: a long-term log-frequency spectrogram (logspec), an anglegram of source azimuth, the level curve with its running background, percentile long-term spectra, a synthetic two-year longitudinal trend, and a modulation spectrum.](img/ambiscape_readme.png)

A holistic toolbox for analysing soundscapes, the sonic ambiences of
rooms, streets, and landscapes, from any recording: mono, stereo,
binaural, or first-order ambisonic. It brings level, spectral, spatial,
temporal, ecological, and source-domain descriptors into one picture, and
streams recordings of any length (minutes to whole nights) in constant memory.
Its users include acousticians and soundscape ecologists, sound artists and
composers, and students.

![Session overview figure: level timeline, spectrogram, anglegram, and diffuseness lane on one clock.](img/overview.png)

## Why

Most audio analysis tooling assumes a file that can be loaded whole. Long-form
field recording produces something else: tens of gigabytes per session,
split into 2 GB files by the recorder, in which the interesting structure
lives at time scales of minutes to hours, such as machine duty cycles,
diurnal traffic envelopes and day/night state changes. The *session*, a
folder of WAVs on one absolute clock, is therefore the unit of analysis,
and ambiscape produces:

- **descriptors** in the environmental-acoustics idiom (Leq, LAeq,
  L10/L50/L90, event statistics), with a sensor-noise-floor guard that
  flags bands whose low-percentile levels measure the recorder's
  self-noise instead of the room,
- **spatial timelines** when the recording carries direction: full
  direction of arrival, diffuseness and azimuthal concentration from
  ambisonics, a lateral left/right cue from stereo,
- **source decomposition**: geophony, biophony, anthrophony, and
  mechanical/transport indices, plus two separate annotation layers, one for
  Schaeffer's typo-morphology and one for Schafer's soundscape functions,
- **figures** (session overview, percentile spectra, directograms,
  taxonomy maps and timelines),
- **room acoustics**: T60 from claps or incidental impulses, swept-sine
  impulse-response measurement (T60/EDT, clarity, STI, IACC), and
  auralization through a measured room,
- **machine states**: on/off segmentation, duty cycles, source spectral
  fingerprints, and targeted civic-grid scans (church clocks, sirens),
- **mains hum / ENF**: millihertz tracking of the electric network
  frequency for grid forensics and hum characterisation,
- **ratings & global indices**: NR/NC/RC room criteria, intermittency
  ratio and emergence, the ecoacoustic battery (ACI, ADI/AEI, NDSI, BI,
  H), EDT/C50/C80/D50, and spatial descriptors (directional entropy,
  horizon fractions, foreground/background direction overlap),
- **biophony**: structural measures of nature/animal sound (narrowband
  activity, temporal entropy, spatial dispersion) plus an optional BirdNET
  species layer gated to hi-fi windows,
- **strike-level rhythm** of quasi-periodic sources such as bells and
  machines, with periodicity, phase, and repetition-vs-variation statistics,
- **ISO 12913-3 psychoacoustic indicators** and a calibration hook,
- **ISO 12913-2 perceptual surveys**: Method-A questionnaire responses
  projected onto the 12913-3 circumplex (per-respondent points, mean,
  95% ellipse), joined into the session summary for perceptual ranking,
- **machine-listening assists** (AudioSet tagging, a speech privacy gate),
- **multimodal joins**: per-frame visual features from a companion camera,
  and sound–motion entrainment against a body-worn accelerometer,
- **publication exports** (non-identifying 1 Hz features; curated segment
  selection),
- **multi-recorder networks**: one recorder per room of a building on a
  common clock, read as a coupling graph of edge strengths and lead/lag
  directions between rooms, the acoustic hub, and the graph's density
  over the day,
- **corpus aggregation**: one cross-session table (CSV + Markdown) from
  every session's cached summary, with ranking and outlier queries.

## Relationship to ambiviz

ambiscape is the streaming companion to
[ambiviz](https://github.com/fisheggg/ambiviz). ambiviz renders rich
spatial visuals (AEM spherical energy maps, anglegrams, directograms) from
audio it can load whole. ambiscape summarises recordings too long for that
and selects the short representative excerpts that ambiviz then visualises
in detail. ambiscape follows ambiviz's plot names and conventions where the
two overlap.

## Where things are documented

- **This site**: user guide, [command overview](cli.md), and API
  reference, versioned with the code.
- **[README](https://github.com/fourMs/ambiscape#readme)**: install and
  a quickstart.
- **[Wiki](https://github.com/fourMs/ambiscape/wiki)**: field-recording
  protocol, recipes, worked case studies, design rationale, and research
  context.


## Reusable parts

Parts of the toolbox that work on their own:

- the streaming reader, which walks a recording of any length in constant memory and yields frames
- the level and spectral feature extractors (Leq, LAeq, percentile levels, log and mel spectra) as functions on arrays
- the ambisonic direction and diffuseness estimators, which take a first-order AmbiX block and return where the energy comes from
- the session model, a folder of files on one clock with a per-take feature cache, which any batch analysis can adopt
- the ISO 12913-2 perceptual survey tools and the impulse-response and auralisation functions
- the FLAC hand-off convention, a leading `YYYYMMDD_HHMMSS` stamp in local time, which the other three toolboxes read

## What it does not do

ambiscape describes places. Per-track music analysis lives in musiscape, and deeper music information retrieval in [librosa](https://librosa.org/) or the MIR Toolbox. It streams long files but is not a real-time engine: the `capture` extra records and does not react. It does not read motion or video, which go to micromotion and musicalgestures.

## The four toolboxes

Four packages from the fourMs lab, each released separately on PyPI. The choice between them
depends on the data in hand:

| data in hand | package | output |
|---|---|---|
| a recording of a place (mono, stereo, binaural or ambisonic) | ambiscape (this one) | the sonic ambience of that place: level, spectrum, space, rhythm, sources |
| a motion time series from a body (optical markers, an accelerometer, a respiration belt, a force plate) | [micromotion](https://github.com/fourMs/micromotion) | quantity of motion, posture, balance, and the band conventions the others follow |
| a video file, with or without its sound | [musicalgestures](https://github.com/fourMs/MGT-python) | motiongrams, videograms, motion analysis from ordinary video |
| a folder of music, or a concert recording | [musiscape](https://github.com/fourMs/musiscape) | many tracks and albums compared at a glance |

Where a measure appears in more than one package it has a single owner and a single
implementation, so the answer does not depend on which package was called. micromotion owns
filtering, lag estimation and circular statistics, ambiscape owns the soundscape descriptors,
and musicalgestures owns everything that starts from pixels. Music analysis belongs to musiscape,
and a release of either package from before 2026-08-12 may still carry the other's functions.

ambiscape installs and runs without any of the others. It keeps its own copy of six short
circular-statistics primitives instead of a dependency, a deliberate exception to the
single-owner rule. `tests/test_circstats_agreement.py` checks them against micromotion's and
skips when micromotion is not installed. Two published Rayleigh approximations, Zar's series
expansion and Wilkie's, disagree on about a fifth of random cases, and the test keeps both
packages on Wilkie's.

## Citing

Jensenius, A. R., & Guo, J. (2026). *ambiscape: analysis of soundscapes from mono, stereo, binaural and ambisonic recordings* [Computer software]. Zenodo.
<https://doi.org/10.5281/zenodo.21965234>

That is the concept DOI and it always resolves to the newest version. Where the exact behaviour
matters, add the version that was run. Every release has its own DOI, listed on the Zenodo record.

An older concept DOI, https://doi.org/10.5281/zenodo.21948997, is frozen at 0.42.0. It holds a hand deposit dated 2026-08-15, and every later release is under the DOI above. Zenodo cannot merge two concepts, so both records exist and only one of them advances.
