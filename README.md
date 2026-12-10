# ambiscape

[![CI](https://github.com/fourMs/ambiscape/actions/workflows/ci.yml/badge.svg)](https://github.com/fourMs/ambiscape/actions/workflows/ci.yml)
[![docs](https://github.com/fourMs/ambiscape/actions/workflows/docs.yml/badge.svg)](https://fourms.github.io/ambiscape/)
[![PyPI version](https://img.shields.io/pypi/v/ambiscape)](https://pypi.org/project/ambiscape/)
[![Python](https://img.shields.io/pypi/pyversions/ambiscape.svg)](https://pypi.org/project/ambiscape/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21965234.svg)](https://doi.org/10.5281/zenodo.21965234)

![Header collage of ambiscape outputs made from synthetic and public example sound: a long-term log-frequency spectrogram (logspec), an anglegram of source azimuth, the level curve with its running background, percentile long-term spectra, a synthetic two-year longitudinal trend, and a modulation spectrum.](docs/img/ambiscape_readme.png)

ambiscape is a Python toolbox for analysing soundscapes, the sonic ambiences of rooms and other places. It reads mono, stereo, binaural, or first-order ambisonic recordings of any length and describes a place's sound as a whole: level, spectrum, space, rhythm, sources, and more. Several recorders spread through a building can be read together as one acoustic network.

## Install

```bash
pip install ambiscape
```

Optional extras add psychoacoustic indicators, machine listening, music analysis, live capture, and spatial visuals. See the [install guide](https://fourms.github.io/ambiscape/install/).

## Quickstart

Point `analyze` at a *session*, a folder of WAV files from one recording occasion:

```bash
ambiscape analyze my-session/
```

This streams the audio in constant memory, however long it is. It extracts features, computes descriptors (Leq, LAeq, percentile levels, event statistics, diffuseness, and more), renders overview figures, and writes a `README.md` summarising the session. Start by reading that README and looking at `analysis/overview.png`:

![Session overview figure: level timeline, spectrogram, anglegram, and diffuseness lane on one clock.](docs/img/overview.png) The [quickstart guide](https://fourms.github.io/ambiscape/quickstart/) continues from there, on the command line and in Python.

For a recording kept as a folder of its own, `ambiscape init my-session/` writes a `session.json` to fill in, and `ambiscape run my-session/` runs the whole chain on it, from `analyze` to a filled report. See [one folder per recording](https://fourms.github.io/ambiscape/guide/run/).

## Commands

`analyze` is one of nearly forty subcommands. The others cover taxonomy annotation, rhythm and tonality, room acoustics and impulse responses, ecological and source-domain indices, perceptual surveys, multi-recorder building networks (`network`), corpus aggregation, and privacy-aware publishing. The [command overview](https://fourms.github.io/ambiscape/cli/) lists them all, and `ambiscape --help` prints the same list.

## Documentation

- **[User guide & API reference](https://fourms.github.io/ambiscape/)**: the session model, feature and descriptor definitions, and a page per analysis module.
- **[Wiki](https://github.com/fourMs/ambiscape/wiki)**: field-recording protocol, recipes, worked case studies, design rationale, and research context.

ambiscape analyses sound; its sister toolbox [MGT-python](https://github.com/fourMs/MGT-python) analyses video. The two meet at file boundaries, described in [Working with other packages](https://fourms.github.io/ambiscape/interop/).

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

## Licence

MIT, see [LICENSE](LICENSE).

## Credits

ambiscape is developed as part of the [AMBIENT project](https://www.uio.no/ritmo/english/projects/ambient/index.html) at [fourMs / RITMO](https://www.uio.no/ritmo/english/), University of Oslo, supported by the Research Council of Norway. It is the streaming companion to [ambiviz](https://github.com/fisheggg/ambiviz), which renders rich spatial visuals from short ambisonic files.

## Citing

Cite the concept DOI, which always resolves to the newest version:

> Jensenius, A. R., & Guo, J. (2026). *ambiscape: analysis of soundscapes from mono, stereo, binaural and ambisonic recordings* [Computer software]. Zenodo.
> https://doi.org/10.5281/zenodo.21965234

Where the exact behaviour matters, add the version that was run. Every release has its own DOI, listed on
the [Zenodo record](https://doi.org/10.5281/zenodo.21965234).

An older concept DOI, https://doi.org/10.5281/zenodo.21948997, is frozen at 0.42.0. It holds a hand deposit dated 2026-08-15, and every later release is under the DOI above. Zenodo cannot merge two concepts, so both records exist and only one of them advances. Cite the DOI above.

`CITATION.cff` in this repository carries the same information in machine-readable form.
