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

Optional extras add psychoacoustic indicators, machine listening, music analysis, live capture and
spatial visuals; see the [install guide](https://fourms.github.io/ambiscape/install/).

## Quickstart

```bash
ambiscape analyze my-session/
```

A session is a folder of WAV files from one recording occasion. `analyze` streams it in constant
memory, however long it is, and writes descriptors, overview figures and a `README.md` summarising
the session. The [quickstart guide](https://fourms.github.io/ambiscape/quickstart/) continues from
there.

## Learn more

- [Documentation](https://fourms.github.io/ambiscape/): the session model, feature and descriptor
  definitions, the command overview, a page per analysis module, and the API reference
- [Wiki](https://github.com/fourMs/ambiscape/wiki): field-recording protocol, recipes, worked case
  studies, design rationale and research context

## Citing and licence

Jensenius, A. R., & Guo, J. (2026). *ambiscape: analysis of soundscapes from mono, stereo, binaural
and ambisonic recordings* [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.21965234.
`CITATION.cff` has the same in machine-readable form.

MIT licence. Developed in the [AMBIENT](https://www.uio.no/ritmo/english/projects/ambient/index.html)
project at [fourMs / RITMO](https://www.uio.no/ritmo/english/), University of Oslo, supported by the
Research Council of Norway.
