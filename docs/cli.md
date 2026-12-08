# Command overview

Every command works on a *session*, a folder of WAV files on one absolute clock, unless noted otherwise. Many commands read the feature cache that `analyze` writes, so run `analyze` once per session first. Those commands are marked *cache*. Commands that need an optional extra are marked with the extra's name.

## Core

| Command | What it does |
|---|---|
| `ambiscape probe <session>` | Show session metadata: takes, clock, duration, channels. |
| `ambiscape analyze <session>` | Extract features, compute descriptors, render figures, write the session `README.md`. |
| `ambiscape draft <session>` | Pre-fill `annotations.draft.json` from detected states and events (*cache*; tag hints with `[ml]`). |
| `ambiscape taxonomy <session>` | Render the Schaeffer map and Schafer timeline from `annotations.json`. |
| `ambiscape resolve <session>` | Per-state descriptors: split by machine on/off (`--by machine`), day/night (`--by diel`), or the handled ends against the rest (`--by handling`) (*cache*). |
| `ambiscape init <session>` | Write a `session.json` skeleton for `run`. |
| `ambiscape run <session>` | The whole chain on one session folder, driven by its `session.json`, ending in a filled `REPORT.md`; `--stage` picks stages, `--no-ml` skips the machine-learning ones. |
| `ambiscape scenes <folder>` | Analyse each WAV in a folder as an independent one-off scene. |
| `ambiscape objects <folder>` | Profile every clip in a folder as one sound object: envelope and spectral morphology, and a facture typed from the clip's units (`clip_facture`), one CSV row per clip. |

See [Sessions & conventions](guide/sessions.md), [One folder per recording](guide/run.md), [Features & descriptors](guide/descriptors.md), [State-resolved descriptors](guide/resolve.md), and [Taxonomy](guide/taxonomy.md).

## Space & acoustics

| Command | What it does |
|---|---|
| `ambiscape spatial <session>` | Direct/diffuse split, pass-by events, azimuth organisation timeline (*cache*). |
| `ambiscape array <recording.wav> --geometry <json>` | Spaced-microphone array analysis: GCC-PHAT TDOAs, bearing track, coherence against the diffuse-field curve. |
| `ambiscape iso <session>` | ISO 12913-3 psychoacoustic indicators on representative segments (*cache*, `[iso]`). |
| `ambiscape survey <session> --responses <csv>` | ISO 12913-2 Method-A questionnaire responses projected onto the 12913-3 circumplex. |
| `ambiscape calibrate <session> --spl <dB>` | Derive and store the dBFS to dB SPL offset from a field SPL reading. |
| `ambiscape sweep` | Generate an exponential sine sweep plus matched inverse filter for impulse-response measurement. |
| `ambiscape impulse <recording.wav>` | Deconvolve a recorded sweep to an impulse response; octave-band T60/T20/T30, EDT, C50/C80, D50, STI, IACC (broadband and IACC_E3). |
| `ambiscape releases <recording>` | Reverberation per octave band from the releases of sustained notes (wind, brass, voice), without an impulse response; median T60 with a 90% interval per band. |
| `ambiscape auralize <dry.wav> --ir <ir.wav>` | Convolve dry audio with a measured impulse response. |

See [Spatial analysis](guide/spatial.md), [Spaced-microphone array](guide/array.md), [Reverberation](guide/reverberation.md), [Recorder floor, calibration & ISO](guide/calibration.md), [Perceptual survey](guide/survey.md), and [Impulse response & auralization](guide/impulse.md).

## Time & rhythm

| Command | What it does |
|---|---|
| `ambiscape rhythm <session>` | Strike-level rhythm of quasi-periodic pitched sources: periods, phase clusters, variation (*cache*). |
| `ambiscape modspec <session>` | Multi-scale envelope modulation profile: micro, meso, and macro (*cache*). |
| `ambiscape walk <session>` | Soundwalk mode: sub-soundscape zones, per-zone descriptors, step cadence, self-noise gating, optional GPS (*cache*). |
| `ambiscape schedule <session>` | Match event streams against civic time grids, such as church clocks and sirens (*cache*). |
| `ambiscape escapement <session>` | Tick-level regularity of clockwork: beat period, jitter versus wander, Allan deviation. |

See [Strike-level rhythm](guide/rhythm.md), [Modulation profile](guide/modulation.md), and [Civic-grid schedule matching](guide/schedule.md).

## Pitch, timbre & music

| Command | What it does |
|---|---|
| `ambiscape tonality <session>` | Tonal tracks, harmonicity, pitch-class profile (*cache*). |
| `ambiscape tones <session>` | DIN 45681-style prominent tones: spectral peaks against the masking-band level (*cache*). |
| `ambiscape timbre <session>` | Event timbre templates: rise/decay fingerprints, clustered without ML (*cache*). |
| `ambiscape background <session>` | Render a background-only bed, or with `--excerpt SEC` export the most characteristic original minute; `--bst` writes Freesound upload metadata beside it. |
| `ambiscape loop <session>` | Export a loopable prototype segment, chosen for typicality (*cache*). |
| `ambiscape music <session>` | Librosa tempogram and chromagram (`[music]`). |
| `ambiscape carillon <session>` | Which bells a carillon played: strike-note inventory (`[music]`). |

See [Tonality](guide/tonality.md), [Event timbre](guide/timbre.md), [Background bed & excerpt](guide/background-render.md), [Prototype loop](guide/loop.md), [Music](guide/music.md), and [Carillon](guide/carillon.md).

## Ecology & sources

| Command | What it does |
|---|---|
| `ambiscape mechanical <session>` | Engines, machinery, traffic: low-frequency fraction, rumble, envelope periodicity (*cache*). |
| `ambiscape anthrophony <session>` | Human speech and activity: voice band, syllabic modulation, activity (*cache*). |
| `ambiscape geophony <session>` | Wind, rain, water: diffuse low-band and flat high-band indices (*cache*). |
| `ambiscape birdnet <session>` | BirdNET bird-species detections, optionally gated to hi-fi windows (`[ml]`). |
| `ambiscape enf <session>` | Track the mains hum (50/60 Hz) at millihertz resolution: electrification descriptor and forensic grid trace. |
| `ambiscape supply <session>` | Tell power-supply pickup from hum in the air, per take, by the direction ratio of each mains line; `--bearing HZ` adds the bearing of a line (B-format). |

Biophony's structural measures are library calls (see [Biophony](guide/biophony.md)), alongside [Ratings & global indices](guide/indices.md), [Mains hum & ENF](guide/enf.md), and [Machine listening](guide/ml.md).

## Interpretation & multimodal

| Command | What it does |
|---|---|
| `ambiscape resynth <session>` | Recreate the soundscape from basic synthesis models as a self-contained Web Audio page (*cache*). |
| `ambiscape vision <video-or-folder>` | Per-frame visual features: brightness, colour, light direction, motion. |
| `ambiscape entrain <session> --motion <csv>` | Sound–motion entrainment against a body-worn accelerometer series (*cache*). |

See [Resynthesis](guide/resynth.md), [Visual features](guide/vision.md), and [Sound–motion entrainment](guide/entrain.md).

## Corpus & workflow

| Command | What it does |
|---|---|
| `ambiscape catalog <corpus>` | Aggregate every session's `summary.json` into one CSV and Markdown table. |
| `ambiscape compare <session> <session> …` | Cross-session comparison of the same place: clock-aligned timelines, per-state LTAS, azimuth roses. |
| `ambiscape network <folder>` | Multi-recorder acoustic network of one building: pairwise coupling, lags, hub and density across node sessions (*cache*). |
| `ambiscape longitudinal <corpus>` | Trend and seasonal analysis of dated session summaries. |
| `ambiscape capture <root>` | Always-on feature-extraction daemon; audio discarded per block (`[capture]`). |
| `ambiscape speechgate <wav-or-folder>` | Speech privacy check before publishing; a session folder is read take by take, `--json` writes the results (`[ml]`). |
| `ambiscape deposit <session>` | Non-identifying 1 Hz TSV export for open deposits (*cache*). |
| `ambiscape doavalidate <folder> --annotations <dir>` | Validate the energy-based direction estimate against DCASE STARSS labels: per-frame azimuth error on single-source frames, circular statistics, error rose. |

See [Corpus catalog](guide/catalog.md), [Cross-session comparison](guide/compare.md), [Multi-room acoustic network](guide/network.md), [Longitudinal analysis](guide/longitudinal.md), [Always-on capture](guide/capture.md), [Deposit export](guide/deposit.md), and [DCASE STARSS validation](guide/starss.md).
