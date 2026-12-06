# Machine listening (`[ml]` extra)

The module holds two assistants, both *helpers around* the human
ear and not replacements for it. Both operate on the W (omni) channel,
downmixed and resampled, since the models are trained on 16/32 kHz mono
internet audio, and quiet domestic material is out of their training
distribution.

## AudioSet tagging (PANNs)

`ambiscape draft` runs PANNs CNN14 (527 AudioSet classes) on 10-second
windows around detected events and steady states, and writes the top
classes into the draft's listening hints:

```json
{"t": "07:56:16", "az": 150.0, "el": 5.0,
 "tags": [{"label": "Cupboard open or close", "p": 0.49},
          {"label": "Door", "p": 0.49}]}
```

For a whole recording, not a handful of events, `ml.tag_frames`
tiles it into windows and returns one row of posteriors per window:

```python
from ambiscape import ml
t, P, names = ml.tag_frames(x, fs, win_s=4.0, hop_s=2.0,
                            wanted=["Music", "Speech", "Applause", "Silence"],
                            device="auto")
```

`device` defaults to `"cpu"` (`ml.PANNS_DEVICE` sets the
default for a session), and `"auto"` takes a CUDA GPU when torch sees one. CNN14
is roughly two orders of magnitude faster on a GPU, which turns a 90-minute
concert from half an hour of tagging into under a minute.

`tag_frames` is what [avsegmenter](https://github.com/fourMs/avsegmenter) runs first on a concert or
lecture recording, and `musiscape.tagging` turns the array into music / talk / applause spans.

AudioSet's taxonomy includes classes that fit indoor soundscape
work (*Air conditioning, Refrigerator, Church bell, Pigeon/dove, Water tap,
Footsteps, Speech*). The tagger says what and
the intensity vector says from where, which together give a labelled
spatial event. Confirm by ear, since scores on low-SNR ambience are suggestions.

## Speech privacy gate (silero-vad)

```bash
ambiscape speechgate segment.wav              # one file
ambiscape speechgate segments/ --threshold 0.01
```

Reports the fraction of speech per file and a PASS/FAIL verdict (default:
fail above 1 % speech). Run it on each excerpt before publishing
(Freesound, Zenodo, supplementary material), since recordings made in homes
routinely catch a few words the recordist forgot. Exit code 2 on any
failure, so it slots into scripts.

!!! warning "Level normalisation, and comparing recorders"

    silero applies a fixed probability threshold to whatever level reaches
    it, so without normalisation the result depends on recording gain as much
    as on speech. The same minute of a real recording measured 0.513 speech
    at unity gain, 0.289 at −12 dB, 0.110 at −24 dB and *0.000 at −30 dB*.

    `speech_fraction` scales its input to a fixed RMS first, and that
    minute then reads 0.537 at all four gains. A comparison of speech
    fractions *between* recorders made with a release before 0.29.0 also compared their gains,
    and should be recomputed. A single recorder against itself over
    time is far less affected. `normalize=False` reproduces the old numbers.

The gate detects *voice activity*, not intelligibility, which makes it a
conservative proxy. For a stricter check on borderline files, listen to the flagged
regions (`first_speech_at_s` is reported).
