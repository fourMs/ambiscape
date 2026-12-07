"""What the figures draw: units, labels, and text that stays inside the frame.

Each test captures the matplotlib figure at the moment it is saved and reads
the artists back, so the check is on what a reader sees rather than on the
arrays behind it.
"""
import ast
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.figure  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

import ambiscape as asc  # noqa: E402
from ambiscape import compare as C  # noqa: E402
from ambiscape import features  # noqa: E402

from tests.conftest import FS, plane_wave, write_bwf  # noqa: E402

PKG = Path(asc.__file__).parent


@pytest.fixture
def saved(monkeypatch):
    """Every figure saved during the test, in order."""
    figs = []
    orig = matplotlib.figure.Figure.savefig

    def spy(self, *a, **k):
        figs.append(self)
        self.canvas.draw()
        return orig(self, *a, **k)
    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", spy)
    return figs


def _renderer(fig):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    return canvas.get_renderer()


# ------------------------------------------------------------- LTAS units

RMS = 0.1


@pytest.fixture(scope="module")
def white_F(tmp_path_factory):
    """20 s of white noise of RMS 0.1 on W, through the real extractor."""
    d = tmp_path_factory.mktemp("white")
    rng = np.random.default_rng(5)
    x = RMS * rng.standard_normal(int(20 * FS))
    write_bwf(d / "white.wav", plane_wave(x, 0.0))
    out = d / "analysis" / "features"
    features.extract_session(asc.open_session(d), out, verbose=False)
    return features.load_features(sorted(out.glob("*.npz")))


def _flat_at_expected(fc, y):
    """White noise of RMS 0.1 at 48 kHz: 10 log10(0.01 / 24000) dB per Hz,
    the same in every band."""
    expected = 10 * np.log10(RMS ** 2 / (FS / 2))
    sel = (fc >= 200) & (fc <= 16000) & np.isfinite(y)
    assert sel.sum() > 40
    assert np.median(y[sel]) == pytest.approx(expected, abs=1.0)
    assert np.ptp(y[sel]) < 3.0          # flat: no rise with band width


def test_band_psd_of_white_noise_is_flat_at_its_density(white_F):
    fc, psd = features.band_psd(white_F)
    _flat_at_expected(fc, 10 * np.log10(np.median(psd, 0)))
    # bands too narrow to hold an FFT bin are missing, not zero
    assert np.isnan(psd[:, 0]).all()


def test_ltas_figure_plots_density_in_dbfs_per_hz(white_F, saved, tmp_path):
    sess = [{"name": "white", "F": white_F, "states": None}]
    C.ltas_figure(sess, tmp_path / "ltas.png")
    ax = saved[-1].axes[0]
    assert "dBFS/Hz" in ax.get_ylabel()
    line = ax.get_lines()[0]
    _flat_at_expected(line.get_xdata(), line.get_ydata())


def test_ltas_percentiles_plots_density_in_dbfs_per_hz(white_F, saved,
                                                        tmp_path):
    from ambiscape import figures
    figures.ltas_percentiles(white_F, tmp_path / "p.png", title="white")
    ax = saved[-1].axes[0]
    assert "dBFS/Hz" in ax.get_ylabel()
    median = ax.get_lines()[0]
    _flat_at_expected(np.asarray(median.get_xdata()),
                      np.asarray(median.get_ydata()))


# ------------------------------------------------------------- timescales

def _overlaps(a, b):
    return not (a.x1 <= a.x0 or a.x1 <= b.x0 or b.x1 <= a.x0
                or a.y1 <= b.y0 or b.y1 <= a.y0)


def test_timescales_headers_do_not_overlap(saved, tmp_path):
    from ambiscape import timescales as ts
    ts.figure(tmp_path / "ts.png")
    fig = saved[-1]
    r = _renderer(fig)
    texts = [t for t in fig.axes[0].texts if t.get_text().strip()]
    boxes = [(t.get_text(), t.get_window_extent(r)) for t in texts]
    clashes = [(a, b) for i, (a, ba) in enumerate(boxes)
               for b, bb in boxes[i + 1:] if _overlaps(ba, bb)]
    assert not clashes, clashes


def test_timescales_rows_are_toolbox_material():
    from ambiscape import timescales as ts
    assert not any("book" in row[0] for row in ts.CONVENTIONS)


# ------------------------------------------------------------- xnode caption

def test_xnode_caption_stays_inside_the_figure(saved, tmp_path):
    day = {"a": np.full(3600, -60.0), "b": np.full(3600, -58.0)}
    names, A, H = C.xnode_day_matrix(day, bin_s=300)
    C.xnode_figure(names, H, C.xnode_loudest(names, A), tmp_path / "x.png",
                   title="test day")
    fig = saved[-1]
    r = _renderer(fig)
    for t in fig.texts:
        bb = t.get_window_extent(r)
        assert bb.x0 >= fig.bbox.x0 and bb.x1 <= fig.bbox.x1, t.get_text()
        assert bb.y0 >= fig.bbox.y0, t.get_text()


# ------------------------------------------------------------- modulation

def _mod_features(dur_s):
    rng = np.random.default_rng(2)
    tf = np.arange(0, dur_s, 0.125)
    th = np.arange(0, dur_s, 0.02)
    return {"t": np.arange(dur_s, dtype=float),
            "t_fast": tf,
            "fast_db": (-40 + rng.normal(0, 1, len(tf))).astype(np.float32),
            "rms_w": np.full(int(dur_s), 0.01, np.float32),
            "t_hi": th, "hi_dt": 0.02,
            "env_hi": rng.lognormal(0, 0.3, len(th)).astype(np.float32)}


def test_modulation_figure_leaves_out_an_empty_spectrogram(saved, tmp_path):
    from ambiscape import modulation as M
    F = _mod_features(120)
    M.render(F, M.profile(F), tmp_path / "m.png", title="short")
    fig = saved[-1]
    plotted = [ax for ax in fig.axes if ax.get_label() != "<colorbar>"]
    assert len(plotted) == 1
    assert any("10 min" in t.get_text() for t in fig.texts)


def test_modulation_figure_keeps_the_spectrogram_when_long_enough(saved,
                                                                  tmp_path):
    from ambiscape import modulation as M
    F = _mod_features(1500)
    M.render(F, M.profile(F), tmp_path / "m.png", title="long")
    fig = saved[-1]
    assert len([ax for ax in fig.axes
                if ax.get_label() != "<colorbar>"]) == 2


# ------------------------------------------------------------- walk profile

def test_route_profile_labels_and_no_empty_bands(white_F, saved, tmp_path):
    from ambiscape.walk import _route_profile
    F = dict(white_F)
    n = len(F["t"])
    F["diffuse"] = np.full(n, 0.5)
    tr = {"t": F["t"], "cadence_hz": np.full(n, 1.8),
          "salience": np.full(n, 5.0)}
    _route_profile(F, {"boundaries": [float(F["t"][n // 2])],
                       "cadence": tr}, tmp_path / "r.png")
    axes = saved[-1].axes
    spec = axes[0]
    assert spec.get_ylabel() == "frequency (Hz)"
    assert spec.get_yscale() == "log"
    assert "diffuseness" in axes[3].get_ylabel()
    labels = " ".join(ax.get_ylabel() for ax in axes)
    assert "bin" not in labels and "ψ" not in labels
    mesh = spec.collections[0].get_array()
    assert not np.ma.is_masked(mesh) and np.isfinite(mesh).all()
    shown = [t.get_text() for t in spec.get_yticklabels()]
    assert "1000" in shown and "100" in shown   # hertz, written out
    lo, hi = spec.get_ylim()                    # no empty band left blank
    assert lo >= 20 and hi <= 24000


# ------------------------------------------------------------- ENF

def test_enf_figure_refuses_a_single_window(tmp_path, capsys):
    from ambiscape import cli
    n = int(70 * FS)
    t = np.arange(n) / FS
    x = 0.02 * np.sin(2 * np.pi * 50.03 * t) \
        + 0.005 * np.random.default_rng(1).standard_normal(n)
    write_bwf(tmp_path / "hum.wav", plane_wave(x, 0.0))
    assert cli.main(["enf", str(tmp_path)]) == 0
    assert not (tmp_path / "analysis" / "enf.png").exists()
    assert "too little data" in capsys.readouterr().out


def test_enf_figure_has_no_offset_axis(tmp_path, saved):
    from ambiscape import enf
    track = {"t": np.arange(10) * 60.0,
             "f": {1: 50.0 + 0.001 * np.arange(10)},
             "rise": {1: np.full(10, 20.0)}}
    p = enf.trace_figure(track, enf.enf_summary(track), tmp_path / "e.png",
                         title="t")
    assert p is not None and p.exists()
    ax = saved[-1].axes[0]
    assert ax.yaxis.get_major_formatter().get_useOffset() is False
    assert ax.yaxis.get_offset_text().get_text() == ""


def test_enf_trace_figure_returns_none_on_one_point(tmp_path):
    from ambiscape import enf
    track = {"t": np.array([1.0]), "f": {1: np.array([50.01])},
             "rise": {1: np.array([20.0])}}
    assert enf.trace_figure(track, enf.enf_summary(track),
                            tmp_path / "e.png") is None
    assert not (tmp_path / "e.png").exists()


# ------------------------------------------------------------- titles

def _drawing_functions(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            src = ast.dump(node)
            if "savefig" in src:
                yield node


def test_no_spaced_em_dash_in_drawn_text():
    """Text built inside a function that saves a figure carries no spaced
    em dash; messages printed or raised there are terminal output, not
    figure text, and docstrings are not drawn."""
    hits = []
    for path in sorted(PKG.glob("*.py")):
        tree = ast.parse(path.read_text())
        for fn in _drawing_functions(tree):
            skip = set()
            for n in ast.walk(fn):
                if isinstance(n, ast.Raise) or (
                        isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                        and n.func.id == "print"):
                    skip.update(id(m) for m in ast.walk(n))
            body = fn.body
            if body and isinstance(body[0], ast.Expr):
                skip.add(id(body[0].value))
            for n in ast.walk(fn):
                if (isinstance(n, ast.Constant) and isinstance(n.value, str)
                        and " — " in n.value and id(n) not in skip):
                    hits.append(f"{path.name}:{n.lineno}")
        for call in ast.walk(tree):                 # title=... anywhere
            if not isinstance(call, ast.Call):
                continue
            for kw in call.keywords:
                if kw.arg in ("title", "suptitle", "label", "ylabel",
                              "xlabel"):
                    for n in ast.walk(kw.value):
                        if (isinstance(n, ast.Constant)
                                and isinstance(n.value, str)
                                and " — " in n.value):
                            hits.append(f"{path.name}:{n.lineno}")
    assert not hits, sorted(set(hits))
