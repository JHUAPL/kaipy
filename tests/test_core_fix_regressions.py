"""Regression tests for the uidev_fixes core-library changes.

Covers:
  * kaipy.transform.GSEtoGSM scalar return for single-point input
    (plus the shape contract of the unchanged SMtoGSM/GSMtoSM siblings)
  * kaipy.kaiViz.savePic even pixel sizing on every raster path, and the
    image helpers forceEvenSize, trimFig, picSz, ShaveX, ShaveY.
"""
import datetime
import warnings

import numpy as np
import pytest

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

import kaipy.kaiViz as kv
from kaipy.transform import GSEtoGSM, SMtoGSM, GSMtoSM

UT = datetime.datetime(2009, 1, 27)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close('all')


# ---------------------------------------------------------------------------
# transform
# ---------------------------------------------------------------------------

def test_GSEtoGSM_single_point_returns_scalars():
    """[REGRESSION] Single-point input returns 0-d values, not shape (1,)."""
    out = GSEtoGSM(1, 2, 3, UT)
    assert len(out) == 3
    for v in out:
        assert np.ndim(v) == 0
    np.testing.assert_allclose(out, (1.0, 0.5406269, 3.5647893), atol=1e-6)


@pytest.mark.parametrize("xyz", [(0, 0, 0), (-1, -2, -3), (1e6, 2e6, 3e6)])
def test_GSEtoGSM_single_point_ndim_zero_param(xyz):
    """[REGRESSION] ndim 0 for each output across several inputs."""
    out = GSEtoGSM(*xyz, UT)
    assert len(out) == 3
    assert all(np.ndim(v) == 0 for v in out)


def test_GSEtoGSM_element_assignment_no_deprecation():
    """[REGRESSION] a[i] = scalar works without the numpy>=2.x sequence error."""
    a = np.zeros(3)
    res = GSEtoGSM(1, 2, 3, UT)
    with warnings.catch_warnings():
        warnings.simplefilter('error', DeprecationWarning)
        a[0], a[1], a[2] = res
    np.testing.assert_allclose(a, [1.0, 0.54063, 3.56479], atol=1e-5)


def test_GSEtoGSM_one_element_arrays_return_scalars():
    """[REGRESSION] 1-element arrays also take the scalar branch."""
    out = GSEtoGSM(np.array([1.]), np.array([2.]), np.array([3.]), UT)
    assert all(np.ndim(v) == 0 for v in out)
    np.testing.assert_allclose(out, (1.0, 0.5406269, 3.5647893), atol=1e-6)


def test_GSEtoGSM_two_points_return_arrays():
    x = np.array([1., 2.])
    y = np.array([2., 3.])
    z = np.array([3., 4.])
    out = GSEtoGSM(x, y, z, [UT, UT])
    for v in out:
        assert np.shape(v) == (2,)
    scalar = GSEtoGSM(1., 2., 3., UT)
    np.testing.assert_allclose([v[0] for v in out], np.ravel(scalar), atol=1e-12)


@pytest.mark.parametrize("ut", [datetime.datetime(2015, 3, 17, 0, 0),
                                datetime.datetime(2015, 3, 17, 12, 0)])
def test_GSEtoGSM_rotation_about_x(ut):
    x, y, z = 1., 2., 3.
    xg, yg, zg = GSEtoGSM(x, y, z, ut)
    assert np.isclose(float(np.ravel(xg)[0]), x, rtol=0, atol=1e-9)
    nIn = np.sqrt(x**2 + y**2 + z**2)
    nOut = np.sqrt(np.ravel(xg)[0]**2 + np.ravel(yg)[0]**2 + np.ravel(zg)[0]**2)
    assert np.isclose(nOut, nIn, rtol=1e-9, atol=0)


def test_SM_GSM_siblings_shape_contract_and_roundtrip():
    """SMtoGSM/GSMtoSM give one value per component and round-trip."""
    sm2gsm = SMtoGSM(1, 2, 3, UT)
    gsm2sm = GSMtoSM(1, 2, 3, UT)
    for v in (*sm2gsm, *gsm2sm):
        assert np.size(v) == 1
    back = GSMtoSM(*sm2gsm, UT)
    np.testing.assert_allclose(np.squeeze(back), (1., 2., 3.), atol=1e-9)


# ---------------------------------------------------------------------------
# kaiViz.savePic
# ---------------------------------------------------------------------------

def _odd_figure():
    fig = plt.figure(figsize=(1.01, 1.03), dpi=100)
    fig.add_axes([0, 0, 1, 1]).plot([0, 1], [0, 1])
    return fig


def test_savePic_even_size_plt_path(tmp_path):
    """[REGRESSION] saveFigure=None path now forces even dims."""
    _odd_figure()
    f = str(tmp_path / "a.png")
    kv.savePic(f, dpiQ=100, doTrim=False)
    assert kv.picSz(f) == (100, 102)


def test_savePic_even_size_figure_path(tmp_path):
    fig = _odd_figure()
    f = str(tmp_path / "b.png")
    kv.savePic(f, dpiQ=100, doTrim=False, saveFigure=fig)
    assert kv.picSz(f) == (100, 102)


@pytest.mark.parametrize("useFig", [False, True], ids=["plt", "saveFigure"])
def test_savePic_tight_bbox_even_parity(tmp_path, useFig):
    """[REGRESSION] doTrim=True (tight bbox) output has even dims on both paths."""
    fig = _odd_figure()
    f = str(tmp_path / "c.png")
    kv.savePic(f, dpiQ=100, doTrim=True, saveFigure=fig if useFig else None)
    Nx, Ny = kv.picSz(f)
    assert Nx % 2 == 0
    assert Ny % 2 == 0


def test_savePic_doClose_plt_path_closes_all(tmp_path):
    _odd_figure()
    _odd_figure()
    kv.savePic(str(tmp_path / "d.png"), dpiQ=50, doTrim=False, doClose=True)
    assert plt.get_fignums() == []


def test_savePic_doClose_figure_path_closes_only_that_figure(tmp_path):
    fig1 = _odd_figure()
    fig2 = _odd_figure()
    kv.savePic(str(tmp_path / "e.png"), dpiQ=50, doTrim=False, doClose=True,
               saveFigure=fig1)
    assert plt.get_fignums() == [fig2.number]


def test_savePic_no_close_keeps_figure(tmp_path):
    fig = _odd_figure()
    kv.savePic(str(tmp_path / "f.png"), dpiQ=50, doTrim=False, doClose=False)
    assert fig.number in plt.get_fignums()
    kv.savePic(str(tmp_path / "g.png"), dpiQ=50, doTrim=False, doClose=False,
               saveFigure=fig)
    assert fig.number in plt.get_fignums()


def test_savePic_eps(tmp_path):
    _odd_figure()
    f = tmp_path / "h.eps"
    kv.savePic(str(f), dpiQ=100, doTrim=False, doEps=True)
    data = f.read_bytes()
    assert len(data) > 0
    assert data[:4] == b'%!PS'


# ---------------------------------------------------------------------------
# kaiViz image helpers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("size,expected", [
    ((5, 7), (4, 6)),
    ((4, 7), (4, 6)),
    ((5, 4), (4, 4)),
    ((4, 4), (4, 4)),
    ((1, 1), (1, 1)),
    ((1, 5), (1, 5)),
])
def test_forceEvenSize(tmp_path, size, expected):
    f = str(tmp_path / "img.png")
    Image.new('RGB', size).save(f)
    before = (tmp_path / "img.png").read_bytes()
    kv.forceEvenSize(f)
    assert kv.picSz(f) == expected
    if expected == size:
        assert (tmp_path / "img.png").read_bytes() == before


def test_forceEvenSize_non_raster_and_missing(tmp_path):
    txt = tmp_path / "note.txt"
    txt.write_text("hi")
    kv.forceEvenSize(str(txt))
    assert txt.read_bytes() == b"hi"
    kv.forceEvenSize(str(tmp_path / "does_not_exist.png"))
    assert not (tmp_path / "does_not_exist.png").exists()


def _block_image(path):
    img = Image.new('RGB', (50, 40), (255, 255, 255))
    for x in range(10, 21):
        for y in range(5, 12):
            img.putpixel((x, y), (0, 0, 0))
    img.save(path)


@pytest.mark.parametrize("kwargs,expected", [
    (dict(bLenX=3, bLenY=2), (16, 10)),
    (dict(bLenX=3, bLenY=2, doEven=False), (17, 11)),
    (dict(bLenX=4), (18, 14)),
])
def test_trimFig_block(tmp_path, kwargs, expected):
    f = str(tmp_path / "blk.png")
    _block_image(f)
    kv.trimFig(f, **kwargs)
    assert kv.picSz(f) == expected


def test_trimFig_all_white(tmp_path):
    f = str(tmp_path / "white.png")
    Image.new('RGB', (9, 9), (255, 255, 255)).save(f)
    kv.trimFig(f, bLenX=1)
    assert kv.picSz(f) == (10, 10)


def test_trimFig_transparent_rgba(tmp_path):
    f = str(tmp_path / "rgba.png")
    img = Image.new('RGBA', (20, 20), (0, 0, 0, 0))
    img.putpixel((5, 5), (0, 0, 0, 255))
    img.save(f)
    kv.trimFig(f, bLenX=2)
    assert kv.picSz(f) == (4, 4)
    with Image.open(f) as out:
        assert out.mode == 'RGB'


def test_ShaveX_ShaveY_picSz(tmp_path):
    f = str(tmp_path / "s.png")
    Image.new('RGB', (5, 7)).save(f)
    assert kv.picSz(f) == (5, 7)
    kv.ShaveX(f)
    assert kv.picSz(f) == (4, 7)
    kv.ShaveY(f)
    assert kv.picSz(f) == (4, 6)

    g = str(tmp_path / "one.png")
    Image.new('RGB', (1, 1)).save(g)
    kv.ShaveX(g)
    kv.ShaveY(g)
    assert kv.picSz(g) == (1, 1)
