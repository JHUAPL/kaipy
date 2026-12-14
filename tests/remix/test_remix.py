import pytest
import numpy as np
from kaipy.remix import remix
from tests.conftest import Nlat, Nlon

def test_remix_initialization(mix_file):
    r = remix.remix(mix_file, 0)
    assert r.ion is not None
    assert r.Initialized is False

def test_init_vars(mix_file):
    r = remix.remix(mix_file, 0)
    r.init_vars('north')
    assert r.Initialized is True
    assert 'potential' in r.variables
    assert 'current' in r.variables

def test_get_spherical(mix_file):
    r = remix.remix(mix_file, 0)
    x = np.array([[1, 2], [3, 4]])
    y = np.array([[5, 6], [7, 8]])
    r, theta = r.get_spherical(x, y)
    assert r.shape == x.shape
    assert theta.shape == y.shape

def test_distance(mix_file):
    r = remix.remix(mix_file, 0)
    p0 = (0, 0, 0)
    p1 = (1, 1, 1)
    dist = r.distance(p0, p1)
    assert dist == pytest.approx(np.sqrt(3))

def test_calcFaceAreas(mix_file):
    r = remix.remix(mix_file, 0)
    x = r.ion['X']
    y = r.ion['Y']
    areas = r.calcFaceAreas(x, y)
    assert areas.shape == (Nlat, Nlon)
    assert areas[0, 0] == pytest.approx(2.658e-6,rel=1e-3)

def test_efieldmix_file(mix_file):
    r = remix.remix(mix_file, 0)
    r.init_vars('north')
    etheta, ephi = r.efield()
    assert etheta.shape == r.variables['potential']['data'].shape
    assert ephi.shape == r.variables['potential']['data'].shape

def test_joule(mix_file):
    r = remix.remix(mix_file, 0)
    r.init_vars('north')
    joule = r.joule()
    assert joule.shape == r.variables['sigmap']['data'].shape

def test_cartesianCellCenters(mix_file):
    r = remix.remix(mix_file, 0)
    r.init_vars('north')
    xc, yc, theta, phi = r.cartesianCellCenters()
    assert xc.shape == r.variables['potential']['data'].shape
    assert yc.shape == r.variables['potential']['data'].shape
    assert theta.shape == r.variables['potential']['data'].shape
    assert phi.shape == r.variables['potential']['data'].shape

def test_hCurrents(mix_file):
    r = remix.remix(mix_file, 0)
    r.init_vars('north')
    xc, yc, theta, phi, dtheta, dphi, Jh_theta, Jh_phi, Jp_theta, Jp_phi, cosDipAngle = r.hCurrents()
    assert Jh_theta.shape == r.variables['potential']['data'].shape
    assert Jh_phi.shape == r.variables['potential']['data'].shape

def test_dB(mix_file):
    r = remix.remix(mix_file, 0)
    r.init_vars('north')
    xyz = np.array([[1, 1, 1], [2, 2, 2]])
    dBr, dBtheta, dBphi = r.dB(xyz)
    assert dBr.shape == (1,1,2)
    assert dBtheta.shape == (1,1,2)
    assert dBphi.shape == (1,1,2)

def test_BSFluxTubeInt(mix_file):
    r = remix.remix(mix_file, 0)
    r.init_vars('north')
    xyz = np.array([[1, 1, 1], [2, 2, 2]])
    intx, inty, intz = r.BSFluxTubeInt(xyz, Rinner=2.0)
    assert intx.shape == (Nlat, Nlon, 2)
    assert inty.shape == (Nlat, Nlon, 2)
    assert intz.shape == (Nlat, Nlon, 2)

def test_BSFluxTubeInt_finite_beyond_field_line_apex(mix_file):
    # With Rinner=2.5, footpoints poleward of ~39 deg colatitude have dipole
    # field lines that peak below Rinner; those segments must be dropped,
    # not turn the whole integral into NaN.
    r = remix.remix(mix_file, 0)
    r.init_vars('north')
    xyz = np.array([[1, 1, 1], [2, 2, 2]])
    intx, inty, intz = r.BSFluxTubeInt(xyz, Rinner=2.5)
    assert np.all(np.isfinite(intx))
    assert np.all(np.isfinite(inty))
    assert np.all(np.isfinite(intz))


def test_cached_data_is_read_only(mix_file):
    r = remix.remix(mix_file, 0)
    r.init_vars('north')
    assert not r.ion['Potential NORTH'].flags.writeable
    assert not r.ion['X'].flags.writeable
    with pytest.raises(ValueError):
        r.variables['sigmap']['data'][0, 0] = 1.


def test_plot_doMNDF_does_not_modify_data(mix_file):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    r = remix.remix(mix_file, 0)
    # Nonzero energy (amtype is all 0 in the fixture, i.e. all "diffuse", so
    # doMNDF sign-flips every cell of the plotted copy).
    r.ion._store('Average energy NORTH', np.full((Nlat, Nlon), 5.))
    r.init_vars('north')
    plt.figure()
    r.plot('energy', doMNDF=True)
    plt.close('all')
    assert np.all(r.ion['Average energy NORTH'] == 5.)
    assert np.all(r.variables['energy']['data'] == 5.)


def test_calcFaceAreas_matches_reference(mix_file):
    r = remix.remix(mix_file, 0)
    x, y = r.ion['X'], r.ion['Y']
    # Reference: the original per-cell loop implementation.
    z = np.sqrt(1.0 - x ** 2 - y ** 2)
    nLon, nLat = x.shape[0] - 1, x.shape[1] - 1
    expected = np.zeros((nLon, nLat))
    for i in range(nLon):
        for j in range(nLat):
            p00 = (x[i, j], y[i, j], z[i, j])
            p01 = (x[i, j + 1], y[i, j + 1], z[i, j + 1])
            p10 = (x[i + 1, j], y[i + 1, j], z[i + 1, j])
            p11 = (x[i + 1, j + 1], y[i + 1, j + 1], z[i + 1, j + 1])
            left, right = r.distance(p00, p01), r.distance(p10, p11)
            top, bot = r.distance(p01, p11), r.distance(p00, p10)
            expected[i, j] = 0.5 * (left + right) * 0.5 * (top + bot)
    assert np.allclose(r.calcFaceAreas(x, y), expected)


def _store_north_currents(r):
    """Give the fixture's all-zero NORTH Step nonzero potential/FAC/conductances."""
    lat, lon = np.meshgrid(np.arange(Nlat), np.radians(np.arange(Nlon)), indexing='ij')
    r.ion._store('Potential NORTH', 50. * np.sin(lon) * lat / Nlat)
    r.ion._store('Field-aligned current NORTH', np.cos(lon) * lat / Nlat)
    r.ion._store('Pedersen conductance NORTH', np.full((Nlat, Nlon), 5.))
    r.ion._store('Hall conductance NORTH', np.full((Nlat, Nlon), 10.))


def test_dB_restores_selected_hemisphere(mix_file):
    r = remix.remix(mix_file, 0)
    _store_north_currents(r)
    r.init_vars('south', sliced='pot')
    r.dB(np.array([[0.1, 0.2, 1.1]]), hallOnly=False)
    # dB uses the northern currents internally but must leave the caller's
    # SOUTH selection in place.
    assert np.array_equal(r.variables['potential']['data'], r.ion['Potential SOUTH'][:, ::-1])


@pytest.mark.parametrize('hallOnly', [True, False])
def test_dB_chunking_matches_single_pass(mix_file, hallOnly):
    r = remix.remix(mix_file, 0)
    _store_north_currents(r)
    xyz = np.array([[0.1, 0.2, 1.1], [0.3, -0.1, 1.05], [-0.4, 0.2, 1.2], [0.0, 0.5, 1.3]])
    single = r.dB(xyz, hallOnly=hallOnly)
    chunked = r.dB(xyz, hallOnly=hallOnly, maxChunkBytes=1)  # one point per chunk
    assert np.any(single[0] != 0.)
    for a, b in zip(single, chunked):
        assert a.shape == (1, 1, len(xyz))
        assert np.allclose(a, b)


def test_errors_raise_instead_of_exiting(mix_file):
    import matplotlib
    matplotlib.use('Agg')
    r = remix.remix(mix_file, 0)
    with pytest.raises(RuntimeError):
        r.plot('potential')
    with pytest.raises(RuntimeError):
        r.efield()
    with pytest.raises(ValueError):
        r.dB(np.zeros(3))


def test_construction_does_not_open_file(tmpdir):
    # Nothing is read until data is first needed.
    r = remix.remix(str(tmpdir.join('missing.mix.h5')), 0)
    assert r.Initialized is False


def test_lazy_single_key_read_is_read_only(mix_file):
    r = remix.remix(mix_file, 0)
    assert not r.ion['RCM beta NORTH'].flags.writeable
