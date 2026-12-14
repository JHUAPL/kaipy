"""
Tests for kaipy.remix.dk (the "DK" ionospheric precipitation reader of a
split-apart Voltron run), exercised against the synthetic `dk_file` fixture.

DK convention (see kaipy.remix.dk): THETA_AXIS=1, PHI_AXIS=0, and the phi axis
is *not* closed in the file, so init_vars appends a duplicate first row;
global arrays therefore end up (NPHI+1, NTHETA), and one hemisphere is
(NPHI+1, NTHETA//2).
"""

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

from kaipy.remix import dk as dkmod
from kaipy.remix import _lazydata
from tests.conftest import (
    DK_NPHI, DK_NTHETA, dk_dataset, dk_grid,
)

NPHI_CLOSED = DK_NPHI + 1
NHALF = DK_NTHETA // 2
HEMI_SHAPE = (NPHI_CLOSED, NHALF)


def _closed(arr):
    """Append a duplicate of the first phi row (axis 0), as dk.init_vars does."""
    return np.concatenate([arr, arr[:1, :]], axis=0)


def _expected(name, step, hemisphere):
    """The hemisphere slice dk should produce for DK dataset `name`."""
    arr = _closed(dk_dataset(name, step))
    if hemisphere.upper() == 'NORTH':
        return arr[:, :NHALF]
    return arr[:, NHALF:][:, ::-1]


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close('all')


def test_construction_reads_no_data(dk_file):
    d = dkmod.dk(dk_file, 0)
    assert d.Initialized is False
    assert d.grid == {}
    # Key-name metadata only; no dataset has been read yet.
    assert d.ion._cache == {}
    assert 'Pedersen conductance' in d.ion
    assert 'X' in d.ion


def test_basic_flow_north_and_south(dk_file):
    d = dkmod.dk(dk_file, 0)
    d.init_vars()
    assert d.Initialized is True

    d.set_hemisphere('NORTH')
    for key in ('X', 'Y', 'R', 'THETA'):
        assert d[key].shape == HEMI_SHAPE
    X, Y = dk_grid()
    assert np.allclose(d['X'], _closed(X)[:, :NHALF])
    assert np.allclose(d['Y'], _closed(Y)[:, :NHALF])
    assert np.allclose(d['R'], np.sqrt(d['X'] ** 2 + d['Y'] ** 2))

    for name, key in (('sigmap', 'Pedersen conductance'),
                      ('sigmah', 'Hall conductance'),
                      ('energy', 'Average energy'),
                      ('flux', 'Number flux'),
                      ('potential', 'Potential'),
                      ('amtype', 'Auroral type')):
        got = d[name]
        assert got.shape == HEMI_SHAPE
        assert np.all(np.isfinite(got))
        assert np.allclose(got, _expected(key, 0, 'NORTH'))
    # FAC is stored along B; 'current' is upward=positive (north negated),
    # while the raw dataset keeps its stored sign
    assert np.allclose(d['current'], -_expected('Field-aligned current', 0, 'NORTH'))
    assert np.allclose(d['Field-aligned current'], _expected('Field-aligned current', 0, 'NORTH'))
    d.set_hemisphere('SOUTH')
    assert np.allclose(d['current'], _expected('Field-aligned current', 0, 'SOUTH'))
    d.set_hemisphere('NORTH')

    d.set_hemisphere('SOUTH')
    assert np.allclose(d['X'], _closed(X)[:, NHALF:][:, ::-1])
    assert np.allclose(d['sigmap'], _expected('Pedersen conductance', 0, 'SOUTH'))
    assert np.allclose(d['energy'], _expected('Average energy', 0, 'SOUTH'))

    # ...and back again, to make sure repeated set_hemisphere refreshes cleanly.
    d.set_hemisphere('north')
    assert np.allclose(d['sigmap'], _expected('Pedersen conductance', 0, 'NORTH'))


def test_phi_loop_is_closed(dk_file):
    d = dkmod.dk(dk_file, 0)
    d.init_vars()
    d.set_hemisphere('NORTH')
    assert np.allclose(d['X'][0, :], d['X'][-1, :])
    assert np.allclose(d['Y'][0, :], d['Y'][-1, :])
    assert np.allclose(d['sigmap'][0, :], d['sigmap'][-1, :])


def test_second_step_reinit(dk_file):
    d = dkmod.dk(dk_file, 1)
    d.init_vars()
    d.set_hemisphere('NORTH')
    assert np.allclose(d['sigmap'], _expected('Pedersen conductance', 1, 'NORTH'))
    # step 1 data differs from step 0 data
    assert not np.allclose(d['sigmap'], _expected('Pedersen conductance', 0, 'NORTH'))

    # calling init_vars() again must not error and must refresh cleanly
    d.init_vars(variables=['sigmap'])
    assert d.grid == {}
    d.set_hemisphere('SOUTH')
    assert np.allclose(d['sigmap'], _expected('Pedersen conductance', 1, 'SOUTH'))


def test_variables_restriction_and_on_demand_fetch(dk_file, monkeypatch):
    d = dkmod.dk(dk_file, 0)

    real_file = _lazydata.h5py.File
    calls = []

    def counting_file(*args, **kwargs):
        calls.append(args[0])
        return real_file(*args, **kwargs)

    monkeypatch.setattr(_lazydata.h5py, 'File', counting_file)

    d.init_vars(variables=['sigmap'])
    nopen_after_init = len(calls)
    assert nopen_after_init == 1  # single batched read
    d.set_hemisphere('NORTH')

    # Nothing beyond the grid + sigmap was read or populated.
    assert 'data' in d.variables['sigmap']
    assert 'data' not in d.variables['energy']
    assert 'data' not in d.variables['flux']
    assert set(d.ion._cache) == {'X', 'Y', 'Pedersen conductance'}
    assert len(calls) == nopen_after_init

    # ...but it is still reachable, fetched lazily on first touch.
    energy = d['energy']
    assert len(calls) == nopen_after_init + 1
    assert energy.shape == HEMI_SHAPE
    assert np.allclose(energy, _expected('Average energy', 0, 'NORTH'))
    assert 'Average energy' in d.ion._cache

    # Second touch is served from cache (no further file opens).
    _ = d['energy']
    assert len(calls) == nopen_after_init + 1

    # And the one-time global read is reused for the other hemisphere.
    d.set_hemisphere('SOUTH')
    assert np.allclose(d['energy'], _expected('Average energy', 0, 'SOUTH'))
    assert len(calls) == nopen_after_init + 1


def test_eflux_derived(dk_file):
    d = dkmod.dk(dk_file, 0)
    d.init_vars()
    d.set_hemisphere('NORTH')
    eflux = d['eflux']
    assert eflux.shape == HEMI_SHAPE
    assert np.all(np.isfinite(eflux))
    expected = (_expected('Average energy', 0, 'NORTH') *
                _expected('Number flux', 0, 'NORTH') * 1.6e-9)
    assert np.allclose(eflux, expected)


def test_eflux_derived_on_demand(dk_file):
    """eflux must also work when its prerequisites were not preloaded."""
    d = dkmod.dk(dk_file, 0)
    d.init_vars(variables=['sigmap'])
    d.set_hemisphere('SOUTH')
    eflux = d['eflux']
    expected = (_expected('Average energy', 0, 'SOUTH') *
                _expected('Number flux', 0, 'SOUTH') * 1.6e-9)
    assert np.allclose(eflux, expected)


def test_efield_and_joule(dk_file):
    d = dkmod.dk(dk_file, 0)
    d.init_vars()
    d.set_hemisphere('NORTH')

    etheta, ephi = d.efield()
    assert etheta.shape == HEMI_SHAPE
    assert ephi.shape == HEMI_SHAPE
    assert np.all(np.isfinite(etheta))
    assert np.all(np.isfinite(ephi))

    joule = d.joule()
    assert joule.shape == HEMI_SHAPE
    assert np.all(np.isfinite(joule))
    assert np.all(joule >= 0.)

    assert np.allclose(d['joule'], joule * 1.e3)


def test_joule_on_demand(dk_file):
    d = dkmod.dk(dk_file, 0)
    d.init_vars(variables=['sigmah'])
    d.set_hemisphere('NORTH')
    assert 'data' not in d.variables['potential']
    joule = d['joule']
    assert joule.shape == HEMI_SHAPE
    assert np.all(np.isfinite(joule))


def test_runtime_error_before_init(dk_file):
    d = dkmod.dk(dk_file, 0)
    with pytest.raises(RuntimeError):
        d['sigmap']
    with pytest.raises(RuntimeError):
        d.set_hemisphere('NORTH')
    with pytest.raises(RuntimeError):
        d.efield()
    with pytest.raises(RuntimeError):
        d.plot('sigmap')


def test_runtime_error_before_set_hemisphere(dk_file):
    d = dkmod.dk(dk_file, 0)
    d.init_vars()
    with pytest.raises(RuntimeError):
        d['sigmap']
    with pytest.raises(RuntimeError):
        d.efield()
    with pytest.raises(RuntimeError):
        d.plot('sigmap')


def test_bad_hemisphere(dk_file):
    d = dkmod.dk(dk_file, 0)
    d.init_vars()
    with pytest.raises(ValueError):
        d.set_hemisphere('EAST')


def test_unknown_variable_keyerror(dk_file):
    d = dkmod.dk(dk_file, 0)
    d.init_vars()
    d.set_hemisphere('NORTH')
    with pytest.raises(KeyError):
        d['not_a_variable']
    # A supported variable whose dataset is missing from the file also raises.
    d.add_variable('sigmah', source='No such dataset')
    with pytest.raises(KeyError):
        d['sigmah']


def test_lazy_mapping_missing_dataset_keyerror(dk_file):
    d = dkmod.dk(dk_file, 0)
    with pytest.raises(KeyError):
        d.ion['No such dataset']


def test_mapping_interface(dk_file):
    d = dkmod.dk(dk_file, 0)
    assert len(d) == 0  # nothing exposed before init/set_hemisphere
    assert 'sigmap' not in d
    d.init_vars()
    d.set_hemisphere('NORTH')
    assert 'sigmap' in d
    assert 'R' in d
    assert 'bogus' not in d
    assert set(['X', 'Y', 'R', 'THETA']).issubset(set(d))
    assert len(d) == 4 + len(d.variables)


@pytest.mark.parametrize('varname', ['sigmap', 'current', 'eflux', 'joule'])
def test_plot_smoke(dk_file, varname):
    d = dkmod.dk(dk_file, 0)
    d.init_vars()
    d.set_hemisphere('NORTH')
    plt.figure()
    ax = d.plot(varname, gs=None)
    assert isinstance(ax, plt.Axes)


def test_plot_hemisphere_kwarg(dk_file):
    d = dkmod.dk(dk_file, 0)
    d.init_vars()
    plt.figure()
    ax = d.plot('sigmap', gs=None, hemisphere='SOUTH')
    assert isinstance(ax, plt.Axes)
    assert np.allclose(d['sigmap'], _expected('Pedersen conductance', 0, 'SOUTH'))


def test_plot_mono_diffuse(dk_file):
    d = dkmod.dk(dk_file, 0)
    d.init_vars()
    d.set_hemisphere('NORTH')
    plt.figure()
    ax = d.plot('energy', gs=None, doMNDF=True)
    assert isinstance(ax, plt.Axes)
    # doMNDF must not corrupt the stored data
    assert np.allclose(d['energy'], _expected('Average energy', 0, 'NORTH'))
