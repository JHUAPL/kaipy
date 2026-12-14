"""
Tests for kaipy.remix.volt (the "Volt" potential/FAC reader of a split-apart
Voltron run), exercised against the synthetic `volt_file` fixtures.

Volt convention (see kaipy.remix.volt): THETA_AXIS=1, PHI_AXIS=0, and the phi
axis is already closed in the file, so global arrays keep their on-disk shape
(NPHI, NTHETA) and one hemisphere is (NPHI, NTHETA//2).  The FAC lives one
group deeper, at 'Step#N/TubeShell/J11i'.
"""

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

from kaipy.remix import volt as voltmod
from kaipy.remix import _lazydata
from tests.conftest import (
    VOLT_NPHI, VOLT_NTHETA, volt_dataset, volt_grid,
)

NHALF = VOLT_NTHETA // 2
HEMI_SHAPE = (VOLT_NPHI, NHALF)


def _expected(name, step, hemisphere):
    """The hemisphere slice volt should produce for Volt dataset `name`."""
    arr = volt_dataset(name, step)
    if hemisphere.upper() == 'NORTH':
        return arr[:, :NHALF]
    return arr[:, NHALF:][:, ::-1]


def _expected_current(step, hemisphere):
    """volt's 'current': J11i (stored along B) as upward=positive, i.e. negated in the north."""
    sign = -1. if hemisphere.upper() == 'NORTH' else 1.
    return sign * _expected('J11i', step, hemisphere)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close('all')


def test_construction_reads_no_data(volt_file):
    v = voltmod.volt(volt_file, 0)
    assert v.Initialized is False
    assert v.grid == {}
    assert v.ion._cache == {}
    # Step-level and nested TubeShell keys are both discoverable, cheaply.
    assert 'Potential_total' in v.ion
    assert 'J11i' in v.ion
    assert 'X' in v.ion
    assert 'TubeShell' not in v.ion._step_keys


def test_basic_flow_north_and_south(volt_file):
    v = voltmod.volt(volt_file, 0)
    v.init_vars()
    assert v.Initialized is True

    v.set_hemisphere('NORTH')
    for key in ('X', 'Y', 'R', 'THETA'):
        assert v[key].shape == HEMI_SHAPE
    X, Y = volt_grid()
    assert np.allclose(v['X'], X[:, :NHALF])
    assert np.allclose(v['Y'], Y[:, :NHALF])
    assert np.allclose(v['R'], np.sqrt(v['X'] ** 2 + v['Y'] ** 2))

    for name, key in (('potential', 'Potential_total'),
                      ('sigmap', 'Pedersen conductance'),
                      ('sigmah', 'Hall conductance')):
        got = v[name]
        assert got.shape == HEMI_SHAPE
        assert np.all(np.isfinite(got))
        assert np.allclose(got, _expected(key, 0, 'NORTH'))
    assert np.allclose(v['current'], _expected_current(0, 'NORTH'))
    # the raw dataset keeps its stored (along-B) sign
    assert np.allclose(v['J11i'], _expected('J11i', 0, 'NORTH'))

    v.set_hemisphere('SOUTH')
    assert np.allclose(v['X'], X[:, NHALF:][:, ::-1])
    assert np.allclose(v['current'], _expected_current(0, 'SOUTH'))
    assert np.allclose(v['sigmap'], _expected('Pedersen conductance', 0, 'SOUTH'))

    v.set_hemisphere('north')
    assert np.allclose(v['current'], _expected_current(0, 'NORTH'))


def test_potential_key_resolution(volt_file, volt_file_base):
    v = voltmod.volt(volt_file, 0)
    v.init_vars()
    assert v._potential_key == 'Potential_total'
    v.set_hemisphere('NORTH')
    assert np.allclose(v['potential'], _expected('Potential_total', 0, 'NORTH'))

    # 'Potential_base' is preferred when present.
    vb = voltmod.volt(volt_file_base, 0)
    vb.init_vars()
    assert vb._potential_key == 'Potential_base'
    vb.set_hemisphere('NORTH')
    assert np.allclose(vb['potential'], _expected('Potential_base', 0, 'NORTH'))


def test_second_step_reinit(volt_file):
    v = voltmod.volt(volt_file, 1)
    v.init_vars()
    v.set_hemisphere('NORTH')
    assert np.allclose(v['current'], _expected_current(1, 'NORTH'))
    assert not np.allclose(v['current'], _expected_current(0, 'NORTH'))

    v.init_vars(variables=['current'])
    assert v.grid == {}
    v.set_hemisphere('SOUTH')
    assert np.allclose(v['current'], _expected_current(1, 'SOUTH'))


def test_variables_restriction_and_on_demand_fetch(volt_file, monkeypatch):
    v = voltmod.volt(volt_file, 0)

    real_file = _lazydata.h5py.File
    calls = []

    def counting_file(*args, **kwargs):
        calls.append(args[0])
        return real_file(*args, **kwargs)

    monkeypatch.setattr(_lazydata.h5py, 'File', counting_file)

    v.init_vars(variables=['sigmap'])
    nopen_after_init = len(calls)
    assert nopen_after_init == 1  # single batched read
    v.set_hemisphere('NORTH')

    assert 'data' in v.variables['sigmap']
    assert 'data' not in v.variables['current']
    assert 'data' not in v.variables['potential']
    # Z is read with X, Y to normalize the grid to the unit sphere
    assert set(v.ion._cache) == {'X', 'Y', 'Z', 'Pedersen conductance'}
    assert len(calls) == nopen_after_init

    current = v['current']
    assert len(calls) == nopen_after_init + 1
    assert current.shape == HEMI_SHAPE
    assert np.allclose(current, _expected_current(0, 'NORTH'))
    assert 'J11i' in v.ion._cache

    _ = v['current']
    assert len(calls) == nopen_after_init + 1

    v.set_hemisphere('SOUTH')
    assert np.allclose(v['current'], _expected_current(0, 'SOUTH'))
    assert len(calls) == nopen_after_init + 1


def test_efield_and_joule(volt_file):
    v = voltmod.volt(volt_file, 0)
    v.init_vars()
    v.set_hemisphere('NORTH')

    etheta, ephi = v.efield()
    assert etheta.shape == HEMI_SHAPE
    assert ephi.shape == HEMI_SHAPE
    assert np.all(np.isfinite(etheta))
    assert np.all(np.isfinite(ephi))

    joule = v.joule()
    assert joule.shape == HEMI_SHAPE
    assert np.all(np.isfinite(joule))
    assert np.all(joule >= 0.)

    assert np.allclose(v['joule'], joule * 1.e3)


def test_joule_on_demand(volt_file):
    """joule must pull its prerequisites itself when not preloaded."""
    v = voltmod.volt(volt_file, 0)
    v.init_vars(variables=['current'])
    v.set_hemisphere('SOUTH')
    assert 'data' not in v.variables['potential']
    assert 'data' not in v.variables['sigmap']
    joule = v['joule']
    assert joule.shape == HEMI_SHAPE
    assert np.all(np.isfinite(joule))


def test_joule_requested_pulls_prereqs(volt_file):
    v = voltmod.volt(volt_file, 0)
    v.init_vars(variables=['joule'])
    v.set_hemisphere('NORTH')
    # init_vars expands 'joule' to also load potential and sigmap
    assert 'data' in v.variables['potential']
    assert 'data' in v.variables['sigmap']
    assert np.all(np.isfinite(v['joule']))


def test_runtime_error_before_init(volt_file):
    v = voltmod.volt(volt_file, 0)
    with pytest.raises(RuntimeError):
        v['potential']
    with pytest.raises(RuntimeError):
        v.set_hemisphere('NORTH')
    with pytest.raises(RuntimeError):
        v.efield()
    with pytest.raises(RuntimeError):
        v.plot('potential')


def test_runtime_error_before_set_hemisphere(volt_file):
    v = voltmod.volt(volt_file, 0)
    v.init_vars()
    with pytest.raises(RuntimeError):
        v['potential']
    with pytest.raises(RuntimeError):
        v.efield()
    with pytest.raises(RuntimeError):
        v.plot('potential')


def test_bad_hemisphere(volt_file):
    v = voltmod.volt(volt_file, 0)
    v.init_vars()
    with pytest.raises(ValueError):
        v.set_hemisphere('WEST')


def test_unknown_variable_keyerror(volt_file):
    v = voltmod.volt(volt_file, 0)
    v.init_vars()
    v.set_hemisphere('NORTH')
    with pytest.raises(KeyError):
        v['not_a_variable']


def test_missing_optional_sigmah(volt_file_base):
    """'Hall conductance' is optional; asking for it anyway raises KeyError."""
    v = voltmod.volt(volt_file_base, 0)
    v.init_vars()  # must not blow up even though sigmah is absent
    v.set_hemisphere('NORTH')
    assert 'data' not in v.variables['sigmah']
    with pytest.raises(KeyError):
        v['sigmah']
    # the fields that *are* present still work
    assert np.allclose(v['sigmap'], _expected('Pedersen conductance', 0, 'NORTH'))


def test_lazy_mapping_missing_dataset_keyerror(volt_file):
    v = voltmod.volt(volt_file, 0)
    with pytest.raises(KeyError):
        v.ion['No such dataset']


def test_mapping_interface(volt_file):
    v = voltmod.volt(volt_file, 0)
    assert len(v) == 0
    assert 'potential' not in v
    v.init_vars()
    v.set_hemisphere('NORTH')
    assert 'potential' in v
    assert 'THETA' in v
    assert 'bogus' not in v
    assert set(['X', 'Y', 'R', 'THETA']).issubset(set(v))
    assert len(v) == 4 + len(v.variables)


def test_get_spherical_shapes(volt_file):
    v = voltmod.volt(volt_file, 0)
    X, Y = volt_grid()
    r, theta = v.get_spherical(X, Y)
    assert r.shape == X.shape
    assert theta.shape == Y.shape
    assert np.allclose(r, np.sqrt(X ** 2 + Y ** 2))


@pytest.mark.parametrize('varname', ['potential', 'current', 'sigmap', 'joule'])
def test_plot_smoke(volt_file, varname):
    v = voltmod.volt(volt_file, 0)
    v.init_vars()
    v.set_hemisphere('NORTH')
    plt.figure()
    ax = v.plot(varname, gs=None)
    assert isinstance(ax, plt.Axes)


def test_plot_hemisphere_kwarg(volt_file):
    v = voltmod.volt(volt_file, 0)
    v.init_vars()
    plt.figure()
    ax = v.plot('current', gs=None, hemisphere='SOUTH')
    assert isinstance(ax, plt.Axes)
    assert np.allclose(v['current'], _expected_current(0, 'SOUTH'))
