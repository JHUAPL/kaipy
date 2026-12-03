"""Tests for kaipy/scripts/postproc/gic_proxy.py.

bezpy and geopandas are not installed in the test environments, so a
module-scoped fixture injects lightweight stub modules into sys.modules
before importing gic_proxy and removes them again on teardown.
cartopy, shapely, xarray and pandas are the real packages.
"""
import importlib
import inspect
import os
import sys
import types

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

import h5py
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, MultiLineString

MODNAME = 'kaipy.scripts.postproc.gic_proxy'
STUB_NAMES = ('bezpy', 'bezpy.mt', 'bezpy.tl', 'geopandas')

NSTEPS = 12
COLAT_DEG = [40., 50., 60.]
LON_DEG = [10., 100., 190., 280.]
SITES = [('A', 45., -100.), ('B', 40., -90.)]
PERIODS = [10., 20.]
COMPS = ['ZXX', 'ZXY', 'ZYX', 'ZYY']


# --------------------------------------------------------------------------
# Stub classes (module level so pandas pickles of them round-trip)
# --------------------------------------------------------------------------
class StubSite3d:
    convolve_calls = []

    def __init__(self, name):
        self.name = name
        self.resistivity_calls = 0

    def calc_resisitivity(self):
        self.resistivity_calls += 1

    def convolve_fft(self, bx, by, dt=60):
        StubSite3d.convolve_calls.append(dt)
        return 2 * np.asarray(bx), -np.asarray(by)


class StubTransmissionLine:
    def __init__(self, row):
        self.length = float(row['geometry'].length)
        self.delaunay_calls = []

    def set_delaunay_weights(self, xys, use_gnomic=False):
        self.delaunay_calls.append((xys, use_gnomic))

    def calc_voltages(self, e, how='delaunay'):
        assert how == 'delaunay'
        return np.full(e.shape[0], self.length)


def _no_read_file(*args, **kwargs):
    raise AssertionError("geopandas.read_file must be replaced per test")


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------
@pytest.fixture(scope='module')
def gic():
    with pytest.MonkeyPatch.context() as mp:
        bezpy = types.ModuleType('bezpy')
        mt = types.ModuleType('bezpy.mt')
        tl = types.ModuleType('bezpy.tl')
        gpd = types.ModuleType('geopandas')
        mt.Site3d = StubSite3d
        tl.TransmissionLine = StubTransmissionLine
        bezpy.mt = mt
        bezpy.tl = tl
        gpd.read_file = _no_read_file
        for name, mod in zip(STUB_NAMES, (bezpy, mt, tl, gpd)):
            mp.setitem(sys.modules, name, mod)
        mp.delitem(sys.modules, MODNAME, raising=False)
        mod = importlib.import_module(MODNAME)
        try:
            yield mod
        finally:
            sys.modules.pop(MODNAME, None)
            parent = sys.modules.get('kaipy.scripts.postproc')
            if parent is not None and getattr(parent, 'gic_proxy', None) is mod:
                delattr(parent, 'gic_proxy')
    for name in STUB_NAMES:
        assert name not in sys.modules


@pytest.fixture(autouse=True)
def _close_figs():
    yield
    plt.close('all')


@pytest.fixture(autouse=True)
def _reset_stub_state():
    StubSite3d.convolve_calls = []
    yield


def write_deltab(path, nsteps=NSTEPS):
    colat, lon = np.meshgrid(np.deg2rad(COLAT_DEG), np.deg2rad(LON_DEG), indexing='ij')
    with h5py.File(path, 'w') as f:
        f.create_dataset('Thetacc', data=colat[np.newaxis, ...])
        f.create_dataset('Phicc', data=lon[np.newaxis, ...])
        shape = (1, len(COLAT_DEG), len(LON_DEG))
        for i in range(nsteps):
            grp = f.create_group(f'Step#{i}')
            grp.attrs['MJD'] = 57098.0 + i / 1440.0
            grp.create_dataset('dBr', data=np.full(shape, 1.0 * i))
            grp.create_dataset('dBt', data=np.full(shape, 2.0 * i))
            grp.create_dataset('dBp', data=np.full(shape, 3.0 * i))
    return str(path)


def write_impedance(path, header_lines=13):
    with open(path, 'w') as f:
        for h in range(header_lines):
            f.write(f'# header line {h}\n')
        for name, lat, lon in SITES:
            for ip, per in enumerate(PERIODS):
                for ic, comp in enumerate(COMPS):
                    f.write(f'{per} {name} {lat} {lon} 0 0 0 {comp} {ic+1+ip*10} {-(ic+1)}\n')
    return str(path)


def lines_frame():
    return pd.DataFrame({
        'geometry': [LineString([(0, 0), (3, 4)]),
                     MultiLineString([[(0, 0), (0, 2)], [(5, 5), (6, 6)]]),
                     LineString([(0, 0), (1, 0)]),
                     LineString([(0, 0), (1, 0)])],
        'VOLTAGE': [345., 500., 1000., 100.],
    })


class ReadFileRecorder:
    def __init__(self, frame_factory=lines_frame):
        self.calls = []
        self.frame_factory = frame_factory

    def __call__(self, path, *args, **kwargs):
        self.calls.append(path)
        return self.frame_factory()


def manual_lines_df():
    """Equivalent of the fallback output, built without get_transmission_lines."""
    geoms = [LineString([(-100, 45), (-97, 49)]), LineString([(-92, 40), (-92, 42)])]
    df = pd.DataFrame({'geometry': geoms, 'VOLTAGE': [345., 500.]})
    df['obj'] = df.apply(StubTransmissionLine, axis=1)
    df['length'] = df.obj.apply(lambda x: x.length)
    return df


@pytest.fixture(scope='module')
def pipeline(gic, tmp_path_factory):
    d = tmp_path_factory.mktemp('gicpipe')
    ds = gic.read_mage(write_deltab(d / 'msphere.deltab.h5'))
    write_impedance(d / 'imp.dat')
    sites, xy = gic.load_bezpy_cache(str(d), 'imp.dat')
    mapping = gic.create_impedance_mapping(sites, ds)
    ds_e = gic.calc_e(mapping, ds, sites)
    df = manual_lines_df()
    ds_v = gic.calc_voltages(df, ds_e)
    return dict(ds=ds_v, site_xys=xy, df=df, sites=sites)


# --------------------------------------------------------------------------
# main() helpers
# --------------------------------------------------------------------------
class SavefigRecorder:
    def __init__(self):
        self.paths = []

    def __call__(self, path, *args, **kwargs):
        self.paths.append(str(path))
        with open(path, 'wb'):
            pass


@pytest.fixture
def run_main(gic, pipeline, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    gen_calls = []

    def fake_generate_gic(**kwargs):
        gen_calls.append(kwargs)
        return pipeline['ds'], {'site_xys': pipeline['site_xys'],
                                'transmission_df': pipeline['df'],
                                'model_sites_sorted': pipeline['sites']}

    monkeypatch.setattr(gic, 'generate_gic', fake_generate_gic)
    monkeypatch.setattr(gic, 'prep_plot_objects', lambda: {})
    monkeypatch.setattr(gic, 'setup_axes', lambda *a, **k: None)

    bz = str(tmp_path / 'bz')

    def _run(*extra, real_savefig=False):
        rec = SavefigRecorder()
        if not real_savefig:
            monkeypatch.setattr(gic.plt, 'savefig', rec)
        monkeypatch.setattr(sys, 'argv', ['gic', '-d', str(tmp_path), '-bp', bz, *extra])
        gic.main()
        return rec

    _run.tmp = str(tmp_path)
    _run.bz = bz
    _run.gen_calls = gen_calls
    return _run


def frame_paths(tmp, nums, odir='vidGIC', pn='gicsummary'):
    return [os.path.join(tmp, odir, f'{pn}.{n:04d}.png') for n in nums]


# --------------------------------------------------------------------------
# 1-3: import + parser
# --------------------------------------------------------------------------
def test_module_imports_without_ipython(gic):
    src = inspect.getsource(gic)
    assert 'IPython' not in src
    assert "mpl.rc('animation'" not in src
    assert sys.modules['bezpy'].mt.Site3d is StubSite3d


def test_parser_defaults(gic, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = gic.create_command_line_parser().parse_args([])
    cwd = os.getcwd()
    assert args.nS == 0
    assert args.nE == -1
    assert args.o == 'vidGIC'
    assert args.id == 'msphere'
    assert args.pn == 'gicsummary'
    assert args.title is None
    assert args.d == cwd
    assert args.bp == os.path.join(cwd, 'bezpy-data')
    assert args.bnorm == [1.0, 1000.0]
    assert args.enorm == [1.0, 1000.0]
    assert args.inorm == [0.1, 10.0]
    # The norm flags must take two float values
    actions = {a.dest: a for a in gic.create_command_line_parser()._actions}
    for dest in ('bnorm', 'enorm', 'inorm'):
        assert actions[dest].nargs == 2
        assert actions[dest].type is float
    assert actions['bnorm'].metavar == ('bmin', 'bmax')
    assert actions['enorm'].metavar == ('emin', 'emax')
    assert actions['inorm'].metavar == ('imin', 'imax')


def test_parser_two_float_norms(gic):
    parser = gic.create_command_line_parser()
    args = parser.parse_args(['-bnorm', '2', '500', '-enorm', '1e-1', '1e2',
                              '-inorm', '0.5', '5', '-nS', '1', '-nE', '3'])
    assert args.bnorm == [2.0, 500.0]
    assert args.enorm == [0.1, 100.0]
    assert args.inorm == [0.5, 5.0]
    for v in args.bnorm + args.enorm + args.inorm:
        assert isinstance(v, float)
    assert args.nS == 1
    assert args.nE == 3


@pytest.mark.parametrize('argv', [['-bnorm', '2'], ['-bnorm', 'a', 'b']])
def test_parser_bad_norms_exit(gic, argv):
    with pytest.raises(SystemExit) as exc:
        gic.create_command_line_parser().parse_args(argv)
    assert exc.value.code == 2


# --------------------------------------------------------------------------
# 4-8: main()
# --------------------------------------------------------------------------
def test_main_default_nE_runs_to_last_step(run_main):
    os.makedirs(os.path.join(run_main.tmp, 'vidGIC'))
    rec = run_main('-nS', '10')
    assert rec.paths == frame_paths(run_main.tmp, [10, 11])


def test_main_clamps_large_nE(run_main):
    os.makedirs(os.path.join(run_main.tmp, 'vidGIC'))
    rec = run_main('-nS', '10', '-nE', '999')
    assert rec.paths == frame_paths(run_main.tmp, [10, 11])


def test_main_small_nE(run_main):
    os.makedirs(os.path.join(run_main.tmp, 'vidGIC'))
    rec = run_main('-nE', '2')
    assert rec.paths == frame_paths(run_main.tmp, [0, 1])


def test_main_empty_range(run_main):
    os.makedirs(os.path.join(run_main.tmp, 'vidGIC'))
    rec = run_main('-nS', '11', '-nE', '11')
    assert rec.paths == []


def test_main_creates_output_dir_real_savefig(run_main):
    out = os.path.join(run_main.tmp, 'out2')
    assert not os.path.exists(out)
    run_main('-nS', '11', '-nE', '12', '-o', 'out2', '-pn', 'x', real_savefig=True)
    assert os.path.isdir(out)
    png = os.path.join(out, 'x.0011.png')
    assert os.path.isfile(png)
    assert os.path.getsize(png) > 0
    with open(png, 'rb') as f:
        assert f.read(8) == b'\x89PNG\r\n\x1a\n'
    # Second run with the directory already present must not raise
    rec = run_main('-nS', '11', '-o', 'out2', '-pn', 'x')
    assert rec.paths == [png]


def test_main_creates_output_dir_recorder(run_main):
    out = os.path.join(run_main.tmp, 'out2')
    assert not os.path.exists(out)
    rec = run_main('-nS', '11', '-nE', '12', '-o', 'out2', '-pn', 'x')
    assert os.path.isdir(out)
    assert rec.paths == [os.path.join(out, 'x.0011.png')]


def test_main_closes_figures(run_main):
    os.makedirs(os.path.join(run_main.tmp, 'vidGIC'))
    plt.close('all')
    rec = run_main('-nE', '2')
    assert len(rec.paths) == 2
    assert plt.get_fignums() == []


def _wrap_plot_quantity(gic, monkeypatch):
    calls = []
    real = gic.plot_quantity

    def wrapper(ax, ds, transmission_df, grid, **kwargs):
        calls.append(dict(ax=ax, **kwargs))
        return real(ax, ds, transmission_df, grid, **kwargs)

    monkeypatch.setattr(gic, 'plot_quantity', wrapper)
    return calls


def _norm_bounds(n):
    assert isinstance(n, mcolors.LogNorm)
    return (n.vmin, n.vmax)


def test_main_forwards_default_norms_and_paths(gic, run_main, monkeypatch):
    os.makedirs(os.path.join(run_main.tmp, 'vidGIC'))
    calls = _wrap_plot_quantity(gic, monkeypatch)
    run_main('-nS', '11', '-nE', '12')
    assert [c['quantity'] for c in calls[:3]] == ['B', 'E', 'I']
    assert _norm_bounds(calls[0]['B_norm']) == (1.0, 1000.0)
    assert _norm_bounds(calls[1]['E_norm']) == (1.0, 1000.0)
    assert _norm_bounds(calls[2]['I_norm']) == (0.1, 10.0)
    assert len(run_main.gen_calls) == 1
    kw = run_main.gen_calls[0]
    assert kw['mageDataPath'] == run_main.tmp
    assert kw['mageRunID'] == 'msphere'
    assert kw['bezpyDataPath'] == run_main.bz


def test_main_forwards_custom_norms_id_title(gic, run_main, monkeypatch):
    os.makedirs(os.path.join(run_main.tmp, 'vidGIC'))
    calls = _wrap_plot_quantity(gic, monkeypatch)
    run_main('-nS', '11', '-nE', '12', '-bnorm', '2', '500', '-enorm', '3', '30',
             '-inorm', '0.5', '5', '-id', 'myrun', '-title', 'T')
    assert _norm_bounds(calls[0]['B_norm']) == (2.0, 500.0)
    assert _norm_bounds(calls[1]['E_norm']) == (3.0, 30.0)
    assert _norm_bounds(calls[2]['I_norm']) == (0.5, 5.0)
    assert run_main.gen_calls[0]['mageRunID'] == 'myrun'
    assert calls[0]['ax'].get_title().startswith('T\n')
    assert calls[0]['ax'].get_title() == 'T\n2015/03/17 00:11'


# --------------------------------------------------------------------------
# 9: get_transmission_lines fallback + cache
# --------------------------------------------------------------------------
def test_get_transmission_lines_fallback_and_cache(gic, tmp_path, monkeypatch):
    bz = tmp_path / 'bz'
    cwd = tmp_path / 'cwd'
    bz.mkdir()
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    rf = ReadFileRecorder()
    monkeypatch.setattr(gic.gpd, 'read_file', rf)
    xy = np.array([[-100., 45.], [-90., 40.]])

    df = gic.get_transmission_lines(str(bz), site_xys=xy)
    assert rf.calls == [os.path.join(str(bz), 'Electric_Power_Transmission_Lines.shp')]
    assert len(df) == 2
    assert df['VOLTAGE'].tolist() == [345., 500.]
    assert all(g.geom_type == 'LineString' for g in df['geometry'])
    assert list(df['geometry'].iloc[1].coords) == [(0., 0.), (0., 2.)]
    assert df['length'].tolist() == [5.0, 2.0]
    for obj in df.obj:
        assert len(obj.delaunay_calls) == 1
        xys, gnomic = obj.delaunay_calls[0]
        assert xys is xy
        assert gnomic is False
    assert os.listdir(bz) == ['transmission_line_objects.pkl']
    assert os.listdir(cwd) == []

    # Second call: loaded from the pickle, read_file not called again
    df2 = gic.get_transmission_lines(str(bz))
    assert len(rf.calls) == 1
    assert len(df2) == 2
    assert df2['length'].tolist() == [5.0, 2.0]

    # Custom pickle filename is written into the bezpy dir
    gic.get_transmission_lines(str(bz), transmission_file='custom.pkl', site_xys=xy)
    assert len(rf.calls) == 2
    assert os.path.isfile(bz / 'custom.pkl')
    assert sorted(os.listdir(bz)) == ['custom.pkl', 'transmission_line_objects.pkl']
    assert os.listdir(cwd) == []


# --------------------------------------------------------------------------
# 10-13: small utilities
# --------------------------------------------------------------------------
def test_smlon_to_mlt(gic):
    out = gic.smlon_to_mlt(np.array([0., 180., 270., 90., 360.]))
    np.testing.assert_allclose(out, [12., 0., 6., 18., 12.])


def test_calc_line_width(gic):
    np.testing.assert_allclose(gic.calc_line_width(np.array([1., 10., 505., 1000., 5000.])),
                               [0.25, 0.25, 1.125, 2.0, 2.0])
    np.testing.assert_allclose(gic.calc_line_width(np.array([1., 10., 100., 1000., 5000.]), log_scale=True),
                               [0.25, 0.25, 1.125, 2.0, 2.0])
    np.testing.assert_allclose(gic.calc_line_width(np.array([10., 1000.]), line_width_bounds=[1, 3]),
                               [1, 3])


def test_init_grid_and_fill_mesh(gic):
    xy = np.array([[0, 0], [0, 1], [1, 0], [2, 1]])
    grid = gic.init_grid(xy)
    gridx, gridy, idxs = grid
    assert gridx.shape == (2, 3)
    assert gridy.shape == (2, 3)
    np.testing.assert_array_equal(idxs, [0, 3, 1, 5])
    out = gic.fill_mesh(np.array([1., 2., 3., 4.]), grid)
    np.testing.assert_array_equal(out, [[1, 3, np.nan], [2, np.nan, 4]])


def test_MJD2UT(gic):
    assert gic.MJD2UT(57098.5) == pd.Timestamp('2015-03-17 12:00:00')
    out = gic.MJD2UT([57098.5, 57098.75])
    assert isinstance(out, list)
    assert out == [pd.Timestamp('2015-03-17 12:00:00'), pd.Timestamp('2015-03-17 18:00:00')]


# --------------------------------------------------------------------------
# 14-18: data pipeline
# --------------------------------------------------------------------------
def test_read_mage(gic, tmp_path):
    ds = gic.read_mage(write_deltab(tmp_path / 'msphere.deltab.h5'))
    assert dict(ds.sizes) == {'time': 12, 'site': 12, 'component': 3}
    np.testing.assert_allclose(ds.longitude.values, [10., 100., -170., -80.] * 3)
    np.testing.assert_allclose(ds.latitude.values, [50.] * 4 + [40.] * 4 + [30.] * 4)
    np.testing.assert_allclose(ds.B.values[2, 0], [2., -4., 6.])
    assert ds.component.values.tolist() == ['R', 'T', 'P']
    assert ds.time.values[0] == np.datetime64('2015-03-17T00:00')
    assert ds.time.values[11] == np.datetime64('2015-03-17T00:11')
    assert ds.B.values[9, 0, 0] == 9
    assert ds.B.values[10, 0, 0] == 10
    np.testing.assert_allclose(ds.B.values[:, 5, 0], np.arange(12.))


def test_read_impedance_file(gic, tmp_path):
    sites = gic.read_impedance_file(write_impedance(tmp_path / 'imp.dat'))
    assert list(sites.keys()) == ['A', 'B']
    a = sites['A']
    assert isinstance(a, StubSite3d)
    assert a.latitude == 45
    assert a.longitude == -100
    assert len(a.periods) == 45
    np.testing.assert_array_equal(a.periods[:3], [10, 20, 0])
    assert a.Z.shape == (4, 45)
    np.testing.assert_array_equal(a.Z[:, :2], [[1 - 1j, 11 - 1j], [2 - 2j, 12 - 2j],
                                               [3 - 3j, 13 - 3j], [4 - 4j, 14 - 4j]])
    assert sites['B'].latitude == 40 and sites['B'].longitude == -90
    for s in sites.values():
        assert s.resistivity_calls == 1


def test_read_impedance_file_header_lines(gic, tmp_path):
    sites = gic.read_impedance_file(write_impedance(tmp_path / 'imp10.dat', header_lines=10),
                                    header_lines=10)
    assert list(sites.keys()) == ['A', 'B']
    np.testing.assert_array_equal(sites['B'].Z[:, 1], [11 - 1j, 12 - 2j, 13 - 3j, 14 - 4j])


def test_load_bezpy_cache(gic, tmp_path):
    write_impedance(tmp_path / 'imp.dat')
    sites, xy = gic.load_bezpy_cache(str(tmp_path), 'imp.dat')
    assert [s.name for s in sites] == ['A', 'B']
    np.testing.assert_array_equal(xy, [[-100, 45], [-90, 40]])


def _mage_and_sites(gic, tmp_path):
    ds = gic.read_mage(write_deltab(tmp_path / 'msphere.deltab.h5'))
    write_impedance(tmp_path / 'imp.dat')
    sites, xy = gic.load_bezpy_cache(str(tmp_path), 'imp.dat')
    return ds, sites, xy


def test_create_impedance_mapping(gic, tmp_path):
    ds, sites, _ = _mage_and_sites(gic, tmp_path)
    mapping = gic.create_impedance_mapping(sites, ds)
    assert {k: int(v) for k, v in mapping.items()} == {0: 3, 1: 7}


def test_calc_e(gic, tmp_path):
    ds, sites, _ = _mage_and_sites(gic, tmp_path)
    out = gic.calc_e(gic.create_impedance_mapping(sites, ds), ds, sites)
    assert dict(out.sizes) == {'time': 12, 'site': 2, 'component': 2}
    np.testing.assert_allclose(out.B.values[2], [[-4, 6], [-4, 6]])
    np.testing.assert_allclose(out.E.values[2], [[-8, -6], [-8, -6]])
    np.testing.assert_allclose(out.longitude.values, [-100, -90])
    np.testing.assert_allclose(out.latitude.values, [45, 40])
    assert out.component.values.tolist() == ['T', 'P']
    np.testing.assert_array_equal(out.time.values, ds.time.values)
    assert StubSite3d.convolve_calls == [60, 60]


def test_calc_voltages(gic, tmp_path, monkeypatch):
    ds, sites, xy = _mage_and_sites(gic, tmp_path)
    ds_e = gic.calc_e(gic.create_impedance_mapping(sites, ds), ds, sites)
    bz = tmp_path / 'bz'
    bz.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gic.gpd, 'read_file', ReadFileRecorder())
    df_lines = gic.get_transmission_lines(str(bz), site_xys=xy)
    assert df_lines['length'].tolist() == [5.0, 2.0]

    out = gic.calc_voltages(df_lines, ds_e)
    np.testing.assert_allclose(out.V.values[0], [5, 2])
    np.testing.assert_allclose(out.I.values[0], [10, 10])
    np.testing.assert_allclose(out.V.values, np.tile([5., 2.], (12, 1)))
    np.testing.assert_array_equal(out.line.values, [0, 1])
    assert dict(out.sizes) == {'time': 12, 'site': 2, 'component': 2, 'line': 2}
    np.testing.assert_array_equal(out.B.values, ds_e.B.values)
    np.testing.assert_array_equal(out.E.values, ds_e.E.values)
