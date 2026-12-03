"""Offline tests for the kaipy.solarWind library (OMNI, OMNIW file parsing,
SolarWind derived quantities, TimeSeries, ARTMMS static helpers).

No network access is needed: OMNI is constructed from a dict that mimics the
CdasWs file handle, and OMNIW/ARTMMS are exercised only through their static
file-parsing and array helpers.
"""
import datetime
import warnings

import numpy as np
import pytest

import kaipy.transform
from kaipy.solarWind.OMNI import OMNI, OMNIW
from kaipy.solarWind.ARTMMS import ARTMMS
from kaipy.solarWind.SolarWind import SolarWind
from kaipy.solarWind.TimeSeries import TimeSeries


T0 = datetime.datetime(2015, 3, 17)

# numpy >= 1.25 deprecates (and numpy >= 2.4 forbids) assigning a 1-element array
# into a scalar slot; turning just that warning into an error reproduces the 2.4
# behaviour on older numpy without tripping over unrelated third-party warnings.
_NDIM_MSG = r'Conversion of an array with ndim > 0 to a scalar'


def _strict_scalar_assignment():
    warnings.filterwarnings('error', message=_NDIM_MSG, category=DeprecationWarning)


def make_fh(n, **overrides):
    """Return a fresh dict mimicking the CdasWs OMNI_HRO_1MIN result (OMNI mutates it)."""
    fh = {
        'Epoch': [T0 + datetime.timedelta(minutes=i) for i in range(n)],
        'BX_GSE': np.full(n, 1.0),
        'BY_GSE': np.full(n, 2.0),
        'BZ_GSE': np.full(n, 3.0),
        'Vx': np.full(n, -400.0),
        'Vy': np.full(n, 10.0),
        'Vz': np.full(n, -5.0),
        'proton_density': np.full(n, 5.0),
        # NB: exactly 1e5 is float32-isclose to the 99999 fill value -> treated as bad.
        'T': np.full(n, 1.2e5),
        'AE_INDEX': np.full(n, 100.0),
        'AL_INDEX': np.full(n, -50.0),
        'AU_INDEX': np.full(n, 50.0),
        'SYM_H': np.full(n, -10.0),
        'BSN_x': np.full(n, 13.0),
        'BSN_y': np.full(n, 1.0),
        'BSN_z': np.full(n, 2.0),
    }
    fh.update(overrides)
    return fh


INTERP_FLAGS = ['isBxInterped', 'isByInterped', 'isBzInterped', 'isVxInterped',
                'isVyInterped', 'isVzInterped', 'isNInterped', 'isTInterped',
                'isAeInterped', 'isAlInterped', 'isAuInterped', 'isSymHInterped',
                'isxBSInterped', 'isyBSInterped', 'iszBSInterped']

BAD_DATA = [-999.9, 99999.9, 9999.99, 999.99, 1e7, 9999999.0, 99999]


@pytest.fixture(scope='module')
def omni_sw():
    with warnings.catch_warnings():
        _strict_scalar_assignment()
        return OMNI(make_fh(6))


# ---------------------------------------------------------------------------
# OMNI
# ---------------------------------------------------------------------------

def test_gse2gsm_assigns_scalars_into_rows():
    """[REGRESSION] GSEtoGSM must return scalars for single-point input."""
    sw = OMNI.__new__(OMNI)
    arr = np.zeros((2, 16))
    arr[:, 1:4] = [1, 2, 3]
    arr[:, 4:7] = [-400, 10, -5]
    arr[:, 13:16] = [13, 1, 2]
    dates = [datetime.datetime(2015, 3, 17), datetime.datetime(2015, 3, 17, 12)]
    with warnings.catch_warnings():
        _strict_scalar_assignment()
        sw._gse2gsm(dates, arr)

    np.testing.assert_allclose(arr[0, 1:4], [1.0, 0.05947, 3.60506], atol=1e-4)
    np.testing.assert_allclose(arr[0, 4:7], [-400.0, 11.11537, 1.20358], atol=1e-4)
    np.testing.assert_allclose(arr[0, 13:16], [13.0, -0.24072, 2.22307], atol=1e-4)
    np.testing.assert_allclose(arr[1, 1:4], [1.0, 1.21085, 3.39615], atol=1e-4)
    np.testing.assert_allclose(arr[1, 4:7], [-400.0, 10.91541, -2.41949], atol=1e-4)
    np.testing.assert_allclose(arr[1, 13:16], [13.0, 0.4839, 2.18308], atol=1e-4)
    untouched = [0] + list(range(7, 13))
    np.testing.assert_array_equal(arr[:, untouched], 0.0)


def test_omni_offline_construction(omni_sw):
    """[REGRESSION] Full OMNI(fh) pipeline from a dict must work."""
    d = omni_sw.data
    epoch = make_fh(6)['Epoch']
    expected_keys = ['time_min', 'bx', 'by', 'bz', 'vx', 'vy', 'vz', 'n', 't', 'cs',
                     'b', 'v', 'va', 'ms', 'ma', 'time_hr', 'time', 'time_doy',
                     'xBS', 'yBS', 'zBS', 'meta'] + INTERP_FLAGS
    for k in expected_keys:
        assert k in d, k
    assert 'day' not in d

    g = d.getData
    np.testing.assert_array_equal(g('time_min'), np.arange(6))
    np.testing.assert_allclose(g('bx'), 1.0, rtol=1e-12)
    bgsm = kaipy.transform.GSEtoGSM(1, 2, 3, epoch[0])
    assert g('by')[0] == pytest.approx(0.059468, abs=1e-5)
    assert g('bz')[0] == pytest.approx(3.605061, abs=1e-5)
    assert g('by')[0] == pytest.approx(float(np.squeeze(bgsm[1])))
    assert g('bz')[0] == pytest.approx(float(np.squeeze(bgsm[2])))
    np.testing.assert_allclose(g('vx'), -400.0)
    assert g('vy')[0] == pytest.approx(11.11537, abs=1e-4)
    np.testing.assert_allclose(g('b'), np.sqrt(14.0), rtol=1e-6)
    np.testing.assert_allclose(g('v'), 400.15622, rtol=1e-6)
    np.testing.assert_allclose(g('t'), 120.0)
    np.testing.assert_allclose(g('cs'), 40.653347, rtol=1e-6)
    np.testing.assert_allclose(g('va'), 33.631092, rtol=1e-6)
    np.testing.assert_allclose(g('ms'), 9.843131, rtol=1e-6)
    np.testing.assert_allclose(g('ma'), 11.898401, rtol=1e-6)
    np.testing.assert_allclose(g('time_hr'), np.arange(6) / 60.0)
    assert g('time')[0] == T0
    assert g('time')[1] == datetime.datetime(2015, 3, 17, 0, 1)
    assert g('time_doy')[0] == 76.0
    assert g('time_doy')[1] == pytest.approx(76.00069444, abs=1e-7)
    assert g('meta')['Model'] == 'OMNI'
    assert g('meta')['Start date'] == epoch[0]
    for flag in INTERP_FLAGS:
        np.testing.assert_array_equal(g(flag), 0)


def test_omni_bad_data_interpolation_through_constructor():
    by = np.full(6, 2.0); by[2] = 9999.99
    vx = np.full(6, -400.0); vx[0] = 99999.9
    n = np.full(6, 5.0); n[5] = 999.99
    with warnings.catch_warnings():
        _strict_scalar_assignment()
        sw = OMNI(make_fh(6, BY_GSE=by, Vx=vx, proton_density=n))
    g = sw.data.getData
    np.testing.assert_array_equal(g('isByInterped'), [0, 0, 1, 0, 0, 0])
    np.testing.assert_array_equal(g('isVxInterped'), [1, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(g('isNInterped'), [0, 0, 0, 0, 0, 1])
    np.testing.assert_allclose(g('vx'), -400.0)
    np.testing.assert_allclose(g('n'), 5.0)
    for flag in INTERP_FLAGS:
        if flag not in ('isByInterped', 'isVxInterped', 'isNInterped'):
            np.testing.assert_array_equal(g(flag), 0, err_msg=flag)


def _bare_omni(**attrs):
    o = OMNI.__new__(OMNI)
    o.bad_data = list(BAD_DATA)
    for k, v in attrs.items():
        setattr(o, k, v)
    return o


def test_removeBadData_interpolates_and_clamps():
    o = _bare_omni()
    rows = [[0, 9999.99], [1, 2.0], [2, 9999.99], [3, np.nan], [4, 8.0], [5, 9999.99]]
    arr, flags = o._removeBadData(rows, ['Time', 'Bx'])
    assert arr.dtype == float
    np.testing.assert_allclose(arr[:, 1], [2, 2, 4, 6, 8, 8])
    np.testing.assert_array_equal(arr[:, 0], np.arange(6))
    np.testing.assert_array_equal(flags[:, 0], [1, 0, 1, 1, 0, 1])


def test_removeBadData_all_bad(capsys):
    o = _bare_omni()
    arr, flags = o._removeBadData([[0, 9999.99], [1, 9999.99]], ['Time', 'Bx'])
    np.testing.assert_allclose(arr[:, 1], [0, 0])
    np.testing.assert_array_equal(flags[:, 0], [1, 1])
    assert 'No good elements' in capsys.readouterr().out


def test_removeBadData_masked_value():
    o = _bare_omni()
    arr, flags = o._removeBadData([[0, np.ma.masked], [1, 3.0]], ['Time', 'Bx'])
    assert arr.dtype == float
    np.testing.assert_allclose(arr[:, 1], [3, 3])
    np.testing.assert_array_equal(flags[:, 0], [1, 0])


def test_removeBadData_updates_supplied_flags_in_place():
    o = _bare_omni()
    supplied = np.zeros((3, 1))
    arr, flags = o._removeBadData([[0, 1.0], [1, 9999.99], [2, 3.0]], ['Time', 'Bx'],
                                  hasBeenInterpolated=supplied)
    assert flags is supplied
    np.testing.assert_array_equal(supplied[:, 0], [0, 1, 0])
    np.testing.assert_allclose(arr[:, 1], [1, 2, 3])


@pytest.mark.parametrize('idx', [4, 0, 9])
def test_coarseFilter_single_outlier(idx):
    o = _bare_omni(sigma=1.5)
    arr = np.column_stack([np.arange(10.0), np.ones(10)])
    arr[idx, 1] = 100.0
    flags = np.zeros((10, 1))
    out, oflags = o._coarseFilter(arr, flags)
    np.testing.assert_allclose(out[:, 1], 1.0)
    expected = np.zeros(10); expected[idx] = 1
    np.testing.assert_array_equal(oflags[:, 0], expected)


def test_omni_constructor_filter():
    def density():
        n = 5 + 0.01 * np.arange(40)
        n[20] = 500.0
        return n

    with warnings.catch_warnings():
        _strict_scalar_assignment()
        sw = OMNI(make_fh(40, proton_density=density()), doFilter=True, sigmaVal=3.0)
        raw = OMNI(make_fh(40, proton_density=density()), doFilter=False)
    np.testing.assert_allclose(sw.data.getData('n')[18:23], [5.18, 5.19, 5.20, 5.21, 5.22],
                               atol=1e-9)
    flags = sw.data.getData('isNInterped')
    assert flags[20] == 1
    assert flags.sum() == 1

    assert raw.data.getData('n')[20] == 500.0
    np.testing.assert_array_equal(raw.data.getData('isNInterped'), 0)


def test_deltaMinutes():
    o = OMNI.__new__(OMNI)
    assert o._deltaMinutes(datetime.datetime(2015, 3, 18, 1, 30, 30),
                           datetime.datetime(2015, 3, 17)) == 1530.5


# ---------------------------------------------------------------------------
# SolarWind
# ---------------------------------------------------------------------------

def test_getTiltAngle(omni_sw):
    epoch = make_fh(2)['Epoch']
    tilt = omni_sw._getTiltAngle(epoch)
    assert np.shape(tilt) == (2,)
    np.testing.assert_allclose(tilt, [-0.07095581, -0.07165993], atol=1e-6)


def test_bxFit_real_transform(omni_sw):
    coeffs = omni_sw.bxFit()
    assert coeffs.shape == (3,)
    assert np.all(np.isfinite(coeffs))


def test_bxFit_recovers_synthetic_coefficients(monkeypatch):
    with warnings.catch_warnings():
        _strict_scalar_assignment()
        sw = OMNI(make_fh(6))
    monkeypatch.setattr(sw, '_gsm2sm',
                        lambda dt, x, y, z: (np.array([x]), np.array([y]), np.array([z])))
    by = np.array([1.0, -2.0, 3.0, 0.5, -1.5, 4.0])
    bz = np.array([2.0, 1.0, -3.0, 5.0, 0.0, -1.0])
    sw.data.setData('by', by)
    sw.data.setData('bz', bz)
    sw.data.setData('bx', 2 + 0.5 * by - 0.25 * bz)
    np.testing.assert_allclose(sw.bxFit(), [2.0, 0.5, -0.25], atol=1e-10)


def _bare_solarwind(with_cs=True, extra=None):
    sw = SolarWind()
    n = 3
    d = sw.data
    d.append('n', 'n', '', np.full(n, 5.0))
    d.append('vx', 'vx', '', np.full(n, -400.0))
    d.append('vy', 'vy', '', np.zeros(n))
    d.append('vz', 'vz', '', np.zeros(n))
    d.append('bx', 'bx', '', np.full(n, 3.0))
    d.append('by', 'by', '', np.zeros(n))
    d.append('bz', 'bz', '', np.full(n, 4.0))
    d.append('time_min', 't', 'min', np.arange(n, dtype=float))
    d.append('meta', 'meta', '', {'Start date': T0})
    if with_cs:
        d.append('cs', 'cs', 'km/s', np.full(n, 40.0))
    for k, v in (extra or {}).items():
        d.append(k, k, '', v)
    return sw


def test_appendDerived_temperature_from_cs():
    sw = _bare_solarwind()
    sw._appendDerivedQuantities()
    t = sw.data.getData('t')
    np.testing.assert_allclose(t, 1e-3 * 40.0**2 * 1e6 * 1.67e-27 / 1.38e-23)
    np.testing.assert_allclose(t, 193.623, atol=1e-3)
    np.testing.assert_allclose(sw.data.getData('b'), 5.0)
    np.testing.assert_allclose(sw.data.getData('v'), 400.0)
    np.testing.assert_allclose(sw.data.getData('ms'), 10.0)
    assert sw.data.getData('time')[2] == T0 + datetime.timedelta(minutes=2)


def test_appendDerived_keeps_supplied_b_and_v():
    b = np.array([7.0, 8.0, 9.0])
    v = np.array([100.0, 200.0, 300.0])
    sw = _bare_solarwind(extra={'b': b, 'v': v})
    sw._appendDerivedQuantities()
    assert sw.data.getData('b') is b
    assert sw.data.getData('v') is v
    np.testing.assert_allclose(sw.data.getData('ms'), v / 40.0)


def test_appendDerived_without_t_or_cs_raises():
    sw = _bare_solarwind(with_cs=False)
    with pytest.raises(KeyError, match='temperature'):
        sw._appendDerivedQuantities()


# ---------------------------------------------------------------------------
# TimeSeries
# ---------------------------------------------------------------------------

def test_timeseries_basic_api():
    src = {'a': {'name': 'A', 'data': [0], 'units': 'u'}}
    ts = TimeSeries(src)
    assert ts['a'] is src['a']
    assert set(ts) == {'a'}

    ts.append('v', 'Velocity', 'm/s', [1, 2, 3])
    assert ts['v'] == {'name': 'Velocity', 'data': [1, 2, 3], 'units': 'm/s'}
    with pytest.raises(KeyError, match='already has key'):
        ts.append('v', 'x', 'y', [])

    assert ts.getUnits('v') == 'm/s'
    ts.setUnits('v', 'km/h')
    assert ts.getUnits('v') == 'km/h'
    assert ts.getName('v') == 'Velocity'
    ts.setName('v', 'Speed')
    assert ts.getName('v') == 'Speed'

    ts.setData('v', 9, 1)
    assert ts.getData('v') == [1, 9, 3]
    ts.setData('v', [4, 5])
    assert ts.getData('v') == [4, 5]


# ---------------------------------------------------------------------------
# OMNIW file helpers
# ---------------------------------------------------------------------------

resolve = OMNIW._OMNIW__resolve_wind_file_pair
parse_fmt = OMNIW._OMNIW__parse_wind_fmt_file
read_lst = OMNIW._OMNIW__read_wind_lst_file

FMT_LABELS = ['Year', 'Day', 'Hour', 'Minute', 'BX, nT (GSE, GSM)', 'BY, nT (GSE)',
              'BZ, nT (GSE)', 'Vx Velocity,km/s', 'Vy Velocity, km/s', 'Vz Velocity, km/s',
              'Proton Density, n/cc', 'Temperature, K', 'Flow speed, km/s', 'X (BSN), Re',
              'Y (BSN), Re', 'Z (BSN), Re']
FMT_CODES = ['I4', 'I4', 'I3', 'I3', 'F8.2', 'F8.2', 'F8.2', 'F8.1', 'F8.1', 'F8.1',
             'F7.2', 'F9.0', 'F8.1', 'F8.2', 'F8.2', 'F8.2']
CANONICAL = ['year', 'doy', 'hour', 'minute', 'bx', 'by', 'bz', 'vx', 'vy', 'vz', 'n',
             'temperature', None, 'x_target', 'y_target', 'z_target']


def write_fmt(path, labels=FMT_LABELS, codes=FMT_CODES):
    lines = ['  OMNIWeb custom subset', '', 'FORMAT OF THE SUBSETTED FILE', '    ITEMS      FORMAT']
    lines += [f'{i + 1:2d} {lab:<28s} {code}' for i, (lab, code) in enumerate(zip(labels, codes))]
    path.write_text('\n'.join(lines) + '\n')
    return str(path)


def test_resolve_wind_file_pair(tmp_path):
    with pytest.raises(ValueError):
        resolve(str(tmp_path / 'w.txt'))
    lst = tmp_path / 'w.lst'
    fmt = tmp_path / 'w.fmt'
    with pytest.raises(FileNotFoundError, match='WIND data file not found'):
        resolve(str(lst))
    lst.write_text('')
    with pytest.raises(FileNotFoundError, match='format file'):
        resolve(str(lst))
    fmt.write_text('')
    assert resolve(str(lst)) == (str(lst), str(fmt))
    assert resolve(str(fmt)) == (str(lst), str(fmt))

    upper = tmp_path / 'W.LST'
    upper.write_text('')
    (tmp_path / 'W.fmt').write_text('')
    assert resolve(str(upper)) == (str(upper), str(tmp_path / 'W.fmt'))


def test_parse_wind_fmt_file(tmp_path):
    items = parse_fmt(write_fmt(tmp_path / 'a.fmt'))
    assert len(items) == 16
    assert [it['canonical'] for it in items] == CANONICAL
    assert [it['width'] for it in items] == [4, 4, 3, 3, 8, 8, 8, 8, 8, 8, 7, 9, 8, 8, 8, 8]
    assert [it['index'] for it in items] == list(range(1, 17))
    assert items[4]['label'] == 'BX, nT (GSE, GSM)'
    assert items[4]['format'] == 'F8.2'


def test_parse_wind_fmt_file_reordered(tmp_path):
    order = [5, 4, 6] + [i for i in range(16) if i not in (4, 5, 6)]
    labels = [FMT_LABELS[i] for i in order]
    codes = [FMT_CODES[i] for i in order]
    items = parse_fmt(write_fmt(tmp_path / 'r.fmt', labels, codes))
    assert [it['canonical'] for it in items] == [CANONICAL[i] for i in order]
    assert [it['canonical'] for it in items][:3] == ['by', 'bx', 'bz']


def test_parse_wind_fmt_file_missing_columns(tmp_path):
    path = write_fmt(tmp_path / 'm.fmt', FMT_LABELS[:-5], FMT_CODES[:-5])
    with pytest.raises(ValueError, match='missing required column') as ei:
        parse_fmt(path)
    msg = str(ei.value)
    assert 'Temperature, K' in msg
    assert 'X (target/BSN), Re' in msg


def test_parse_wind_fmt_file_rejects_gsm(tmp_path):
    labels = list(FMT_LABELS)
    labels[5] = 'BY, nT (GSM)'
    with pytest.raises(ValueError, match='GSM coordinates'):
        parse_fmt(write_fmt(tmp_path / 'g.fmt', labels))


def _fixed_width_row(values):
    out = []
    for v, code in zip(values, FMT_CODES):
        w = int(code[1:].split('.')[0])
        if code[0] == 'I':
            out.append(f'{int(v):{w}d}')
        else:
            d = int(code.split('.')[1])
            out.append(f'{v:{w}.{d}f}')
    return ''.join(out)


def test_read_wind_lst_file(tmp_path):
    items = parse_fmt(write_fmt(tmp_path / 'x.fmt'))
    row1 = [2015, 76, 0, 0, 1.5, -2.25, 3.0, -400.0, 10.0, -5.0, 5.5, 120000., 400.2,
            13.0, 1.0, 2.0]
    row2 = [2015, 76, 0, 1, 99999.99, -2.5, 3.5, -99999.9, 11.0, -6.0, 999.99, 9999999.,
            99999.9, 13.5, 1.5, 2.5]
    line1, line2 = _fixed_width_row(row1), _fixed_width_row(row2)
    # Sanity: fields abut with no separator in the second row.
    assert '199999.99' in line2
    assert '3.50-99999.9' in line2
    lst = tmp_path / 'x.lst'
    lst.write_text(line1 + '\n' + line2 + '\n\n')

    cols = read_lst(str(lst), items)
    assert set(cols) == {c for c in CANONICAL if c is not None}
    assert len(cols) == 15
    np.testing.assert_array_equal(cols['minute'], [0, 1])
    np.testing.assert_array_equal(cols['bx'], [1.5, 99999.99])
    np.testing.assert_array_equal(cols['vx'], [-400.0, -99999.9])
    np.testing.assert_array_equal(cols['n'], [5.5, 999.99])
    np.testing.assert_array_equal(cols['temperature'], [120000., 9999999.])
    np.testing.assert_array_equal(cols['z_target'], [2.0, 2.5])


# ---------------------------------------------------------------------------
# ARTMMS static helpers
# ---------------------------------------------------------------------------

def P(name):
    return getattr(ARTMMS, '_ARTMMS__' + name)


def _b(lst):
    return np.array(lst, dtype=bool)


@pytest.fixture
def mask_inputs():
    t = np.arange(10) * 60.0
    m = _b([0, 1, 1, 0, 1, 1, 1, 0, 0, 1])
    return m, t, m.copy()


def test_close_gaps(mask_inputs):
    m, t, m0 = mask_inputs
    np.testing.assert_array_equal(P('close_gaps')(m, t, 60), _b([0, 1, 1, 1, 1, 1, 1, 1, 1, 1]))
    np.testing.assert_array_equal(P('close_gaps')(m, t, 0), _b([0, 1, 1, 1, 1, 1, 1, 0, 0, 1]))
    allowed = _b([1, 1, 1, 1, 1, 1, 1, 1, 0, 1])
    np.testing.assert_array_equal(P('close_gaps_where')(m, t, 60, allowed),
                                  _b([0, 1, 1, 1, 1, 1, 1, 0, 0, 1]))
    np.testing.assert_array_equal(m, m0)


def test_enforce_min_burst(mask_inputs):
    m, t, m0 = mask_inputs
    f = P('enforce_min_burst')
    np.testing.assert_array_equal(f(m, t, 60), _b([0, 1, 1, 0, 1, 1, 1, 0, 0, 0]))
    np.testing.assert_array_equal(f(m, t, 120), _b([0, 0, 0, 0, 1, 1, 1, 0, 0, 0]))
    np.testing.assert_array_equal(f(m, t, 121), np.zeros(10, dtype=bool))
    np.testing.assert_array_equal(m, m0)


def test_trim_edges(mask_inputs):
    m, t, m0 = mask_inputs
    f = P('trim_edges')
    np.testing.assert_array_equal(f(m, t, 60, 0), _b([0, 0, 1, 0, 0, 1, 1, 0, 0, 0]))
    np.testing.assert_array_equal(f(m, t, 60, 60), _b([0, 0, 0, 0, 0, 1, 0, 0, 0, 0]))
    np.testing.assert_array_equal(f(m, t, 0, 0), m)
    np.testing.assert_array_equal(m, m0)


def test_wide_gap_mask(mask_inputs):
    m, t, m0 = mask_inputs
    f = P('wide_gap_mask')
    wide = _b([0, 0, 0, 0, 0, 0, 0, 1, 1, 0])
    np.testing.assert_array_equal(f(m, t, 0), wide)
    np.testing.assert_array_equal(f(m, t, 59), wide)
    np.testing.assert_array_equal(f(m, t, 60), np.zeros(10, dtype=bool))
    np.testing.assert_array_equal(m, m0)


def test_rolling_pass_fraction_mask(mask_inputs):
    m, t, m0 = mask_inputs
    f = P('rolling_pass_fraction_mask')
    np.testing.assert_array_equal(f(m, t, 120, 0.6), _b([0, 1, 1, 1, 1, 1, 1, 0, 0, 0]))
    empty = f(np.array([], dtype=bool), np.array([]), 120, 0.6)
    assert empty.dtype == bool and empty.size == 0
    np.testing.assert_array_equal(m, m0)


def test_interp_finite():
    f = P('interp_finite')
    x_new = np.array([0, 50, 100, 400, 700, 1000, 1200], dtype=float)
    x_old = [0, 100, np.nan, 1000, np.inf]
    y_old = [0, 10, 5, 100, 7]
    np.testing.assert_allclose(f(x_new, x_old, y_old, 300.),
                               [0, 5, 10, 40, 70, 100, np.nan])
    np.testing.assert_allclose(f(x_new, x_old, y_old, max_gap_seconds=200),
                               [0, 5, 10, np.nan, np.nan, 100, np.nan])
    out = f(x_new, [0, np.nan], [1, 2], 300.)
    assert out.shape == (7,) and np.all(np.isnan(out))


def test_nearest_categorical():
    f = P('nearest_categorical')
    x_new = np.array([0, 40, 60, 100, 500], dtype=float)
    out = f(x_new, [0, 100, np.nan], [1, 2, 3])
    assert out.dtype.kind == 'i'
    np.testing.assert_array_equal(out, [1, 1, 2, 2, 2])
    np.testing.assert_array_equal(f(x_new, [0, 100], [1, 2], 45), [1, 1, 2, 2, 0])
    np.testing.assert_array_equal(f(x_new, [np.nan, np.nan], [1, 2]), np.zeros(5, dtype=int))


def test_causal_trailing_median():
    f = P('causal_trailing_median')
    t = np.arange(10) * 60.0
    np.testing.assert_allclose(f(t[:6], [1, 5, np.nan, 3, 100, 2], 120.),
                               [1, 3, 3, 4, 51.5, 3])
    np.testing.assert_allclose(f(t[:3], [np.nan, np.nan, 4.], 60.), [np.nan, np.nan, 4])


def test_propagate_to_x():
    f = P('propagate_to_x')
    out = f(np.full(4, 60.0), np.zeros(4), np.array([-400.0, 0.0, np.nan, 400.0]), 10.)
    np.testing.assert_allclose(out, [796.375, np.nan, np.nan, -796.375])


def _gate_inputs(n=12, jump_from=8):
    times = np.arange(n) * 60.0
    vx = np.full(n, 400.0)
    b = np.full(n, 5.0)
    T = np.full(n, 1e5)
    vx[jump_from:] = 200.0
    b[jump_from:] = 20.0
    T[jump_from:] = 1e6
    return times, vx, b, T


def test_mms_jump_gate():
    gate = P('mms_jump_gate')
    args = (3600., 100., 5., 1e5)

    times, vx, b, T = _gate_inputs()
    np.testing.assert_array_equal(gate(times, vx, b, T, *args), _b([0] * 8 + [1] * 4))

    vx2 = vx.copy(); vx2[9] = np.nan
    np.testing.assert_array_equal(gate(times, vx2, b, T, *args), _b([0] * 8 + [1, 0, 1, 1]))

    b3 = np.full(12, 5.0); b3[8:] = 6.0
    np.testing.assert_array_equal(gate(times, vx, b3, T, *args), np.zeros(12, dtype=bool))

    vx4, b4, T4 = vx.copy(), b.copy(), T.copy()
    vx4[10:], b4[10:], T4[10:] = 400.0, 5.0, 1e5
    np.testing.assert_array_equal(gate(times, vx4, b4, T4, *args), _b([0] * 8 + [1, 1, 0, 0]))

    t5, vx5, b5, T5 = _gate_inputs(n=6, jump_from=4)
    np.testing.assert_array_equal(gate(t5, vx5, b5, T5, *args), _b([0, 0, 0, 0, 0, 1]))
