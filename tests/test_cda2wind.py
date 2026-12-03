"""Offline tests for kaipy/scripts/preproc/cda2wind.py helpers.

CDAWeb (CdasWs) and GFZ (GFZClient) are replaced with fakes via monkeypatch,
so no network access is required. Only the helpers reachable without running
main() are exercised: getKPF107, getPrevDayF107, ChkTimes and the parser.
"""
import datetime

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pytest

import kaipy.scripts.preproc.cda2wind as c2w


T0 = datetime.datetime(2015, 3, 17, 0, 0)
T1 = T0 + datetime.timedelta(hours=3)
EPOCH = [T0 + datetime.timedelta(minutes=m) for m in (30, 90, 150)]
TIME_MIN = np.arange(0, 181, 30.)
TIME_SEC = TIME_MIN * 60
MAXF107 = 300.0
GFZ_RESULT = (['2015-03-17T00:00:00Z', '2015-03-17T03:00:00Z'], [1.0, 4.0], ['def', 'def'])
GFZ_KP = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
F107_INTERP = [100, 100, 105, 110, 115, 120, 120]


class _Config:
    def __init__(self, f10, kp, cdas_raises, gfz_raises, prev):
        self.f10 = f10
        self.kp = kp
        self.cdas_raises = cdas_raises
        self.gfz_raises = gfz_raises
        self.prev = prev
        self.calls = []
        self.gfz_calls = []


def _install(monkeypatch, f10=(100., 110., 120.), kp=(10., 20., 30.),
             cdas_raises=False, gfz_raises=False, prev=150.0):
    cfg = _Config(f10, kp, cdas_raises, gfz_raises, prev)

    class FakeCdas:
        def __init__(self, *args, **kwargs):
            pass

        def get_data(self, dataset, variables, start, end):
            cfg.calls.append((dataset, list(variables), start, end))
            if cfg.cdas_raises:
                raise RuntimeError("fake CDAWeb failure")
            if list(variables) == ['F10_INDEX1800']:
                return {}, {'F10_INDEX1800': np.array([cfg.prev], dtype=float)}
            return {}, {
                'Epoch': list(EPOCH),
                'F10_INDEX1800': np.array(cfg.f10, dtype=float),
                'KP1800': np.array(cfg.kp, dtype=float),
            }

    class FakeGFZ:
        def __init__(self, *args, **kwargs):
            pass

        def get_kp_index(self, starttime, endtime, index):
            cfg.gfz_calls.append((starttime, endtime, index))
            if cfg.gfz_raises:
                raise RuntimeError("fake GFZ failure")
            return GFZ_RESULT

    monkeypatch.setattr(c2w, "CdasWs", FakeCdas)
    monkeypatch.setattr(c2w, "GFZClient", FakeGFZ)
    monkeypatch.setattr(c2w, "cdas", FakeCdas())
    return cfg


def _run(f107Def=None, kpDef=None, deltaT='minutes', safe=False):
    time_arr = TIME_SEC if deltaT == 'seconds' else TIME_MIN
    return c2w.getKPF107(T0, T1, f107Def, kpDef, MAXF107, time_arr.copy(), deltaT, safe)


# ---- GFZ Kp fallback ---------------------------------------------------------

@pytest.mark.parametrize("deltaT", ['minutes', 'seconds'])
def test_kp_gfz_fallback_all_bad_kp(monkeypatch, deltaT):
    """Coverage: normal-path GFZ fallback when all CDAS Kp are fill values.

    This path scales GFZ times to seconds in seconds mode.
    """
    cfg = _install(monkeypatch, kp=(99., 99., 99.))
    kpmin, f107min = _run(deltaT=deltaT)
    np.testing.assert_allclose(kpmin, GFZ_KP)
    np.testing.assert_allclose(f107min, F107_INTERP)
    assert cfg.gfz_calls == [('2015-03-17T00:00:00', '2015-03-17T03:00:00', 'Kp')]


def test_kp_gfz_fallback_on_cdas_exception(monkeypatch):
    """GFZ fallback when the CDAS fetch raises (minutes mode)."""
    _install(monkeypatch, cdas_raises=True)
    kpmin, f107min = _run(f107Def=90., deltaT='minutes')
    np.testing.assert_allclose(kpmin, GFZ_KP)
    np.testing.assert_allclose(f107min, np.full(7, 90.))


# ---- Normal path -------------------------------------------------------------

@pytest.mark.parametrize("deltaT", ['minutes', 'seconds'])
def test_normal_path(monkeypatch, deltaT):
    cfg = _install(monkeypatch)
    kpmin, f107min = _run(deltaT=deltaT)
    np.testing.assert_allclose(kpmin, [1, 1, 1.5, 2, 2.5, 3, 3])
    np.testing.assert_allclose(f107min, F107_INTERP)
    assert cfg.calls == [('OMNI2_H0_MRG1HR', ['F10_INDEX1800', 'KP1800'],
                          '2015-03-17T00:00:00Z', '2015-03-17T03:00:00Z')]
    assert cfg.gfz_calls == []


@pytest.mark.parametrize("deltaT", ['minutes', 'seconds'])
def test_leading_bad_values(monkeypatch, deltaT):
    _install(monkeypatch, f10=(999.9, 110., 120.), kp=(99., 20., 30.))
    kpmin, f107min = _run(deltaT=deltaT)
    np.testing.assert_allclose(kpmin, [2, 2, 2, 2, 2.5, 3, 3])
    np.testing.assert_allclose(f107min, [110, 110, 110, 110, 115, 120, 120])


# ---- All Kp bad, GFZ failing -------------------------------------------------

def test_all_kp_bad_gfz_fails_uses_default(monkeypatch):
    _install(monkeypatch, kp=(99., 99., 99.), gfz_raises=True)
    kpmin, f107min = _run(kpDef=2.0, deltaT='seconds')
    np.testing.assert_allclose(kpmin, np.full(7, 2.0))
    np.testing.assert_allclose(f107min, F107_INTERP)


def test_all_kp_bad_gfz_fails_no_default_exits(monkeypatch):
    _install(monkeypatch, kp=(99., 99., 99.), gfz_raises=True)
    with pytest.raises(SystemExit) as exc:
        _run(kpDef=None, deltaT='seconds')
    assert 'No valid Kp data' in str(exc.value.code)


def test_all_kp_bad_gfz_fails_safe_mode_exits(monkeypatch):
    _install(monkeypatch, kp=(99., 99., 99.), gfz_raises=True)
    with pytest.raises(SystemExit):
        _run(kpDef=2.0, deltaT='seconds', safe=True)


# ---- All F10.7 bad -----------------------------------------------------------

def test_all_f107_bad_uses_previous_day(monkeypatch):
    cfg = _install(monkeypatch, f10=(999.9, 999.9, 999.9), prev=150.0)
    kpmin, f107min = _run()
    np.testing.assert_allclose(f107min, np.full(7, 150.))
    np.testing.assert_allclose(kpmin, [1, 1, 1.5, 2, 2.5, 3, 3])
    assert ('OMNI2_H0_MRG1HR', ['F10_INDEX1800'],
            '2015-03-16T00:00:00Z', '2015-03-16T23:59:59Z') in cfg.calls


def test_all_f107_bad_previous_day_bad_uses_default(monkeypatch):
    _install(monkeypatch, f10=(999.9, 999.9, 999.9), prev=999.9)
    _, f107min = _run(f107Def=88.)
    np.testing.assert_allclose(f107min, np.full(7, 88.))


def test_all_f107_bad_previous_day_bad_no_default_exits(monkeypatch):
    _install(monkeypatch, f10=(999.9, 999.9, 999.9), prev=999.9)
    with pytest.raises(SystemExit) as exc:
        _run(f107Def=None)
    assert 'No valid f10.7 data on previous day' in str(exc.value.code)


def test_all_f107_bad_safe_mode_exits(monkeypatch):
    _install(monkeypatch, f10=(999.9, 999.9, 999.9), prev=150.0)
    with pytest.raises(SystemExit):
        _run(f107Def=88., safe=True)


# ---- CDAS failure defaults ---------------------------------------------------

def test_cdas_failure_no_f107_default_exits(monkeypatch):
    _install(monkeypatch, cdas_raises=True)
    with pytest.raises(SystemExit) as exc:
        _run(f107Def=None, kpDef=3.)
    assert 'Default f10.7 is not set' in str(exc.value.code)


@pytest.mark.parametrize("deltaT", ['minutes', 'seconds'])
def test_cdas_and_gfz_failure_use_defaults(monkeypatch, deltaT):
    _install(monkeypatch, cdas_raises=True, gfz_raises=True)
    kpmin, f107min = _run(f107Def=90., kpDef=3., deltaT=deltaT)
    np.testing.assert_allclose(kpmin, np.full(7, 3.))
    np.testing.assert_allclose(f107min, np.full(7, 90.))


def test_cdas_and_gfz_failure_no_kp_default_exits(monkeypatch):
    _install(monkeypatch, cdas_raises=True, gfz_raises=True)
    with pytest.raises(SystemExit) as exc:
        _run(f107Def=90., kpDef=None)
    assert 'Default Kp is not set' in str(exc.value.code)


def test_cdas_failure_safe_mode_exits(monkeypatch):
    _install(monkeypatch, cdas_raises=True)
    with pytest.raises(SystemExit):
        _run(f107Def=90., kpDef=3., safe=True)


# ---- getPrevDayF107 ----------------------------------------------------------

def test_getPrevDayF107(monkeypatch):
    cfg = _install(monkeypatch, prev=123.4)
    val = c2w.getPrevDayF107(datetime.datetime(2015, 3, 17, 5, 30))
    assert val == pytest.approx(123.4)
    assert cfg.calls == [('OMNI2_H0_MRG1HR', ['F10_INDEX1800'],
                          '2015-03-16T00:00:00Z', '2015-03-16T23:59:59Z')]


# ---- ChkTimes ----------------------------------------------------------------

def test_ChkTimes_too_short_exits():
    with pytest.raises(SystemExit) as exc:
        c2w.ChkTimes(T0, T0 + datetime.timedelta(hours=1))
    assert '2 hours' in str(exc.value.code)


def test_ChkTimes_reversed_exits():
    with pytest.raises(SystemExit):
        c2w.ChkTimes(T1, T0)


@pytest.mark.parametrize("hours", [2, 3])
def test_ChkTimes_ok(hours):
    assert c2w.ChkTimes(T0, T0 + datetime.timedelta(hours=hours)) is None


# ---- Parser ------------------------------------------------------------------

def test_parser_defaults():
    args = c2w.create_command_line_parser().parse_args([])
    expected = dict(t0='2010-01-01T00:00:00', t1='2010-01-01T02:00:00', obs='OMNI',
                    offset=0.0, o='bcwind.h5', m='LFM', TsG=0.0, TsL=0.0, bx=False,
                    bs=True, interp=False, lowmach=False, filter=False, sig=3.0,
                    eps=False, fn=None, f107=None, kp=None, safe=False)
    for key, val in expected.items():
        assert getattr(args, key) == val, key


def test_parser_overrides():
    args = c2w.create_command_line_parser().parse_args(
        ['-TsG', '5', '-TsL', '2', '-bs', '-safe', '-kp', '3', '-f107', '120'])
    assert args.TsG == 5.0
    assert args.TsL == 2.0
    assert args.bs is False
    assert args.safe is True
    assert args.kp == 3.0
    assert args.f107 == 120.0
