"""
Tests for the quicklook script fixes (voltpic / precippic / mixpic) and the
shared multiprocessing helpers in kaipy/scripts/quicklook/_mp_utils.py.

End-to-end main() runs render real frames, so they are kept few and the
script's kv.savePic is wrapped to save at a low dpi.
"""

import matplotlib
matplotlib.use('Agg')

import multiprocessing
import multiprocessing.pool
import os
import sys
from types import SimpleNamespace

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pytest

import kaipy.kaiViz as kv
import kaipy.scripts.quicklook._mp_utils as mp
import kaipy.scripts.quicklook.mixpic as mixpic
import kaipy.scripts.quicklook.precippic as precippic
import kaipy.scripts.quicklook.voltpic as voltpic
from tests.conftest import Nlat, Nlon, write_dk_h5, write_mix_h5, write_volt_h5


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

PRECIP_FIELDS = {
    'Zhang average energy': 2.0,
    'Zhang number flux': 1e8,
    'IM average energy': 3.0,
    'IM Energy flux': 1.5,
}


class _Sentinel(Exception):
    """Raised by the patched remix.remix to prove rendering was reached."""


def _raise_sentinel(*args, **kwargs):
    raise _Sentinel()


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close('all')


@pytest.fixture
def fast_savepic(monkeypatch):
    """Patch each script module's kv.savePic to save at dpi 50."""
    real = kv.savePic

    def _savepic(fOut, *args, **kwargs):
        kwargs.pop('dpiQ', None)
        return real(fOut, *args, dpiQ=50, **kwargs)

    # All scripts share the kaipy.kaiViz module object.
    monkeypatch.setattr(kv, 'savePic', _savepic)


def _assert_even_png(path):
    assert os.path.exists(path), path
    nx, ny = kv.picSz(path)
    assert nx % 2 == 0 and ny % 2 == 0, (path, nx, ny)


def _write_precip_mix(path):
    write_mix_h5(str(path))
    with h5py.File(str(path), 'a') as f:
        for key in f.keys():
            if not key.startswith('Step#'):
                continue
            grp = f[key]
            for name, val in PRECIP_FIELDS.items():
                for hemi in ('NORTH', 'SOUTH'):
                    grp.create_dataset('%s %s' % (name, hemi),
                                       data=np.full((Nlat, Nlon), val))
    return str(path)


@pytest.fixture
def volt_cwd(tmp_path, monkeypatch):
    write_volt_h5(str(tmp_path / 'msphere.volt.h5'))
    write_dk_h5(str(tmp_path / 'msphere.dk.h5'))
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def precip_cwd(tmp_path, monkeypatch):
    _write_precip_mix(tmp_path / 'msphere.mix.h5')
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def mix_cwd(tmp_path, monkeypatch):
    write_mix_h5(str(tmp_path / 'msphere.mix.h5'))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'')


# ---------------------------------------------------------------------------
# voltpic
# ---------------------------------------------------------------------------

def test_voltpic_nohash_main_writes_even_frames(volt_cwd, monkeypatch, fast_savepic):
    """[REGRESSION] -nohash used to raise UnboundLocalError on 'branch'."""
    monkeypatch.setattr(sys, 'argv', ['voltpic', '-nohash', '-n', '1'])
    voltpic.main()
    _assert_even_png(str(volt_cwd / 'volt_n.png'))
    _assert_even_png(str(volt_cwd / 'volt_s.png'))


def test_voltpic_with_hash_main_succeeds(volt_cwd, monkeypatch, fast_savepic):
    monkeypatch.setattr(sys, 'argv', ['voltpic', '-n', '1'])
    voltpic.main()
    assert (volt_cwd / 'volt_n.png').exists()
    assert (volt_cwd / 'volt_s.png').exists()


def test_voltpic_step_not_in_overlap_raises(volt_cwd, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['voltpic', '-nohash', '-n', '99'])
    with pytest.raises(TypeError, match='not available in common overlap range'):
        voltpic.main()


def test_voltpic_step_missing_from_short_dk_raises(volt_cwd, monkeypatch):
    write_dk_h5(str(volt_cwd / 'msphere.dk.h5'), nsteps=1)
    monkeypatch.setattr(sys, 'argv', ['voltpic', '-nohash', '-n', '1'])
    with pytest.raises(TypeError, match='not available in common overlap range'):
        voltpic.main()


def test_list_step_ids_from_h5_ignores_non_steps(tmp_path):
    fname = str(tmp_path / 'msphere.volt.h5')
    write_volt_h5(fname, nsteps=3)
    with h5py.File(fname, 'a') as f:
        f.create_group('Step#x')
        f.create_group('Other')
        f.create_dataset('Step#junk', data=np.zeros(1))
    ids = voltpic.list_step_ids_from_h5(fname)
    assert ids == [0, 1, 2]
    assert all(isinstance(i, int) for i in ids)


# ---------------------------------------------------------------------------
# precippic
# ---------------------------------------------------------------------------

def test_precippic_nohash_main_reaches_makePlot(precip_cwd, monkeypatch):
    """[REGRESSION] -nohash used to raise UnboundLocalError before plotting.

    makePlot is stubbed: the panel set it draws is left as on the PR branch.
    """
    calls = []
    monkeypatch.setattr(precippic, 'makePlot',
                        lambda *a, **k: calls.append(a))
    monkeypatch.setattr(sys, 'argv', ['precippic', '-nohash', '-n', '1'])
    precippic.main()
    assert len(calls) == 1
    varDict = calls[0][-1]
    assert varDict['branch'] == 'unknown'
    assert varDict['githash'] == 'unknown'


def test_precippic_skip_check_uses_south_path(precip_cwd, monkeypatch):
    """[REGRESSION] outPathS pointed at the north file, so a missing south
    frame was skipped."""
    monkeypatch.setattr(precippic.remix, 'remix', _raise_sentinel)
    varDict = {'n_pad': 2, 'outDir': 'skipd'}
    parser = precippic.create_command_line_parser()
    args = parser.parse_args(['-vid', '-nohash'])

    _touch(precip_cwd / 'skipd' / 'precip_n.01.png')
    with pytest.raises(_Sentinel):
        precippic.makePlot(1, 'msphere.mix.h5', 1, args, varDict)

    _touch(precip_cwd / 'skipd' / 'precip_s.01.png')
    assert precippic.makePlot(1, 'msphere.mix.h5', 1, args, varDict) is None

    args_ow = parser.parse_args(['-vid', '-nohash', '-overwrite'])
    with pytest.raises(_Sentinel):
        precippic.makePlot(1, 'msphere.mix.h5', 1, args_ow, varDict)


# ---------------------------------------------------------------------------
# mixpic
# ---------------------------------------------------------------------------

def test_mixpic_precip_skip_check_uses_precip_prefix(mix_cwd, monkeypatch):
    """[REGRESSION] --precip skip check looked for remix_ files."""
    monkeypatch.setattr(mixpic.remix, 'remix', _raise_sentinel)
    varDict = {'n_pad': 2, 'outDir': 'skipd'}
    parser = mixpic.create_command_line_parser()
    _touch(mix_cwd / 'skipd' / 'precip_n.01.png')
    _touch(mix_cwd / 'skipd' / 'precip_s.01.png')

    args_precip = parser.parse_args(['-vid', '--precip', '-nohash'])
    assert mixpic.makePlot(1, 'msphere.mix.h5', 1, args_precip, varDict) is None

    args_plain = parser.parse_args(['-vid', '-nohash'])
    with pytest.raises(_Sentinel):
        mixpic.makePlot(1, 'msphere.mix.h5', 1, args_plain, varDict)

    _touch(mix_cwd / 'skipd' / 'remix_n.01.png')
    _touch(mix_cwd / 'skipd' / 'remix_s.01.png')
    assert mixpic.makePlot(1, 'msphere.mix.h5', 1, args_plain, varDict) is None


def test_mixpic_parser_defaults():
    args = mixpic.create_command_line_parser().parse_args([])
    assert args.debug is False
    assert args.id == 'msphere'
    assert args.n == -1
    assert args.nflux is False
    assert args.print is False
    assert args.spacecraft is None
    assert args.verbose is False
    assert args.GTYPE is False
    assert args.nPP == 0
    assert args.MNDF is False
    assert args.vid is False
    assert args.overwrite is False
    assert args.ncpus == 1
    assert args.nohash is False
    assert args.coord == 'SM'
    assert args.precip is False


@pytest.mark.xfail(strict=True, raises=UnboundLocalError,
                   reason='mixpic.main does not default branch/githash; -nohash still crashes')
def test_mixpic_nohash_main(mix_cwd, monkeypatch, fast_savepic):
    monkeypatch.setattr(sys, 'argv', ['mixpic', '-nohash', '-n', '1'])
    mixpic.main()
    assert (mix_cwd / 'remix_n.png').exists()
    assert (mix_cwd / 'remix_s.png').exists()


# ---------------------------------------------------------------------------
# _mp_utils.allocated_cpu_count
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not hasattr(os, 'sched_getaffinity'),
                    reason='os.sched_getaffinity not available')
def test_allocated_cpu_count_uses_affinity():
    assert mp.allocated_cpu_count() == len(os.sched_getaffinity(0))


def test_allocated_cpu_count_fallbacks(monkeypatch):
    if hasattr(os, 'sched_getaffinity'):
        monkeypatch.delattr(os, 'sched_getaffinity')

    monkeypatch.setattr(mp.psutil, 'cpu_count', lambda logical=True: 6)
    assert mp.allocated_cpu_count() == 6

    monkeypatch.setattr(mp.psutil, 'cpu_count',
                        lambda logical=True: None if logical else 3)
    assert mp.allocated_cpu_count() == 3

    monkeypatch.setattr(mp.psutil, 'cpu_count', lambda logical=True: None)
    assert mp.allocated_cpu_count() == 1


# ---------------------------------------------------------------------------
# _mp_utils.estimate_safe_ncpus_for_grid / estimate_safe_ncpus
# ---------------------------------------------------------------------------

def _patch_available(monkeypatch, nbytes):
    monkeypatch.setattr(mp.psutil, 'virtual_memory',
                        lambda: SimpleNamespace(available=nbytes))


def test_estimate_for_grid_base_overhead_only(monkeypatch, capsys):
    _patch_available(monkeypatch, 10 * 1024 ** 3)
    # 0.8 * 10 GiB / 300 MiB = 27.3 -> 27
    assert mp.estimate_safe_ncpus_for_grid(8, 0) == 8
    assert capsys.readouterr().out == ''
    assert mp.estimate_safe_ncpus_for_grid(27, 0) == 27
    assert capsys.readouterr().out == ''
    assert mp.estimate_safe_ncpus_for_grid(64, 0) == 27
    assert 'Capping to 27' in capsys.readouterr().out


def test_estimate_for_grid_element_scaling(monkeypatch):
    _patch_available(monkeypatch, 10 * 1024 ** 3)
    # per worker: 300 MiB + 16*1e7*8 B = 1.594e9 B -> 0.8*10.737e9/1.594e9 = 5.39
    assert mp.estimate_safe_ncpus_for_grid(64, 10_000_000) == 5


def test_estimate_for_grid_never_below_one(monkeypatch):
    _patch_available(monkeypatch, 1)
    assert mp.estimate_safe_ncpus_for_grid(64, 0) == 1


def test_estimate_for_grid_virtual_memory_failure(monkeypatch):
    def boom():
        raise RuntimeError('no meminfo')
    monkeypatch.setattr(mp.psutil, 'virtual_memory', boom)
    assert mp.estimate_safe_ncpus_for_grid(64, 10 ** 9) == 64


def test_estimate_for_grid_custom_kwargs(monkeypatch):
    _patch_available(monkeypatch, 10 * 1024 ** 3)
    # 0.5 * 10 GiB / 1 GiB = 5
    assert mp.estimate_safe_ncpus_for_grid(
        64, 10 ** 9, n_arrays=0, base_overhead_bytes=1024 ** 3,
        safety_factor=0.5) == 5


@pytest.fixture
def grid_h5(tmp_path):
    fname = str(tmp_path / 'grid.h5')
    with h5py.File(fname, 'w') as f:
        f.create_dataset('X', shape=(100, 100, 10), dtype='f8')
        f.create_dataset('Y', shape=(1000, 1000, 10), dtype='f4')
    return fname


def test_estimate_safe_ncpus_from_file(monkeypatch, grid_h5):
    _patch_available(monkeypatch, 1024 ** 3)
    expected = mp.estimate_safe_ncpus_for_grid(64, 100000)
    assert expected == 2
    assert mp.estimate_safe_ncpus(64, grid_h5) == expected


def test_estimate_safe_ncpus_root_grid_key(monkeypatch, grid_h5):
    _patch_available(monkeypatch, 10 * 1024 ** 3)
    # Y: 1e7 elements -> same as the element-scaling case.
    assert mp.estimate_safe_ncpus(64, grid_h5, root_grid_key='Y') == \
        mp.estimate_safe_ncpus_for_grid(64, 10_000_000) == 5
    assert mp.estimate_safe_ncpus(64, grid_h5) == \
        mp.estimate_safe_ncpus_for_grid(64, 100000)


def test_estimate_safe_ncpus_unreadable(monkeypatch, grid_h5, tmp_path):
    _patch_available(monkeypatch, 1)
    assert mp.estimate_safe_ncpus(64, grid_h5, root_grid_key='Z') == 64
    assert mp.estimate_safe_ncpus(64, str(tmp_path / 'nope.h5')) == 64
    bad = tmp_path / 'bad.h5'
    bad.write_text('not an hdf5 file')
    assert mp.estimate_safe_ncpus(64, str(bad)) == 64


def test_estimate_safe_ncpus_passes_kwargs(monkeypatch, grid_h5):
    _patch_available(monkeypatch, 10 * 1024 ** 3)
    kw = dict(safety_factor=0.5, n_arrays=0, base_overhead_bytes=1024 ** 3)
    assert mp.estimate_safe_ncpus(64, grid_h5, **kw) == 5
    assert mp.estimate_safe_ncpus(64, grid_h5) != 5


# ---------------------------------------------------------------------------
# _mp_utils.imap_unordered_with_timeout
# ---------------------------------------------------------------------------

class _FakeIter:
    def __init__(self, items, fail_after=None):
        self._items = list(items)
        self._fail_after = fail_after
        self.timeouts = []

    def next(self, timeout=None):
        self.timeouts.append(timeout)
        if self._fail_after is not None and len(self.timeouts) > self._fail_after:
            raise multiprocessing.TimeoutError()
        if not self._items:
            raise StopIteration
        return self._items.pop(0)


class _FakePool:
    def __init__(self, it):
        self.it = it
        self.calls = []

    def imap_unordered(self, func, iterable, chunksize=None):
        self.calls.append((func, list(iterable), chunksize))
        return self.it


def test_imap_with_timeout_yields_all_and_stops():
    it = _FakeIter([3, 1, 2])
    pool = _FakePool(it)
    out = list(mp.imap_unordered_with_timeout(pool, abs, [(1,), (2,), (3,)]))
    assert out == [3, 1, 2]
    assert pool.calls == [(abs, [(1,), (2,), (3,)], 1)]
    assert it.timeouts == [1200] * 4


def test_imap_with_timeout_custom_timeout():
    it = _FakeIter(['a'])
    out = list(mp.imap_unordered_with_timeout(_FakePool(it), abs, [], task_timeout=7.5))
    assert out == ['a']
    assert it.timeouts == [7.5, 7.5]


def test_imap_with_timeout_propagates_timeout():
    it = _FakeIter([10, 20, 30], fail_after=2)
    gen = mp.imap_unordered_with_timeout(_FakePool(it), abs, [])
    got = []
    with pytest.raises(multiprocessing.TimeoutError):
        for r in gen:
            got.append(r)
    assert got == [10, 20]


def test_imap_with_timeout_real_threadpool():
    with multiprocessing.pool.ThreadPool(2) as pool:
        out = list(mp.imap_unordered_with_timeout(pool, abs, [-1, -2, -3], task_timeout=30))
    assert sorted(out) == [1, 2, 3]
