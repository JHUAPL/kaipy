"""
Tests for the interface shared by kaipy.remix.remix, kaipy.remix.dk and
kaipy.remix.volt through kaipy.remix._ionoreader: any dataset in the file by
name, add_variable (source / func), load, available, labels and plotting.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pytest

from kaipy.remix import remix as remixmod
from kaipy.remix import dk as dkmod
from kaipy.remix import volt as voltmod
from kaipy.remix import _lazydata
from kaipy.remix._gridutils import close_phi_loop, split_hemisphere
from tests.conftest import dk_dataset, volt_dataset


# Per reader: an unregistered dataset in the fixture file, its expected
# label, and how to get its expected hemisphere array.
CASES = {
    'remix': dict(raw='RCM beta', label='RCM beta'),
    'dk': dict(raw='MHD number flux', label='MHD number flux [1/cm2/s]'),
    'volt': dict(raw='bVol', label='bVol [Rp/nT]'),
}


@pytest.fixture(params=sorted(CASES))
def reader(request, mix_file, dk_file, volt_file):
    """A reader of each kind, initialized with the NORTH hemisphere selected."""
    kind = request.param
    if kind == 'remix':
        r = remixmod.remix(mix_file, 0)
        r.init_vars('north', sliced='pot')
    else:
        r = {'dk': dkmod.dk, 'volt': voltmod.volt}[kind]({'dk': dk_file, 'volt': volt_file}[kind], 0)
        r.init_vars()
        r.set_hemisphere('north')
    r.kind = kind
    return r


def _expected_raw(r, h):
    raw = CASES[r.kind]['raw']
    if r.kind == 'remix':
        data = r.ion['%s %s' % (raw, h)]
        return data if h == 'NORTH' else data[:, ::-1]
    if r.kind == 'dk':
        return split_hemisphere(close_phi_loop(dk_dataset(raw, 0), axis=0), h, 1)
    return split_hemisphere(volt_dataset(raw, 0), h, 1)


def test_any_dataset_by_name(reader):
    raw = CASES[reader.kind]['raw']
    assert raw in reader.available()
    assert raw in reader
    for h in ('NORTH', 'SOUTH'):
        reader.set_hemisphere(h)
        assert np.allclose(reader[raw], _expected_raw(reader, h))
    # registered on first use, like any other variable
    assert raw in reader.variables


def test_available_lists_registered_and_file_datasets(reader):
    names = reader.available()
    assert 'sigmap' in names and 'joule' in names
    assert CASES[reader.kind]['raw'] in names
    assert names == sorted(names)


def test_unknown_name_raises_keyerror(reader):
    with pytest.raises(KeyError, match='available'):
        reader['not a dataset']


def test_label_from_file_units(reader):
    assert reader.label(CASES[reader.kind]['raw']) == CASES[reader.kind]['label']


def test_add_variable_alias_and_func(reader):
    raw = CASES[reader.kind]['raw']
    reader.add_variable('alias', source=raw, vmin=0, vmax=5, label='My alias')
    reader.add_variable('twice', func=lambda r: 2 * r['alias'], depends=('alias',))
    for h in ('NORTH', 'SOUTH'):
        reader.set_hemisphere(h)
        assert np.allclose(reader['alias'], _expected_raw(reader, h))
        assert np.allclose(reader['twice'], 2 * _expected_raw(reader, h))
    assert reader.plot_style('alias')[0] == 'My alias'
    assert reader.plot_style('alias')[2:4] == (0, 5)


def test_add_variable_transform(reader):
    raw = CASES[reader.kind]['raw']
    reader.add_variable('negated', source=raw, transform=lambda a, h: -a)
    assert np.allclose(reader['negated'], -_expected_raw(reader, reader._hemisphere))


def test_add_variable_rejects_source_and_func(reader):
    with pytest.raises(ValueError):
        reader.add_variable('bad', source='x', func=lambda r: 0)


def test_load_batches_into_one_open(reader, monkeypatch):
    raw = CASES[reader.kind]['raw']
    reader.add_variable('twice', func=lambda r: 2 * r[raw], depends=(raw,))
    real_file = _lazydata.h5py.File
    calls = []

    def counting_file(*args, **kwargs):
        calls.append(args[0])
        return real_file(*args, **kwargs)

    monkeypatch.setattr(_lazydata.h5py, 'File', counting_file)
    reader.load(['twice', 'sigmah'])
    assert len(calls) == 1
    reader['twice']
    reader['sigmah']
    assert len(calls) == 1


def test_plot_any_dataset_and_computed_variable(reader):
    raw = CASES[reader.kind]['raw']
    reader.add_variable('twice', func=lambda r: 2 * r[raw], depends=(raw,))
    for name in (raw, 'twice'):
        plt.figure()
        ax = reader.plot(name)
        assert ax is not None
        plt.close('all')


def test_auto_plot_style_diverging_for_signed_data(reader):
    reader.add_variable('signed', func=lambda r: np.linspace(-3., 1., r['sigmap'].size).reshape(r['sigmap'].shape))
    label, cmap, vmin, vmax, fmt = reader.plot_style('signed')
    assert cmap == 'RdBu_r'
    assert vmin == -vmax
    assert fmt == '%.2g'


def test_volt_cell_centred_dataset_is_rejected(volt_file):
    v = voltmod.volt(volt_file, 0)
    v.init_vars()
    v.set_hemisphere('north')
    assert 'Average energy' in v.available()
    with pytest.raises(ValueError, match='grid'):
        v['Average energy']


def test_remix_set_hemisphere_without_init_vars(mix_file):
    r = remixmod.remix(mix_file, 0)
    r.set_hemisphere('south')
    assert r.Initialized
    assert np.array_equal(r['sigmap'], r.ion['Pedersen conductance SOUTH'][:, ::-1])


def test_reader_is_picklable(reader):
    """Readers (with their default registry) must survive pickling, e.g. to
    be handed to a multiprocessing worker."""
    import pickle
    fresh = type(reader)(reader.ion.h5file, 0)
    pickle.loads(pickle.dumps(fresh))

    raw = CASES[reader.kind]['raw']
    reader['joule']  # a computed variable with data
    clone = pickle.loads(pickle.dumps(reader))
    for name in ('sigmap', 'current', 'joule', raw):
        assert np.array_equal(clone[name], reader[name])
    clone.set_hemisphere('south')
    reader.set_hemisphere('south')
    for name in ('current', 'joule'):
        assert np.array_equal(clone[name], reader[name])


def test_ion_boxes_inset_and_cpcp(reader):
    """msphpic's ionosphere insets work from any reader: two panels, no
    colorbars, and a CPCP per hemisphere from the reader's potential."""
    import matplotlib.gridspec as gridspec
    import kaipy.gamera.msphViz as mviz
    fig = plt.figure()
    axs = mviz.AddIonBoxes(gridspec.GridSpec(1, 1, figure=fig)[0, 0], reader)
    assert len(axs) == 2
    assert len(fig.axes) == 2  # inset mode draws no colorbar
    cpcp = mviz.GetIonCPCP(reader)
    for h, value in zip(('NORTH', 'SOUTH'), cpcp):
        reader.set_hemisphere(h)
        assert value == pytest.approx(reader['potential'].max() - reader['potential'].min())
    plt.close('all')
