import pytest
import numpy as np
import h5py
import datetime
from astropy.time import Time
from kaipy.gamera.magsphere import GamsphPipe

Ni = 32
Nj = 24
Nk = 48

Nlat = 44
Nlon = 360

def write_mix_h5(file_path,mjds=None):
    lat = np.arange(Nlat+1)
    long = np.arange(Nlon+1)
    X = np.outer(np.sin(np.radians(lat)), np.cos(np.radians(long)))
    Y = np.outer(np.sin(np.radians(lat)), np.sin(np.radians(long)))
    if mjds is None:
        mjds = []
        suppliedMJDs = False
    else:
        suppliedMJDs = True
    with h5py.File(file_path, 'w') as f:
        f.create_dataset("X", data=X)
        f.create_dataset("Y", data=Y)
        for i in range(3):
            grp = f.create_group("Step#{}".format(i))
            grp.attrs['time'] = np.double(i)
            if suppliedMJDs:
                mjd = mjds[i]
            else:
                mjd = Time(datetime.datetime.now()).mjd
                mjds.append(mjd)
            grp.attrs['MJD'] = mjd
            grp.attrs['timestep'] = i
            grp.create_dataset("Potential NORTH", data=np.zeros((Nlat, Nlon)))
            grp.create_dataset("Potential SOUTH", data=np.zeros((Nlat, Nlon)))
            grp.create_dataset("Field-aligned current NORTH", data=np.zeros((Nlat, Nlon)))
            grp.create_dataset("Field-aligned current SOUTH", data=np.zeros((Nlat, Nlon)))
            grp.create_dataset("Pedersen conductance NORTH", data=np.zeros((Nlat, Nlon)))
            grp.create_dataset("Pedersen conductance SOUTH", data=np.zeros((Nlat, Nlon)))
            grp.create_dataset("Hall conductance NORTH", data=np.zeros((Nlat, Nlon)))
            grp.create_dataset("Hall conductance SOUTH", data=np.zeros((Nlat, Nlon)))
            grp.create_dataset("Average energy NORTH", data=np.zeros((Nlat, Nlon)))
            grp.create_dataset("Average energy SOUTH", data=np.zeros((Nlat, Nlon)))
            grp.create_dataset("Number flux NORTH", data=np.zeros((Nlat, Nlon)))
            grp.create_dataset("Number flux SOUTH", data=np.zeros((Nlat, Nlon)))
            grp.create_dataset("RCM beta NORTH", data=np.zeros((Nlat, Nlon)))
            grp.create_dataset("RCM beta SOUTH", data=np.zeros((Nlat, Nlon)))
            grp.create_dataset("Mono potential drop NORTH", data=np.zeros((Nlat, Nlon)))
            grp.create_dataset("Mono potential drop SOUTH", data=np.zeros((Nlat, Nlon)))
            grp.create_dataset("Auroral model type NORTH", data=np.zeros((Nlat, Nlon)))
            grp.create_dataset("Auroral model type SOUTH", data=np.zeros((Nlat, Nlon)))

    return file_path

@pytest.fixture
def gamera_pipe(tmpdir):
    # Create a temporary directory and file structure for testing
    fdir = tmpdir.mkdir("data")
    ftag = "test"
    file_path = fdir.join("test.gam.h5")
    print(f'file_path: {file_path}')
    mjds = []
    with h5py.File(file_path, 'w') as f:
        f.create_dataset("X", data=np.linspace(-100, 100, Ni+1).reshape(Ni+1, 1, 1).repeat(Nj+1, axis=1).repeat(Nk+1, axis=2).T)
        f.create_dataset("Y", data=np.linspace(-100, 100, Nj+1).reshape(1, Nj+1, 1).repeat(Ni+1, axis=0).repeat(Nk+1, axis=2).T)
        f.create_dataset("Z", data=np.linspace(-100, 100, Nk+1).reshape(1, 1, Nk+1).repeat(Ni+1, axis=0).repeat(Nj+1, axis=1).T)
        f.create_dataset("dV", data=np.zeros((Ni, Nj, Nk)).T)
        for i in range(3):
            grp = f.create_group("Step#{}".format(i))
            grp.attrs['time'] = np.double(i)
            mjd = Time(datetime.datetime.now()).mjd
            grp.attrs['MJD'] = mjd
            mjds.append(mjd)
            grp.attrs['timestep'] = i
            grp.create_dataset("D", data=np.zeros((Ni, Nj, Nk)).T)
            grp.create_dataset("P", data=np.zeros((Ni, Nj, Nk)).T)
            grp.create_dataset("Bx", data=np.zeros((Ni, Nj, Nk)).T)
            grp.create_dataset("By", data=np.zeros((Ni, Nj, Nk)).T)
            grp.create_dataset("Bz", data=np.zeros((Ni, Nj, Nk)).T)
            grp.create_dataset("Vx", data=np.zeros((Ni, Nj, Nk)).T)
            grp.create_dataset("Vy", data=np.zeros((Ni, Nj, Nk)).T)
            grp.create_dataset("Vz", data=np.zeros((Ni, Nj, Nk)).T)
            grp.create_dataset("Jx", data=np.zeros((Ni, Nj, Nk)).T)
            grp.create_dataset("Jy", data=np.zeros((Ni, Nj, Nk)).T)
            grp.create_dataset("Jz", data=np.zeros((Ni, Nj, Nk)).T)
    file_path = fdir.join("test.mix.h5")
    file_path = write_mix_h5(file_path)

    return GamsphPipe(str(fdir), ftag, doFast=True, uID="Earth")

@pytest.fixture
def mix_file(tmpdir):
    fdir = tmpdir.mkdir("data")
    ftag = "test"
    file_path = fdir.join("test.mix.h5")
    file_path = write_mix_h5(file_path)
    return file_path

def pytest_addoption(parser):
    parser.addoption(
        "--runslow", action="store_true", default=False, help="run tests marked as slow"
    )

def pytest_runtest_setup(item):
    if "slow" in item.keywords and not item.config.getoption("--runslow"):
        pytest.skip("need --runslow option to run")

# ---------------------------------------------------------------------------
# Synthetic split-apart Voltron "DK" (msphere.dk.h5) and "Volt"
# (msphere.volt.h5) files, used by tests/remix/test_dk.py and test_volt.py.
#
# DK layout (mirrors a real msphere.dk.h5, which is (360, 270)):
#   root X, Y with shape (DK_NPHI, DK_NTHETA); phi along axis 0, NOT closed
#   (no repeated seam point); colatitude along axis 1, cell-centred, from
#   the north pole to the south pole. Per Step#N, flat datasets of the same
#   shape (see DK_STEP_DATASETS), each with 'Units'/'Description' attrs.
#
# Volt layout (mirrors a real msphere.volt.h5, which is (361, 271)):
#   root X, Y, Z with shape (VOLT_NPHI, VOLT_NTHETA); phi along axis 0
#   already closed (last row repeats the first); colatitude along axis 1 on
#   corners, from the north pole (r=0) to the south pole. Per Step#N:
#   corner fields (VOLT_CORNER_DATASETS), cell-centred precipitation fields
#   (VOLT_CELL_DATASETS, shape (VOLT_NPHI-1, VOLT_NTHETA-1)) and a nested
#   'TubeShell' group (VOLT_TUBESHELL_DATASETS, corner shape).
#
# Note: the real Volt theta length is odd (equator ring shared by both
# hemispheres, see kaipy.remix._gridutils.split_hemisphere). test_volt.py
# assumes NTHETA//2 elements per hemisphere, which split_hemisphere only
# yields for an even length, so VOLT_NTHETA is even here.
# ---------------------------------------------------------------------------

DK_NPHI = 24
DK_NTHETA = 16
DK_NSTEPS = 2

VOLT_NPHI = 25    # closed: 24 distinct azimuths + repeated seam row
VOLT_NTHETA = 18
VOLT_NSTEPS = 2

DK_STEP_DATASETS = {
    # name: (Units, Description)
    'Auroral type': ('', 'DESCRIPTION'),
    'Average energy': ('keV', 'DESCRIPTION'),
    'Field-aligned current': ('microA/m2', 'DESCRIPTION'),
    'Hall conductance': ('S', 'DESCRIPTION'),
    'MHD average energy': ('keV', 'DESCRIPTION'),
    'MHD number flux': ('1/cm2/s', 'DESCRIPTION'),
    'Mono potential drop': ('kV', 'DESCRIPTION'),
    'Number flux': ('1/cm2/s', 'DESCRIPTION'),
    'Pedersen conductance': ('S', 'DESCRIPTION'),
    'Potential': ('kV', 'DESCRIPTION'),
    'RCM beta': ('', 'DESCRIPTION'),
}

VOLT_CORNER_DATASETS = {
    'Potential_base': ('kV', 'Original potential without corotation'),
    'Potential_total': ('kV', 'Ionospheric electrostatic potential (ExB + corotation)'),
    'Potential_corot': ('kV', 'Corotation potential'),
    'Pedersen conductance': ('S', 'Pedersen conductance'),
    'Hall conductance': ('S', 'Hall conductance'),
}

VOLT_CELL_DATASETS = {
    'Average energy': ('keV', 'DK precipitation mean average energy'),
    'Number flux': ('1/cm2/s', 'DK precipitation number flux'),
    'Auroral type': ('', 'DK auroral type'),
}

VOLT_TUBESHELL_DATASETS = {
    'J11i': ('muA/m^2', 'DESCRIPTION'),
    'bVol': ('Rp/nT', 'DESCRIPTION'),
    'topo': ('enum', 'DESCRIPTION'),
}


def _dk_angles():
    """(phi, colat) 2D arrays, shape (DK_NPHI, DK_NTHETA), cell-centred colat."""
    phi = 2. * np.pi * np.arange(DK_NPHI) / DK_NPHI
    colat = np.pi * (np.arange(DK_NTHETA) + 0.5) / DK_NTHETA
    return np.meshgrid(phi, colat, indexing='ij')


def _volt_angles(cell=False):
    """(phi, colat) 2D arrays on the Volt corner grid (or its cell centres)."""
    phi = 2. * np.pi * np.arange(VOLT_NPHI) / (VOLT_NPHI - 1)  # 0 .. 2pi
    colat = np.pi * np.arange(VOLT_NTHETA) / (VOLT_NTHETA - 1)
    if cell:
        phi = 0.5 * (phi[:-1] + phi[1:])
        colat = 0.5 * (colat[:-1] + colat[1:])
    else:
        phi[-1] = phi[0]  # closed loop: last row repeats the first exactly
    return np.meshgrid(phi, colat, indexing='ij')


def _synthetic_field(name, step, phi, colat):
    """Deterministic, smooth, step-dependent synthetic field for `name`."""
    s = np.sin(colat)
    c = np.cos(colat)
    seed = sum(ord(ch) for ch in name) % 7
    k = 1. + 0.25 * step
    if name in ('Pedersen conductance', 'Hall conductance'):
        base = 5. if name.startswith('P') else 10.
        return base * k + 2. * s * (1. + np.cos(phi)) + 0.5 * c
    if name in ('Average energy', 'MHD average energy'):
        return k * (1. + 3. * s ** 2 * (1. + 0.5 * np.sin(phi))) + 0.1 * c
    if name in ('Number flux', 'MHD number flux'):
        return 1.e8 * k * (1. + s * (1. + np.cos(phi + seed))) + 1.e6 * c
    if name == 'Auroral type':
        return np.mod(np.floor(4. * s + step) + (phi > np.pi), 4.)
    if name.startswith('Potential') or name == 'Mono potential drop':
        return 30. * k * s * np.sin(phi + 0.1 * seed) + 2. * c + seed
    if name in ('Field-aligned current', 'J11i'):
        return k * s * np.cos(phi) * (1. + 0.3 * c) + 0.05 * c
    return k * (seed + s * np.cos(phi) + 0.2 * c)


def dk_grid():
    """Return the synthetic DK root grid (X, Y), each (DK_NPHI, DK_NTHETA)."""
    phi, colat = _dk_angles()
    r = np.sin(colat)
    return r * np.cos(phi), r * np.sin(phi)


def dk_dataset(name, step):
    """Return the synthetic DK Step#`step` dataset `name` as written to disk."""
    phi, colat = _dk_angles()
    return _synthetic_field(name, step, phi, colat)


def volt_grid():
    """Return the synthetic Volt root grid (X, Y), each (VOLT_NPHI, VOLT_NTHETA)."""
    phi, colat = _volt_angles()
    r = np.sin(colat)
    return r * np.cos(phi), r * np.sin(phi)


def volt_dataset(name, step):
    """Return the synthetic Volt Step#`step` dataset `name` (incl. TubeShell ones)."""
    phi, colat = _volt_angles(cell=name in VOLT_CELL_DATASETS)
    return _synthetic_field(name, step, phi, colat)


def _write_ds(grp, name, data, units, desc):
    ds = grp.create_dataset(name, data=data)
    ds.attrs['Units'] = np.bytes_(units)
    ds.attrs['Description'] = np.bytes_(desc)
    return ds


def write_dk_h5(file_path, nsteps=DK_NSTEPS):
    X, Y = dk_grid()
    with h5py.File(file_path, 'w') as f:
        f.attrs['UnitsID'] = np.bytes_('DragonKing')
        _write_ds(f, 'X', X, 'unit sphere', 'DESCRIPTION')
        _write_ds(f, 'Y', Y, 'unit sphere', 'DESCRIPTION')
        for i in range(nsteps):
            grp = f.create_group('Step#{}'.format(i))
            grp.attrs['time'] = np.double(60. * i)
            grp.attrs['MJD'] = 61059. + 60. * i / 86400.
            for name, (units, desc) in DK_STEP_DATASETS.items():
                _write_ds(grp, name, dk_dataset(name, i), units, desc)
    return file_path


def write_volt_h5(file_path, nsteps=VOLT_NSTEPS, with_base=False, with_hall=True):
    """
    Write a synthetic Volt file. `with_base` adds 'Potential_base' (which the
    reader prefers over 'Potential_total'); `with_hall=False` omits the
    optional 'Hall conductance'.
    """
    phi, colat = _volt_angles()
    X, Y = volt_grid()
    Z = np.cos(colat)
    with h5py.File(file_path, 'w') as f:
        f.attrs['UnitsID'] = np.bytes_('VOLTRON')
        for name, arr in (('X', X), ('Y', Y), ('Z', Z)):
            _write_ds(f, name, arr, 'Rp', 'DESCRIPTION')
        for i in range(nsteps):
            grp = f.create_group('Step#{}'.format(i))
            grp.attrs['time'] = np.double(60. * i)
            grp.attrs['MJD'] = 61059. + 60. * i / 86400.
            grp.attrs['timestep'] = np.int32(i)
            for name, (units, desc) in VOLT_CORNER_DATASETS.items():
                if name == 'Potential_base' and not with_base:
                    continue
                if name == 'Hall conductance' and not with_hall:
                    continue
                _write_ds(grp, name, volt_dataset(name, i), units, desc)
            for name, (units, desc) in VOLT_CELL_DATASETS.items():
                _write_ds(grp, name, volt_dataset(name, i), units, desc)
            tsg = grp.create_group('TubeShell')
            for name, (units, desc) in VOLT_TUBESHELL_DATASETS.items():
                _write_ds(tsg, name, volt_dataset(name, i), units, desc)
    return file_path


@pytest.fixture
def dk_file(tmpdir):
    """Synthetic msphere.dk.h5 (DK_NSTEPS steps)."""
    return write_dk_h5(str(tmpdir.join('msphere.dk.h5')))


@pytest.fixture
def volt_file(tmpdir):
    """Synthetic msphere.volt.h5 with 'Potential_total' only (no 'Potential_base')."""
    return write_volt_h5(str(tmpdir.join('msphere.volt.h5')))


@pytest.fixture
def volt_file_base(tmpdir):
    """Synthetic Volt file with 'Potential_base' present and 'Hall conductance' absent."""
    return write_volt_h5(str(tmpdir.join('msphere_base.volt.h5')),
                         with_base=True, with_hall=False)
