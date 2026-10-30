"""
Reader/plotting class for the "DK" ionospheric precipitation component of a
split-apart Voltron run (e.g. msphere.dk.h5).

The legacy combined REMIX file (kaipy.remix.remix) stored the northern and
southern hemispheres as two separate, pre-split 2D arrays. The newer DK
output file instead stores a single global grid (X, Y at the file root) and,
per Step# group, global fields (e.g. 'Average energy', 'Pedersen
conductance') that span both hemispheres, stacked along the grid's
colatitude axis (axis 1 -- see THETA_AXIS below; verified directly against a
real msphere.dk.h5: X/Y shape is (360, 270), r=sqrt(X^2+Y^2) is exactly
constant along axis 0 at fixed axis-1 index and sweeps pole->equator->pole
along axis 1 at fixed axis-0 index, with axis 0 tracing a full periodic
360-point/1-degree azimuthal ring). Hemisphere selection is a cheap
view/flip (kaipy.remix._gridutils.split_hemisphere) applied to the loaded
global grid/fields, not a separate read -- see `init_vars`/`set_hemisphere`
below. The shared reader interface (any dataset by name, add_variable, load,
available, plot) is documented in kaipy.remix._ionoreader.

Unlike the legacy REMIX file, where the grid (X, Y) was one cell bigger in
each direction than the field data (i.e. a corner grid with cell-centered
data), the DK grid and field data here share the exact same shape: each
field value is defined at the same point as its corresponding (X, Y).
"""

from kaipy.remix._lazydata import LazyStepData
from kaipy.remix._ionoreader import GlobalGridReader, Ri, upward_fac, EnergyFlux, joule_mW  # noqa: F401 (Ri kept for callers)

# Axis of the DK global grid/field arrays along which colatitude (theta)
# varies (the other axis, 0, is the periodic azimuthal/phi direction).
THETA_AXIS = 1
# The DK phi axis does not repeat its first grid point at the end, so it
# must be explicitly closed before splitting into hemispheres to avoid a
# gap at the phi=0/phi=2*pi seam when plotting.
PHI_AXIS = 0


class LazyDKData(LazyStepData):
	r"""
	Lazily-loading, read-only mapping over the DK Step data (global grid,
	both hemispheres together). See kaipy.remix._lazydata.LazyStepData for
	the shared lazy-read/cache/preload behavior; DK's Step group is flat
	(no nested subgroups), so no overrides are needed beyond `_root_keys`.
	"""

	_root_keys = frozenset({'X', 'Y'})


class dk(GlobalGridReader):
	r"""
	A class for handling and plotting ionospheric precipitation data from
	the DK component of a split-apart Voltron run.

	Args:
		h5file (str): The path to the DK file in HDF5 format.
		step (int): The step number of the data to be loaded.

	Attributes:
		ion (LazyDKData): A lazily-loading, dict-like mapping of the global
			(both-hemisphere) grid coordinates and Step fields.
		Initialized (bool): Whether init_vars has been called yet.
		grid (dict): The current hemisphere's 'X', 'Y', 'R', 'THETA' arrays,
			populated by set_hemisphere.
		variables (dict): The variable registry: limits, plotting metadata
			and (for the selected hemisphere) data of each variable.

	Typical usage:

		>>> d = dk('msphere.dk.h5', 10)
		>>> d.init_vars()             # load this Step's global data
		>>> d.set_hemisphere('north')  # cheap: slice the loaded data
		>>> sigmap = d['sigmap']
		>>> joule = d['joule']  # computed on first access
		>>> d['MHD number flux']  # any dataset in the file, by name

	`init_vars(variables=[...])` restricts which fields are loaded (e.g. to
	skip precipitation fields if only conductance is needed); any field not
	requested there is still available on first access (via `[]`/`plot()`),
	fetched from disk once and reused for either hemisphere.
	"""

	_LAZY = LazyDKData
	THETA_AXIS = THETA_AXIS
	PHI_AXIS = PHI_AXIS
	_CLOSE_PHI = True
	_NAME = 'dk'
	_DEFAULT_VARIABLES = {
		'potential': dict(source='Potential', vmin=-100, vmax=100,
						  label=r'Potential [kV]', cmap='RdBu_r', fmt='%.1f'),
		# stored along B; 'current' is upward=positive in both hemispheres
		# (the raw dataset is still available as d['Field-aligned current'])
		'current': dict(source='Field-aligned current', transform=upward_fac, vmin=-1.5, vmax=1.5,
						label=r'Current density [$\mu$A/m$^2$]', cmap='RdBu_r', fmt='%.1f'),
		'sigmap': dict(source='Pedersen conductance', vmin=1, vmax=20,
					   label=r'Pedersen conductance [S]', cmap=None, fmt='%.1f'),
		'sigmah': dict(source='Hall conductance', vmin=2, vmax=40,
					   label=r'Hall conductance [S]', cmap=None, fmt='%.1f'),
		'energy': dict(source='Average energy', vmin=0, vmax=20,
					   label=r'Energy [keV]', cmap='inferno', fmt='%.1f'),
		'flux': dict(source='Number flux', vmin=0, vmax=1.e9,
					 label=r'Flux [1/cm$^2$s]', cmap='inferno', fmt='%.1e'),
		'eflux': dict(func=EnergyFlux('energy', 'flux'), depends=('energy', 'flux'),
					  vmin=0, vmax=10., label=r'Energy flux [erg/cm$^2$s]', cmap='inferno', fmt='%.1f'),
		'joule': dict(func=joule_mW, depends=('potential', 'sigmap'),
					  vmin=0, vmax=10, label=r'Joule heating [mW/m$^2$]', cmap='inferno', fmt='%.1f'),
		'amtype': dict(source='Auroral type', vmin=0, vmax=3),
	}
