"""
Reader/plotting class for the "Volt" (Voltron electrostatic potential/FAC)
component of a split-apart Voltron run (e.g. msphere.volt.h5).

The legacy combined REMIX file (kaipy.remix.remix) stored the northern and
southern hemispheres as two separate, pre-split 2D arrays. The newer Volt
output file instead stores a single global grid (X, Y at the file root)
and, per Step# group, global fields ('Potential_total', and
'TubeShell/J11i' for the field-aligned current) that span both hemispheres,
stacked along the grid's colatitude axis (axis 1 here; the Volt grid's
other axis, 0, is already a periodic azimuthal/phi axis that repeats its
first grid point at the end, so unlike kaipy.remix.dk it needs no explicit
"closing"). Hemisphere selection is a cheap view/flip
(kaipy.remix._gridutils.split_hemisphere) applied to the loaded global
grid/fields, not a separate read -- see `init_vars`/`set_hemisphere` below.
The shared reader interface (any dataset by name, add_variable, load,
available, plot) is documented in kaipy.remix._ionoreader.

As with kaipy.remix.dk (and unlike the legacy REMIX corner grid), the Volt
grid and its field data share the exact same shape: each field value is
defined at the same point as its corresponding (X, Y).
"""

from kaipy.remix._lazydata import LazyStepData
from kaipy.remix._ionoreader import GlobalGridReader, Ri, upward_fac, joule_mW  # noqa: F401 (Ri kept for callers)

# Axis of the Volt global grid/field arrays along which colatitude (theta)
# varies (the other axis, 0, is the periodic azimuthal/phi direction, which
# is already closed since it repeats its first grid point at the end).
THETA_AXIS = 1
PHI_AXIS = 0


class LazyVoltData(LazyStepData):
	r"""
	Lazily-loading, read-only mapping over the Volt Step data (global grid,
	both hemispheres together). See kaipy.remix._lazydata.LazyStepData for
	the shared lazy-read/cache/preload behavior.

	The 'TubeShell' subgroup (e.g. 'J11i') lives one level deeper than the
	Step-level datasets (e.g. 'Potential_total'); this subclass maps its
	keys to that nested path.
	"""

	_root_keys = frozenset({'X', 'Y', 'Z'})

	def _discover(self, f):
		step_grp = f[self._group]
		if 'TubeShell' in step_grp:
			self._tubeshell_keys = frozenset(step_grp['TubeShell'].keys())
		else:
			self._tubeshell_keys = frozenset()
		self._step_keys = self._step_keys - {'TubeShell'}

	def _path_for(self, key):
		if key in self._step_keys:
			return key
		if key in self._tubeshell_keys:
			return 'TubeShell/' + key
		return None

	def _extra_keys(self):
		return self._tubeshell_keys


class volt(GlobalGridReader):
	r"""
	A class for handling and plotting electrostatic potential and
	field-aligned current data from the Volt component of a split-apart
	Voltron run.

	Args:
		h5file (str): The path to the Volt file in HDF5 format.
		step (int): The step number of the data to be loaded.

	Attributes:
		ion (LazyVoltData): A lazily-loading, dict-like mapping of the
			global (both-hemisphere) grid coordinates and Step fields.
		Initialized (bool): Whether init_vars has been called yet.
		grid (dict): The current hemisphere's 'X', 'Y', 'R', 'THETA' arrays,
			populated by set_hemisphere.
		variables (dict): The variable registry: limits, plotting metadata
			and (for the selected hemisphere) data of each variable.

	Typical usage:

		>>> v = volt('msphere.volt.h5', 10)
		>>> v.init_vars()                    # load this Step's global data
		>>> v.set_hemisphere('north')        # cheap: slice the loaded data
		>>> fac = v['current']
		>>> v['avgBeta']                     # any grid-shaped dataset, by name

	`init_vars(variables=[...])` restricts which fields are loaded (e.g. to
	skip potential/current entirely if only conductance is needed); any
	field not requested there is still available on first access (via `[]`
	or `plot()`), fetched from disk once and reused for either hemisphere.
	Cell-centred datasets (e.g. 'Average energy', one point smaller than the
	grid in each direction) are not supported and raise ValueError.
	"""

	_LAZY = LazyVoltData
	THETA_AXIS = THETA_AXIS
	PHI_AXIS = PHI_AXIS
	_NAME = 'volt'
	_Z_KEY = 'Z'
	_DEFAULT_VARIABLES = {
		# Prefer the base potential for plotting; fall back to the total.
		'potential': dict(source=('Potential_base', 'Potential_total'), vmin=-100, vmax=100,
						  label=r'Potential [kV]', cmap='RdBu_r', fmt='%.1f'),
		# J11i is stored along B; 'current' is upward=positive in both hemispheres
		# (the raw dataset is still available as v['J11i'])
		'current': dict(source='J11i', transform=upward_fac, vmin=-1.5, vmax=1.5,
						label=r'Current density [$\mu$A/m$^2$]', cmap='RdBu_r', fmt='%.1f'),
		'sigmap': dict(source='Pedersen conductance', vmin=1, vmax=20,
					   label=r'Pedersen conductance [S]', cmap=None, fmt='%.1f'),
		'sigmah': dict(source='Hall conductance', vmin=2, vmax=40,
					   label=r'Hall conductance [S]', cmap=None, fmt='%.1f'),
		'joule': dict(func=joule_mW, depends=('potential', 'sigmap'),
					  vmin=0, vmax=10, label=r'Joule heating [mW/m$^2$]', cmap='inferno', fmt='%.1f'),
	}

	@property
	def _potential_key(self):
		"""Dataset used for 'potential' ('Potential_base' if present, else 'Potential_total')."""
		return self._pick_source(self.variables['potential'])

	def _resolve_potential_key(self):
		key = self._potential_key
		if key is None:
			raise KeyError("Neither 'Potential_base' nor 'Potential_total' found in Volt Step data.")
		return key
