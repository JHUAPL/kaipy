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

As with kaipy.remix.dk (and unlike the legacy REMIX corner grid), the Volt
grid and its field data share the exact same shape: each field value is
defined at the same point as its corresponding (X, Y).
"""

import collections.abc

from kaipy.remix._lazydata import LazyStepData
from kaipy.remix._gridutils import _grid_to_spherical, split_hemisphere, plot_polar_field, polar_efield
from kaipy.kdefs import RionE

# Axis of the Volt global grid/field arrays along which colatitude (theta)
# varies (the other axis, 0, is the periodic azimuthal/phi direction, which
# is already closed since it repeats its first grid point at the end).
THETA_AXIS = 1
PHI_AXIS = 0
Ri = RionE  # radius of ionosphere in 1000 km


class LazyVoltData(LazyStepData):
	r"""
	Lazily-loading, read-only mapping over the Volt Step data (global grid,
	both hemispheres together). See kaipy.remix._lazydata.LazyStepData for
	the shared lazy-read/cache/preload behavior.

	The 'TubeShell' subgroup (e.g. 'J11i') lives one level deeper than the
	Step-level datasets (e.g. 'Potential_total'); this subclass maps its
	keys to that nested path.
	"""

	_root_keys = frozenset({'X', 'Y'})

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


class volt(collections.abc.Mapping):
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
		variables (dict): Data limits (and, after set_hemisphere, data) for
			each supported field.

	Typical usage:

		>>> v = volt('msphere.volt.h5', 10)
		>>> v.init_vars()                    # load this Step's global data
		>>> v.set_hemisphere('north')        # cheap: slice the loaded data
		>>> fac = v['current']

	`init_vars(variables=[...])` restricts which fields are loaded (e.g. to
	skip potential/current entirely if only conductance is needed); any
	field not requested there is still available on first access (via `[]`
	or `plot()`), fetched from disk once and reused for either hemisphere.
	"""

	_SOURCE_KEYS = {
		'current': 'J11i',
		'sigmap': 'Pedersen conductance',
		'sigmah': 'Hall conductance',
	}

	def __init__(self, h5file, step):
		self.ion = LazyVoltData(h5file, step)
		self.Initialized = False
		self.grid = {}
		self._global_grid = {}
		self._global_variables = {}
		self._potential_key = None
		self._active_hemisphere = None

		self.variables = {
			'potential': {'min': -100, 'max': 100},
			'current': {'min': -1.5, 'max': 1.5},
			'sigmap': {'min': 1, 'max': 20},
			'sigmah': {'min': 2, 'max': 40},
			'joule': {'min': 0, 'max': 10},
		}

	def __getitem__(self, key):
		if not self.Initialized or self._active_hemisphere is None:
			raise RuntimeError(
				"Call init_vars() then set_hemisphere('NORTH'|'SOUTH') before accessing data by key."
			)
		if key in ('X', 'Y', 'R', 'THETA'):
			return self.grid[key]
		if key in self.variables:
			self._ensure_var(key)
			return self.variables[key]['data']
		raise KeyError(key)

	def __contains__(self, key):
		if not self.Initialized or self._active_hemisphere is None:
			return False
		return key in ('X', 'Y', 'R', 'THETA') or key in self.variables

	def __iter__(self):
		if not self.Initialized or self._active_hemisphere is None:
			return iter(())
		return iter(['X', 'Y', 'R', 'THETA'] + list(self.variables.keys()))

	def __len__(self):
		return sum(1 for _ in self)

	def get_spherical(self, x, y):
		"""
		Convert Cartesian coordinates (x, y) to spherical coordinates (r, theta).

		_grid_to_spherical fixes up the azimuthal wraparound point (theta
		just shy of 2*pi at the seam) assuming the azimuthal/phi direction
		varies along axis 1 of its input, which is the convention used by
		the legacy REMIX grid and by kaipy.remix.dk. The Volt grid is
		transposed relative to that (phi varies along axis 0, theta along
		axis 1, see THETA_AXIS above), so x and y are transposed before the
		call and the result transposed back, to get the wraparound fix
		applied along the correct (phi) axis.

		Parameters:
			x (ndarray): Array of x-coordinates.
			y (ndarray): Array of y-coordinates.

		Returns:
			r (ndarray): Array of radial distances.
			theta (ndarray): Array of azimuthal angles in radians.
		"""
		r, theta = _grid_to_spherical(x.T, y.T)
		return r.T, theta.T

	def _resolve_potential_key(self):
		"""Prefer base potential for plotting; fall back to total if unavailable."""
		if self._potential_key is None:
			if 'Potential_base' in self.ion:
				self._potential_key = 'Potential_base'
			elif 'Potential_total' in self.ion:
				self._potential_key = 'Potential_total'
			else:
				raise KeyError("Neither 'Potential_base' nor 'Potential_total' found in Volt Step data.")
		return self._potential_key

	def init_vars(self, variables=None):
		"""
		Load this Step's global (both-hemisphere) data in one batched HDF5
		read, restricted to `variables` if given.

		Args:
			variables (list of str, optional): Which of 'potential',
				'current', 'sigmap', 'sigmah', 'joule' to load now (default:
				all). Anything left out is simply not read yet; it is still
				available on first access via `[]`/`plot()`, fetched from
				disk (once, for both hemispheres) at that point.

		Returns:
			None
		"""
		names = list(self.variables.keys()) if variables is None else list(variables)
		need = set(names)
		if 'joule' in need:
			need |= {'potential', 'sigmap'}

		keys = {'X', 'Y'}
		if 'potential' in need:
			keys.add(self._resolve_potential_key())
		for name, key in self._SOURCE_KEYS.items():
			if name in need:
				keys.add(key)
		self.ion.preload(keys)

		x, y = self.ion['X'], self.ion['Y']
		r, theta = self.get_spherical(x, y)
		self._global_grid = {'X': x, 'Y': y, 'R': r, 'THETA': theta}

		self._global_variables = {}
		if 'potential' in need:
			self._global_variables['potential'] = self.ion[self._potential_key]
		for name, key in self._SOURCE_KEYS.items():
			if name in need and key in self.ion:
				self._global_variables[name] = self.ion[key]

		self.Initialized = True
		self._active_hemisphere = None
		self.grid = {}
		for var in self.variables.values():
			var.pop('data', None)

	def set_hemisphere(self, hemisphere):
		"""
		Select a hemisphere view. This just slices (view/flip, no copy or
		re-read) the arrays already loaded by init_vars.
		"""
		if not self.Initialized:
			raise RuntimeError("Call init_vars() before selecting a hemisphere.")
		h = hemisphere.upper()
		if h not in ('NORTH', 'SOUTH'):
			raise ValueError("hemisphere must be 'NORTH' or 'SOUTH'")

		self._active_hemisphere = h
		self.grid = {k: split_hemisphere(v, h, THETA_AXIS) for k, v in self._global_grid.items()}
		for name in self.variables:
			self.variables[name].pop('data', None)
		for name, gdata in self._global_variables.items():
			self.variables[name]['data'] = split_hemisphere(gdata, h, THETA_AXIS)

	def _ensure_var(self, name):
		"""Ensure `name` has data for the active hemisphere, loading it on demand if init_vars didn't."""
		if self._active_hemisphere is None:
			raise RuntimeError("Call init_vars() and set_hemisphere() first.")
		if 'data' in self.variables[name]:
			return
		if name == 'joule':
			self._finalize_joule()
			return

		key = self._resolve_potential_key() if name == 'potential' else self._SOURCE_KEYS.get(name)
		if key is None:
			raise KeyError(name)
		if key not in self.ion:
			raise KeyError("Volt dataset '%s' is not available in Step#%d" % (key, self.ion.step))
		# One-time global read, reusable for either hemisphere afterward.
		self._global_variables[name] = self.ion[key]
		self.variables[name]['data'] = split_hemisphere(
			self._global_variables[name], self._active_hemisphere, THETA_AXIS
		)

	def efield(self, ri=Ri * 1e3):
		"""Calculate E-field components from the current hemisphere potential."""
		if self._active_hemisphere is None:
			raise RuntimeError("Call init_vars() and set_hemisphere() before efield().")
		self._ensure_var('potential')
		Psi = self.variables['potential']['data']
		context = 'volt Step#%d %s' % (self.ion.step, self._active_hemisphere)
		return polar_efield(Psi, self.grid['R'], self.grid['THETA'], THETA_AXIS, PHI_AXIS, ri, context=context)

	def joule(self):
		"""Calculate Joule heating in W/m^2 using Volt potential and SigmaP."""
		self._ensure_var('sigmap')
		etheta, ephi = self.efield()
		SigmaP = self.variables['sigmap']['data']
		return SigmaP * (etheta ** 2 + ephi ** 2)

	def _finalize_joule(self):
		self.variables['joule']['data'] = self.joule() * 1.e3

	def plot(self, varname, contour_step=15., min_lat=45., gs=None,
			 doCB=True, doCBVert=True, hemisphere=None):
		"""
		Plot the specified Volt variable on a polar grid for the currently
		selected hemisphere.

		Args:
			varname (str): One of 'potential', 'current', 'sigmap', 'sigmah', 'joule'.
			contour_step (float): Spacing in kV between overplotted potential
				contours on the 'current' panel -- see
				kaipy.remix._gridutils.plot_polar_field/contour_levels.
			min_lat (float): Lowest latitude (in degrees) to show; crops the
				plotted view (grid circles/axis limit) without slicing the
				underlying data, which always covers the full hemisphere (Volt's
				grid extends all the way to the equator).
			gs (GridSpec): The GridSpec cell to use for subplot placement
				(default: None, i.e. a full-figure Axes is created).
			doCB (bool): Whether to show the colorbar.
			doCBVert (bool): Whether the colorbar is vertical.
			hemisphere (str, optional): If given, calls set_hemisphere(hemisphere) first.

		Returns:
			ax (AxesSubplot): The AxesSubplot object containing the plot.

		Raises:
			RuntimeError: If the variables have not been initialized for the
				specific hemisphere.
		"""
		import matplotlib.cm as cm
		import matplotlib.pyplot as plt

		if hemisphere is not None:
			self.set_hemisphere(hemisphere)

		if not self.Initialized or self._active_hemisphere is None:
			raise RuntimeError(
				"Call init_vars() and select hemisphere with set_hemisphere() (or pass hemisphere=...) prior to plotting."
			)

		cblabels = {
			'potential': r'Potential [kV]',
			'current': r'Current density [$\mu$A/m$^2$]',
			'sigmap': r'Pedersen conductance [S]',
			'sigmah': r'Hall conductance [S]',
			'joule': r'Joule heating [mW/m$^2$]',
		}
		cmaps = {
			'potential': cm.RdBu_r,
			'current': cm.RdBu_r,
			'sigmap': None,
			'sigmah': None,
			'joule': cm.inferno,
		}

		self._ensure_var(varname)

		r = self.grid['R']
		theta = self.grid['THETA']
		data = self.variables[varname]['data']
		vmin = self.variables[varname]['min']
		vmax = self.variables[varname]['max']

		fig = plt.gcf()
		if gs is not None:
			ax = fig.add_subplot(gs, polar=True)
		else:
			ax = fig.add_subplot(polar=True)

		potential = None
		potential_vmin = potential_vmax = None
		if varname == 'current':
			self._ensure_var('potential')
			potential = self.variables['potential']['data']
			potential_vmin = self.variables['potential']['min']
			potential_vmax = self.variables['potential']['max']

		plot_polar_field(
			ax, r, theta, data, vmin, vmax, cmaps[varname], cblabels[varname],
			contour_step=contour_step,
			doCB=doCB, doCBVert=doCBVert,
			format_str='%.1f', potential=potential,
			potential_vmin=potential_vmin, potential_vmax=potential_vmax, min_lat=min_lat,
		)

		return ax
