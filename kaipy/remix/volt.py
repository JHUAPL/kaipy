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
"closing"). This module splits that global grid/fields into a single
hemisphere on demand (see kaipy.remix._gridutils.split_hemisphere).

As with kaipy.remix.dk (and unlike the legacy REMIX corner grid), the Volt
grid and its field data share the exact same shape: each field value is
defined at the same point as its corresponding (X, Y).
"""

import collections.abc

import h5py
import numpy as np

from kaipy.remix._gridutils import _grid_to_spherical, split_hemisphere, plot_polar_field
from kaipy.kdefs import RionE

# Axis of the Volt global grid/field arrays along which colatitude (theta)
# varies (the other axis, 0, is the periodic azimuthal/phi direction, which
# is already closed since it repeats its first grid point at the end).
THETA_AXIS = 1
PHI_AXIS = 0
Ri = RionE  # radius of ionosphere in 1000 km

# TubeShell datasets live one group deeper than the Step-level 'Potential_*'
# datasets (Step#N/TubeShell/<name>), so LazyVoltData needs to know which
# key names to look for there.
_TUBESHELL_KEYS = frozenset({
	'Bxyz_iono', 'J11i', 'Jxyz_iono', 'Lb', 'Tb', 'Tiote0', 'X_bmin',
	'X_maxRad', 'avgBeta', 'avgN', 'avgP', 'bVol', 'bcN', 'bcP', 'bmin',
	'invlat', 'lat0', 'latc', 'lon0', 'lonc', 'losscone', 'lossconec',
	'nTrc', 'rCurv', 'stdN', 'stdP', 'topo', 'topo_mask', 'wMAG', 'xyz0',
})


class LazyVoltData(collections.abc.Mapping):
	r"""
	Lazily-loading, read-only mapping over the Volt Step data (global grid,
	both hemispheres together).

	Grid coordinates ('X', 'Y') are read once at construction time since
	they are small and shared by every field. Every other dataset in the
	requested Step group (e.g. 'Potential_total', or 'J11i' which lives in
	the nested 'TubeShell' subgroup) is read from the HDF5 file only the
	first time it is accessed via __getitem__, then cached in memory for
	the lifetime of this object.

	The underlying HDF5 file is opened and closed for every read; it is
	never held open on self, making instances of this class safe to use
	independently inside separate worker processes.

	Args:
		h5file (str): The path to the Volt file in HDF5 format.
		step (int): The step number of the data to be loaded.
	"""

	def __init__(self, h5file, step):
		self.h5file = h5file
		self.step = step
		self._group = 'Step#%d' % step
		self._cache = {}

		with h5py.File(h5file, 'r') as f:
			self._cache['X'] = f['X'][:]
			self._cache['Y'] = f['Y'][:]
			step_grp = f[self._group]
			self._step_keys = frozenset(k for k in step_grp.keys() if k != 'TubeShell')
			if 'TubeShell' in step_grp:
				self._tubeshell_keys = frozenset(step_grp['TubeShell'].keys())
			else:
				self._tubeshell_keys = frozenset()

	def _path_for(self, key):
		if key in self._step_keys:
			return key
		if key in self._tubeshell_keys:
			return 'TubeShell/' + key
		return None

	def __getitem__(self, key):
		if key in self._cache:
			return self._cache[key]
		path = self._path_for(key)
		if path is None:
			raise KeyError(key)
		with h5py.File(self.h5file, 'r') as f:
			data = f[self._group][path][:]
		self._cache[key] = data
		return data

	def preload(self, keys):
		"""
		Load multiple Step datasets in a single HDF5 open/close cycle.

		Only missing keys known to this Step are read and cached.
		"""
		missing = []
		for key in keys:
			if key in self._cache:
				continue
			if self._path_for(key) is not None:
				missing.append(key)
		if not missing:
			return
		with h5py.File(self.h5file, 'r') as f:
			step_group = f[self._group]
			for key in missing:
				self._cache[key] = step_group[self._path_for(key)][:]

	def __contains__(self, key):
		return key in self._cache or self._path_for(key) is not None

	def __iter__(self):
		return iter(set(self._cache) | self._step_keys | self._tubeshell_keys)

	def __len__(self):
		return len(set(self._cache) | self._step_keys | self._tubeshell_keys)

	def clear_cache(self):
		"""
		Drop cached Step datasets to free memory, keeping the grid
		coordinates ('X', 'Y') since they are cheap and used throughout the
		volt class. Subsequent access to a cleared key transparently
		re-reads it from disk.
		"""
		for key in list(self._cache.keys()):
			if key not in ('X', 'Y'):
				del self._cache[key]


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
			populated by init_vars.
		variables (dict): Data limits (and, after init_vars, data) for each
			supported field.

	Once init_vars has been called, an instance also supports dict-like
	read access to the current hemisphere's processed grid/variable arrays
	(e.g. for interactive use in a Jupyter notebook), by key name: 'X',
	'Y', 'R', 'THETA', 'potential', or 'current'. E.g.:

		>>> v = volt('msphere.volt.h5', 10)
		>>> v.init_vars('north')
		>>> fac = v['current']

	For the raw, global (both-hemisphere) HDF5 fields instead (e.g. any of
	the TubeShell datasets), use the `ion` attribute directly (e.g.
	`v.ion['J11i']`).
	"""

	def __init__(self, h5file, step):
		self.ion = LazyVoltData(h5file, step)
		self.Initialized = False
		self.grid = {}
		self._global_grid = {}
		self._global_variables = {}
		self._potential_key = None
		self._active_hemisphere = None
		self._hemi_cache = {}

		self.variables = {
			'potential': {'min': -100, 'max': 100},
			'current': {'min': -1.5, 'max': 1.5},
			'sigmap': {'min': 1, 'max': 20},
			'sigmah': {'min': 2, 'max': 40},
			'joule': {'min': 0, 'max': 10},
		}

	def __getitem__(self, key):
		if not self.Initialized:
			raise RuntimeError(
				"Call init_vars() first, then set_hemisphere(hemisphere) before accessing hemisphere data by key."
			)
		if self._active_hemisphere is None:
			raise RuntimeError(
				"No active hemisphere selected. Call set_hemisphere('NORTH'|'SOUTH') first."
			)
		if key in ('X', 'Y', 'R', 'THETA'):
			return self.grid[key]
		if key in self.variables and 'data' not in self.variables[key]:
			self._ensure_var_loaded_for_active(key)
		if key in self.variables and 'data' in self.variables[key]:
			return self.variables[key]['data']
		raise KeyError(key)

	def __contains__(self, key):
		if not self.Initialized or self._active_hemisphere is None:
			return False
		return key in ('X', 'Y', 'R', 'THETA') or (key in self.variables and 'data' in self.variables[key])

	def __iter__(self):
		if not self.Initialized or self._active_hemisphere is None:
			return iter(())
		return iter(['X', 'Y', 'R', 'THETA'] + [k for k, v in self.variables.items() if 'data' in v])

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

	def _source_key_for_var(self, varname):
		if varname == 'potential':
			return self._potential_key
		mapping = {
			'current': 'J11i',
			'sigmap': 'Pedersen conductance',
			'sigmah': 'Hall conductance',
		}
		return mapping.get(varname)

	def _ensure_global_var(self, varname):
		"""Ensure a processed global variable exists in self._global_variables."""
		if varname in self._global_variables:
			return

		if varname == 'joule':
			return

		source_key = self._source_key_for_var(varname)
		if source_key is None:
			raise KeyError(varname)
		if source_key not in self.ion:
			raise KeyError(
				"Volt dataset '%s' is not available in Step#%d" % (source_key, self.ion.step)
			)
		self._global_variables[varname] = self.ion[source_key]

	def _ensure_var_loaded_for_active(self, varname):
		"""Ensure variable data exists for the currently active hemisphere."""
		if self._active_hemisphere is None:
			raise RuntimeError(
				"No active hemisphere selected. Call set_hemisphere('NORTH'|'SOUTH') first."
			)

		if varname == 'joule':
			self._ensure_var_loaded_for_active('potential')
			self._ensure_var_loaded_for_active('sigmap')
			self.variables['joule']['data'] = self.joule() * 1.e3
			return

		self._ensure_global_var(varname)
		h = self._active_hemisphere
		if h not in self._hemi_cache:
			self.set_hemisphere(h)

		entry = self._hemi_cache[h]
		if varname not in entry['vars']:
			entry['vars'][varname] = split_hemisphere(self._global_variables[varname], h, THETA_AXIS)

		if varname in self.variables:
			self.variables[varname]['data'] = entry['vars'][varname]

	def init_vars(self, hemisphere=None):
		"""
		Initialize global data once for this Step, and optionally select a
		hemisphere for immediate compatibility with legacy call patterns.

		Args:
			hemisphere (str, optional): If provided, immediately calls
				set_hemisphere(hemisphere).

		Returns:
			None
		"""
		# Prefer base potential for plotting; fall back to total if base is
		# unavailable in older files.
		if 'Potential_base' in self.ion:
			potential_key = 'Potential_base'
		elif 'Potential_total' in self.ion:
			potential_key = 'Potential_total'
		else:
			raise KeyError("Neither 'Potential_base' nor 'Potential_total' found in Volt Step data.")
		self._potential_key = potential_key

		required_keys = [potential_key, 'J11i']
		missing = [k for k in required_keys if k not in self.ion]
		if missing:
			raise KeyError("Missing required Volt datasets: %s" % ", ".join(missing))

		optional_keys = [k for k in ['Pedersen conductance', 'Hall conductance'] if k in self.ion]
		needed_keys = required_keys + optional_keys

		# Preload required Step datasets in one transaction.
		self.ion.preload(needed_keys)

		x = self.ion['X']
		y = self.ion['Y']
		r, theta = self.get_spherical(x, y)
		self._global_grid = {'X': x, 'Y': y, 'R': r, 'THETA': theta}
		self._global_variables = {
			'potential': self.ion[potential_key],
			'current': self.ion['J11i'],
		}
		if 'Pedersen conductance' in self.ion:
			self._global_variables['sigmap'] = self.ion['Pedersen conductance']
		if 'Hall conductance' in self.ion:
			self._global_variables['sigmah'] = self.ion['Hall conductance']

		self.Initialized = True
		self._active_hemisphere = None
		self._hemi_cache.clear()
		self.grid = {}
		for var in self.variables.values():
			var.pop('data', None)

		if hemisphere is not None:
			self.set_hemisphere(hemisphere)

	def set_hemisphere(self, hemisphere):
		"""Select a hemisphere view by slicing already-loaded global arrays."""
		if not self.Initialized:
			raise RuntimeError(
				"Call init_vars() before selecting a hemisphere."
			)
		h = hemisphere.upper()
		if h not in ('NORTH', 'SOUTH'):
			raise ValueError("hemisphere must be 'NORTH' or 'SOUTH'")

		if h not in self._hemi_cache:
			hemi_grid = {
				'X': split_hemisphere(self._global_grid['X'], h, THETA_AXIS),
				'Y': split_hemisphere(self._global_grid['Y'], h, THETA_AXIS),
				'R': split_hemisphere(self._global_grid['R'], h, THETA_AXIS),
				'THETA': split_hemisphere(self._global_grid['THETA'], h, THETA_AXIS),
			}
			hemi_vars = {
				k: split_hemisphere(v, h, THETA_AXIS)
				for k, v in self._global_variables.items()
			}
			# Keep only the active hemisphere cache to limit per-worker memory.
			self._hemi_cache = {h: {'grid': hemi_grid, 'vars': hemi_vars}}

		entry = self._hemi_cache[h]
		self.grid = entry['grid']
		for key in self.variables:
			self.variables[key].pop('data', None)
		self.variables['potential']['data'] = entry['vars']['potential']
		self.variables['current']['data'] = entry['vars']['current']
		if 'sigmap' in entry['vars']:
			self.variables['sigmap']['data'] = entry['vars']['sigmap']
		if 'sigmah' in entry['vars']:
			self.variables['sigmah']['data'] = entry['vars']['sigmah']
		self._active_hemisphere = h

	def efield(self, ri=Ri * 1e3):
		"""Calculate E-field components from the current hemisphere potential."""
		if not self.Initialized or self._active_hemisphere is None:
			raise RuntimeError(
				"Call init_vars() and set_hemisphere() before efield()."
			)

		Psi = self.variables['potential']['data']
		r = self.grid['R']
		theta_colat = np.arcsin(np.clip(r, -1., 1.))
		phi = self.grid['THETA']

		dPsi_dtheta = np.gradient(Psi, axis=THETA_AXIS) / np.gradient(theta_colat, axis=THETA_AXIS)
		dPsi_dphi = np.gradient(Psi, axis=PHI_AXIS) / np.gradient(phi, axis=PHI_AXIS)

		etheta = dPsi_dtheta / ri
		ephi = dPsi_dphi / (ri * np.sin(theta_colat))

		return (-etheta, -ephi)

	def joule(self):
		"""Calculate Joule heating in W/m^2 using Volt potential and SigmaP."""
		etheta, ephi = self.efield()
		SigmaP = self.variables['sigmap']['data']
		return SigmaP * (etheta ** 2 + ephi ** 2)

	def plot(self, varname, contour_step=10., min_lat=45., gs=None, doCB=True, doCBVert=True, hemisphere=None):
		"""
		Plot the specified Volt variable on a polar grid for the currently
		initialized hemisphere.

		Args:
			varname (str): One of 'potential', 'current', 'sigmap', 'sigmah', 'joule'.
			contour_step (float): Spacing in kV between overplotted potential
				contours on the 'current' panel. Levels are always symmetric
				about, and include, zero (see kaipy.remix._gridutils.contour_levels).
			min_lat (float): Lowest latitude (in degrees) to show; crops the
				plotted view (grid circles/axis limit) without slicing the
				underlying data, which always covers the full hemisphere (Volt's
				grid extends all the way to the equator).
			gs (GridSpec): The GridSpec cell to use for subplot placement
				(default: None, i.e. a full-figure Axes is created).
			doCB (bool): Whether to show the colorbar.
			doCBVert (bool): Whether the colorbar is vertical.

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

		if varname == 'joule':
			self._ensure_var_loaded_for_active('joule')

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

		potential = self.variables['potential']['data'] if varname == 'current' else None

		plot_polar_field(
			ax, r, theta, data, vmin, vmax, cmaps[varname], cblabels[varname],
			contour_step=contour_step, doCB=doCB, doCBVert=doCBVert,
			format_str='%.1f', potential=potential, min_lat=min_lat,
		)

		return ax
