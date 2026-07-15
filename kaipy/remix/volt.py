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

# Axis of the Volt global grid/field arrays along which colatitude (theta)
# varies (the other axis, 0, is the periodic azimuthal/phi direction, which
# is already closed since it repeats its first grid point at the end).
THETA_AXIS = 1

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

		self.variables = {
			'potential': {'min': -100, 'max': 100},
			'current': {'min': -1.5, 'max': 1.5},
		}

	def __getitem__(self, key):
		if not self.Initialized:
			raise RuntimeError(
				"Call init_vars(hemisphere) before accessing data by key."
			)
		if key in ('X', 'Y', 'R', 'THETA'):
			return self.grid[key]
		if key in self.variables and 'data' in self.variables[key]:
			return self.variables[key]['data']
		raise KeyError(key)

	def __contains__(self, key):
		if not self.Initialized:
			return False
		return key in ('X', 'Y', 'R', 'THETA') or (key in self.variables and 'data' in self.variables[key])

	def __iter__(self):
		if not self.Initialized:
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

	def init_vars(self, hemisphere):
		"""
		Initialize the variables based on the given hemisphere.

		Args:
			hemisphere (str): The hemisphere ('north' or 'south').

		Returns:
			None
		"""
		h = hemisphere.upper()

		x = split_hemisphere(self.ion['X'], h, THETA_AXIS)
		y = split_hemisphere(self.ion['Y'], h, THETA_AXIS)
		r, theta = self.get_spherical(x, y)
		self.grid = {'X': x, 'Y': y, 'R': r, 'THETA': theta}

		self.variables['potential']['data'] = split_hemisphere(self.ion['Potential_total'], h, THETA_AXIS)
		self.variables['current']['data'] = split_hemisphere(self.ion['J11i'], h, THETA_AXIS)

		self.Initialized = True

	def plot(self, varname, contour_step=10., min_lat=45., gs=None, doCB=True, doCBVert=True):
		"""
		Plot the specified Volt variable on a polar grid for the currently
		initialized hemisphere.

		Args:
			varname (str): One of 'potential', 'current'.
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

		if not self.Initialized:
			raise RuntimeError(
				"Variables should be initialized for the specific hemisphere (call init_vars) prior to plotting."
			)

		cblabels = {
			'potential': r'Potential [kV]',
			'current': r'Current density [$\mu$A/m$^2$]',
		}
		cmaps = {
			'potential': cm.RdBu_r,
			'current': cm.RdBu_r,
		}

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
