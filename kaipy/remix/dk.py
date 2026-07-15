"""
Reader/plotting class for the "DK" ionospheric precipitation component of a
split-apart Voltron run (e.g. msphere.dk.h5).

The legacy combined REMIX file (kaipy.remix.remix) stored the northern and
southern hemispheres as two separate, pre-split 2D arrays. The newer DK
output file instead stores a single global grid (X, Y at the file root) and,
per Step# group, global fields (e.g. 'Average energy', 'Pedersen
conductance') that span both hemispheres, stacked along the grid's
colatitude axis (axis 0). This module splits that global grid/fields into a
single hemisphere on demand (see kaipy.remix._gridutils.split_hemisphere).

Unlike the legacy REMIX file, where the grid (X, Y) was one cell bigger in
each direction than the field data (i.e. a corner grid with cell-centered
data), the DK grid and field data here share the exact same shape: each
field value is defined at the same point as its corresponding (X, Y).
"""

import collections.abc

import h5py
import numpy as np

import kaipy.kaiViz as kv
from kaipy.kdefs import RionE
from kaipy.remix._gridutils import _grid_to_spherical, split_hemisphere, close_phi_loop, plot_polar_field

Ri = RionE  # radius of ionosphere in 1000 km

# Axis of the DK global grid/field arrays along which colatitude (theta)
# varies (the other axis, 1, is the periodic azimuthal/phi direction).
THETA_AXIS = 0
# The DK phi axis does not repeat its first grid point at the end, so it
# must be explicitly closed before splitting into hemispheres to avoid a
# gap at the phi=0/phi=2*pi seam when plotting.
PHI_AXIS = 1


class LazyDKData(collections.abc.Mapping):
	r"""
	Lazily-loading, read-only mapping over the DK Step data (global grid,
	both hemispheres together).

	Grid coordinates ('X', 'Y') are read once at construction time since
	they are small and shared by every field. Every other dataset in the
	requested Step group (e.g. 'Average energy') is read from the HDF5 file
	only the first time it is accessed via __getitem__, then cached in
	memory for the lifetime of this object.

	The underlying HDF5 file is opened and closed for every read; it is
	never held open on self, making instances of this class safe to use
	independently inside separate worker processes.

	Args:
		h5file (str): The path to the DK file in HDF5 format.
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
			self._step_keys = frozenset(f[self._group].keys())

	def __getitem__(self, key):
		if key in self._cache:
			return self._cache[key]
		if key not in self._step_keys:
			raise KeyError(key)
		with h5py.File(self.h5file, 'r') as f:
			data = f[self._group][key][:]
		self._cache[key] = data
		return data

	def __contains__(self, key):
		return key in self._cache or key in self._step_keys

	def __iter__(self):
		return iter(set(self._cache) | self._step_keys)

	def __len__(self):
		return len(set(self._cache) | self._step_keys)

	def clear_cache(self):
		"""
		Drop cached Step datasets to free memory, keeping the grid
		coordinates ('X', 'Y') since they are cheap and used throughout the
		dk class. Subsequent access to a cleared key transparently re-reads
		it from disk.
		"""
		for key in list(self._cache.keys()):
			if key not in ('X', 'Y'):
				del self._cache[key]


class dk(collections.abc.Mapping):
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
			populated by init_vars.
		variables (dict): Data limits (and, after init_vars, data) for each
			supported field.

	Once init_vars has been called, an instance also supports dict-like
	read access to the current hemisphere's processed grid/variable arrays
	(e.g. for interactive use in a Jupyter notebook), by key name: 'X',
	'Y', 'R', 'THETA', or any of the keys in `variables` ('potential',
	'current', 'sigmap', 'sigmah', 'energy', 'flux', 'eflux', 'joule',
	'amtype'). E.g.:

		>>> d = dk('msphere.dk.h5', 10)
		>>> d.init_vars('north')
		>>> sigmap = d['sigmap']
		>>> joule = d['joule']  # computed on first access

	For the raw, global (both-hemisphere) HDF5 fields instead, use the
	`ion` attribute directly (e.g. `d.ion['Pedersen conductance']`).
	"""

	def __init__(self, h5file, step):
		self.ion = LazyDKData(h5file, step)
		self.Initialized = False
		self.grid = {}

		self.variables = {
			'potential': {'min': -100, 'max': 100},
			'current': {'min': -1.5, 'max': 1.5},
			'sigmap': {'min': 1, 'max': 20},
			'sigmah': {'min': 2, 'max': 40},
			'energy': {'min': 0, 'max': 20},
			'flux': {'min': 0, 'max': 1.e9},
			'eflux': {'min': 0, 'max': 10.},
			'joule': {'min': 0, 'max': 10},
			'amtype': {'min': 0, 'max': 3},
		}

	def __getitem__(self, key):
		if not self.Initialized:
			raise RuntimeError(
				"Call init_vars(hemisphere) before accessing data by key."
			)
		if key in ('X', 'Y', 'R', 'THETA'):
			return self.grid[key]
		if key == 'joule' and 'data' not in self.variables['joule']:
			self.variables['joule']['data'] = self.joule() * 1.e3  # W/m^2 -> mW/m^2
		if key in self.variables and 'data' in self.variables[key]:
			return self.variables[key]['data']
		raise KeyError(key)

	def __iter__(self):
		if not self.Initialized:
			return iter(())
		keys = ['X', 'Y', 'R', 'THETA'] + [k for k, v in self.variables.items() if 'data' in v]
		if 'joule' not in keys:
			keys.append('joule')
		return iter(keys)

	def __len__(self):
		return sum(1 for _ in self)

	def _hemisphere_field(self, key, hemisphere):
		"""Close the phi loop and slice a single Step field down to one hemisphere."""
		data = close_phi_loop(self.ion[key], axis=PHI_AXIS)
		return split_hemisphere(data, hemisphere, THETA_AXIS)

	def get_spherical(self, x, y):
		"""
		Convert Cartesian coordinates (x, y) to spherical coordinates (r, theta).

		Parameters:
			x (ndarray): Array of x-coordinates.
			y (ndarray): Array of y-coordinates.

		Returns:
			r (ndarray): Array of radial distances.
			theta (ndarray): Array of azimuthal angles in radians.
		"""
		return _grid_to_spherical(x, y)

	def init_vars(self, hemisphere):
		"""
		Initialize the variables based on the given hemisphere.

		Args:
			hemisphere (str): The hemisphere ('north' or 'south').

		Returns:
			None
		"""
		h = hemisphere.upper()

		x = close_phi_loop(self.ion['X'], axis=PHI_AXIS)
		y = close_phi_loop(self.ion['Y'], axis=PHI_AXIS)
		x = split_hemisphere(x, h, THETA_AXIS)
		y = split_hemisphere(y, h, THETA_AXIS)
		r, theta = self.get_spherical(x, y)
		self.grid = {'X': x, 'Y': y, 'R': r, 'THETA': theta}

		self.variables['potential']['data'] = self._hemisphere_field('Potential', h)
		self.variables['current']['data'] = self._hemisphere_field('Field-aligned current', h)
		self.variables['sigmap']['data'] = self._hemisphere_field('Pedersen conductance', h)
		self.variables['sigmah']['data'] = self._hemisphere_field('Hall conductance', h)
		self.variables['energy']['data'] = self._hemisphere_field('Average energy', h)
		self.variables['flux']['data'] = self._hemisphere_field('Number flux', h)
		# convert energy flux to erg/cm2/s to conform to Newell++, doi:10.1029/2009JA014326, 2009
		self.variables['eflux']['data'] = (
			self.variables['energy']['data'] * self.variables['flux']['data'] * 1.6e-9
		)
		self.variables['amtype']['data'] = self._hemisphere_field('Auroral type', h)

		self.Initialized = True

	def efield(self, ri=Ri * 1e3):
		"""
		Calculate the electric field at each grid point via centered finite
		differences on the DK's collocated (point) grid.

		Unlike kaipy.remix.remix.remix.efield, which interpolates a
		corner-grid potential to cell centers before differencing (since
		the legacy REMIX grid was one cell bigger than its field data), the
		DK potential is defined at the same points as the grid coordinates,
		so the gradient can be estimated directly with np.gradient.

		Args:
			ri (float, optional): Ionosphere radius in meters.

		Returns:
			tuple: (-etheta, -ephi) in the same units as efield/Ri, i.e.
				E = -grad(Psi).

		Raises:
			RuntimeError: If the variables have not been initialized for the
				specific hemisphere.
		"""
		if not self.Initialized:
			raise RuntimeError(
				"Variables should be initialized for the specific hemisphere (call init_vars) prior to efield calculation."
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
		"""
		Calculate the power density in watts per square meter (W/m^2) based
		on the electric field and Pedersen conductance.

		Returns:
			ndarray: The power density in W/m^2.
		"""
		etheta, ephi = self.efield()
		SigmaP = self.variables['sigmap']['data']
		return SigmaP * (etheta ** 2 + ephi ** 2)

	def plot(self, varname, contour_step=10., min_lat=45., gs=None, doCB=True, doCBVert=True, doMNDF=False):
		"""
		Plot the specified DK variable on a polar grid for the currently
		initialized hemisphere.

		Args:
			varname (str): One of 'current', 'sigmap', 'sigmah', 'energy',
				'flux', 'eflux', 'joule'.
			contour_step (float): Spacing in kV between overplotted potential
				contours on the 'current' panel. Levels are always symmetric
				about, and include, zero (see kaipy.remix._gridutils.contour_levels).
			min_lat (float): Lowest latitude (in degrees) to show; crops the
				plotted view (grid circles/axis limit) without slicing the
				underlying data, which always covers the full hemisphere (DK's
				grid extends essentially to the equator).
			gs (GridSpec): The GridSpec cell to use for subplot placement
				(default: None, i.e. a full-figure Axes is created).
			doCB (bool): Whether to show the colorbar.
			doCBVert (bool): Whether the colorbar is vertical.
			doMNDF (bool): For varname in ('energy', 'flux', 'eflux'), split
				the plot into "mono" (self.variables['amtype']['data'] > 2)
				and "diffuse" (<= 2) precipitation, shown as a two-toned
				(green/blue) colormap instead of the usual one, mirroring
				kaipy.remix.remix.remix.plot's doMNDF option. Ignored for
				every other varname.

		Returns:
			ax (AxesSubplot): The AxesSubplot object containing the plot.

		Raises:
			RuntimeError: If the variables have not been initialized for the
				specific hemisphere.
		"""
		import matplotlib.cm as cm
		import matplotlib.pyplot as plt
		import cmasher as cmr

		if not self.Initialized:
			raise RuntimeError(
				"Variables should be initialized for the specific hemisphere (call init_vars) prior to plotting."
			)

		cblabels = {
			'current': r'Current density [$\mu$A/m$^2$]',
			'sigmap': r'Pedersen conductance [S]',
			'sigmah': r'Hall conductance [S]',
			'energy': r'Energy [keV]',
			'flux': r'Flux [1/cm$^2$s]',
			'eflux': r'Energy flux [erg/cm$^2$s]',
			'joule': r'Joule heating [mW/m$^2$]',
		}
		cmaps = {
			'current': cm.RdBu_r,
			'sigmap': None,
			'sigmah': None,
			'energy': cm.inferno,
			'flux': cm.inferno,
			'eflux': cm.inferno,
			'joule': cm.inferno,
		}
		format_strs = {
			'current': '%.1f', 'sigmap': '%.1f', 'sigmah': '%.1f',
			'energy': '%.1f', 'flux': '%.1e', 'eflux': '%.1f', 'joule': '%.1f',
		}
		# Mono/diffuse asymmetric-colorbar linear-threshold ceiling for each
		# supported varname, matching kaipy.remix.remix.remix.plot.
		mndf_amax = {'energy': 20, 'flux': 1.e9, 'eflux': 10}

		if varname == 'joule':
			self.variables['joule']['data'] = self.joule() * 1.e3  # W/m^2 -> mW/m^2

		r = self.grid['R']
		theta = self.grid['THETA']
		vmin = self.variables[varname]['min']
		vmax = self.variables[varname]['max']
		cmap = cmaps[varname]
		norm = None
		mono_diffuse_max = None
		cbtick_abs = False

		if doMNDF and varname in mndf_amax:
			# idiff marks the diffuse population (amtype<=2); the mono
			# population (amtype>2) is left untouched, while the diffuse
			# population is sign-flipped purely so the two-toned colormap
			# (cmr.seaweed) can render them with visually distinct colors.
			idiff = self.variables['amtype']['data'] <= 2
			data = self.variables[varname]['data'].copy()
			data[idiff] = -np.abs(data[idiff])

			mono = data.copy()
			mono[idiff] = 0.
			diffuse = data.copy()
			diffuse[~idiff] = 0.
			mono_diffuse_max = (mono.max(), -diffuse.min())

			amax = mndf_amax[varname]
			norm = kv.genNorm(amax, doSymLog=False, linP=0.01 * amax)
			cmap = plt.get_cmap('cmr.seaweed')
			cbtick_abs = True
		else:
			data = self.variables[varname]['data']

		fig = plt.gcf()
		if gs is not None:
			ax = fig.add_subplot(gs, polar=True)
		else:
			ax = fig.add_subplot(polar=True)

		potential = self.variables['potential']['data'] if varname == 'current' else None

		plot_polar_field(
			ax, r, theta, data, vmin, vmax, cmap, cblabels[varname],
			contour_step=contour_step, doCB=doCB, doCBVert=doCBVert,
			format_str=format_strs[varname], potential=potential,
			norm=norm, cbtick_abs=cbtick_abs, mono_diffuse_max=mono_diffuse_max,
			min_lat=min_lat,
		)

		return ax
