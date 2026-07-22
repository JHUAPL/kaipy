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

	def preload(self, keys):
		"""
		Load multiple Step datasets in a single HDF5 open/close cycle.

		Only missing keys that exist in this Step are read and cached.
		"""
		missing = [k for k in keys if k not in self._cache and k in self._step_keys]
		if not missing:
			return
		with h5py.File(self.h5file, 'r') as f:
			step_group = f[self._group]
			for key in missing:
				self._cache[key] = step_group[key][:]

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
		self._global_grid = {}
		self._global_variables = {}
		self._active_hemisphere = None
		self._hemi_cache = {}
		# Cache only periodic-loop-closed grid coordinates ('X', 'Y'), which
		# are reused for both hemispheres. Do not cache closed data fields,
		# to avoid retaining many large arrays per worker at high ncpus.
		self._closed_cache = {}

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
		if key == 'joule' and 'data' not in self.variables['joule']:
			self.variables['joule']['data'] = self.joule() * 1.e3  # W/m^2 -> mW/m^2
		if key in self.variables and 'data' in self.variables[key]:
			return self.variables[key]['data']
		raise KeyError(key)

	def __iter__(self):
		if not self.Initialized or self._active_hemisphere is None:
			return iter(())
		keys = ['X', 'Y', 'R', 'THETA'] + [k for k, v in self.variables.items() if 'data' in v]
		if 'joule' not in keys:
			keys.append('joule')
		return iter(keys)

	def __len__(self):
		return sum(1 for _ in self)

	def _closed_periodic(self, key):
		"""Return periodic-loop-closed data; cache only grid coordinate arrays."""
		if key in ('X', 'Y'):
			if key not in self._closed_cache:
				self._closed_cache[key] = close_phi_loop(self.ion[key], axis=PHI_AXIS)
			return self._closed_cache[key]
		return close_phi_loop(self.ion[key], axis=PHI_AXIS)

	def _source_key_for_var(self, varname):
		mapping = {
			'potential': 'Potential',
			'current': 'Field-aligned current',
			'sigmap': 'Pedersen conductance',
			'sigmah': 'Hall conductance',
			'energy': 'Average energy',
			'flux': 'Number flux',
			'amtype': 'Auroral type',
		}
		return mapping.get(varname)

	def _ensure_global_var(self, varname):
		"""Ensure a processed global variable exists in self._global_variables."""
		if varname in self._global_variables:
			return

		if varname == 'eflux':
			self._ensure_global_var('energy')
			self._ensure_global_var('flux')
			self._global_variables['eflux'] = (
				self._global_variables['energy'] * self._global_variables['flux'] * 1.6e-9
			)
			return

		source_key = self._source_key_for_var(varname)
		if source_key is None:
			raise KeyError(varname)
		if source_key not in self.ion:
			raise KeyError(
				"DK dataset '%s' is not available in Step#%d" % (source_key, self.ion.step)
			)

		self._global_variables[varname] = self._closed_periodic(source_key)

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

	def _hemisphere_field(self, key, hemisphere):
		"""Close the phi loop and slice a single Step field down to one hemisphere."""
		data = self._closed_periodic(key)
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

	def init_vars(self, hemisphere=None, mode='full', need_mndf=False):
		"""
		Initialize global data once for this Step, and optionally select a
		hemisphere for immediate compatibility with legacy call patterns.

		Args:
			hemisphere (str, optional): If provided, immediately calls
				set_hemisphere(hemisphere).
			mode (str, optional): 'full' loads all DK fields used by the dk
				class. 'voltpic' loads only precipitation fields needed by
				voltpic (energy, flux, and optional auroral type).
			need_mndf (bool, optional): If True and mode='voltpic', include
				'Auroral type' for mono/diffuse plotting.

		Returns:
			None
		"""
		if mode not in ('full', 'voltpic'):
			raise ValueError("mode must be 'full' or 'voltpic'")

		if mode == 'full':
			preload_keys = [
				'Potential',
				'Field-aligned current',
				'Pedersen conductance',
				'Hall conductance',
				'Average energy',
				'Number flux',
				'Auroral type',
			]
		else:
			preload_keys = [
				'Potential',
				'Pedersen conductance',
				'Hall conductance',
				'Average energy',
				'Number flux',
			]
			if need_mndf:
				preload_keys.append('Auroral type')

		# Preload required Step keys in one I/O transaction.
		self.ion.preload(preload_keys)

		x = self._closed_periodic('X')
		y = self._closed_periodic('Y')
		r, theta = self.get_spherical(x, y)
		self._global_grid = {'X': x, 'Y': y, 'R': r, 'THETA': theta}

		self._global_variables = {
			'energy': self._closed_periodic('Average energy'),
			'flux': self._closed_periodic('Number flux'),
		}
		if mode == 'full':
			self._global_variables.update({
				'potential': self._closed_periodic('Potential'),
				'current': self._closed_periodic('Field-aligned current'),
				'sigmap': self._closed_periodic('Pedersen conductance'),
				'sigmah': self._closed_periodic('Hall conductance'),
				'amtype': self._closed_periodic('Auroral type'),
			})
		else:
			self._global_variables.update({
				'potential': self._closed_periodic('Potential'),
				'sigmap': self._closed_periodic('Pedersen conductance'),
				'sigmah': self._closed_periodic('Hall conductance'),
			})
		if mode == 'voltpic' and need_mndf:
			self._global_variables['amtype'] = self._closed_periodic('Auroral type')
		self._global_variables['eflux'] = (
			self._global_variables['energy'] * self._global_variables['flux'] * 1.6e-9
		)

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
		for key in entry['vars']:
			if key in self.variables:
				self.variables[key]['data'] = entry['vars'][key]
		self.variables['joule'].pop('data', None)
		self._active_hemisphere = h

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

		if 'data' not in self.variables['potential']:
			self._ensure_var_loaded_for_active('potential')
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
		if 'data' not in self.variables['sigmap']:
			self._ensure_var_loaded_for_active('sigmap')
		SigmaP = self.variables['sigmap']['data']
		return SigmaP * (etheta ** 2 + ephi ** 2)

	def plot(self, varname, contour_step=10., min_lat=45., gs=None, doCB=True, doCBVert=True, doMNDF=False, hemisphere=None):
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

		if hemisphere is not None:
			self.set_hemisphere(hemisphere)

		if not self.Initialized or self._active_hemisphere is None:
			raise RuntimeError(
				"Call init_vars() and select hemisphere with set_hemisphere() (or pass hemisphere=...) prior to plotting."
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
			self._ensure_var_loaded_for_active('joule')
		elif varname in self.variables and 'data' not in self.variables[varname]:
			self._ensure_var_loaded_for_active(varname)

		r = self.grid['R']
		theta = self.grid['THETA']
		vmin = self.variables[varname]['min']
		vmax = self.variables[varname]['max']
		cmap = cmaps[varname]
		norm = None
		mono_diffuse_max = None
		cbtick_abs = False

		if doMNDF and varname in mndf_amax:
			if 'amtype' not in self.variables or 'data' not in self.variables['amtype']:
				self._ensure_var_loaded_for_active('amtype')
			# idiff marks the diffuse population (amtype<=2); the mono
			# population (amtype>2) is left untouched, while the diffuse
			# population is sign-flipped purely so the two-toned colormap
			# (cmr.seaweed) can render them with visually distinct colors.
			idiff = self.variables['amtype']['data'] <= 2
			raw_data = self.variables[varname]['data']
			data = np.array(raw_data, copy=True)
			data[idiff] = -np.abs(data[idiff])

			if np.any(~idiff):
				mono_max = raw_data[~idiff].max()
			else:
				mono_max = 0.0
			if np.any(idiff):
				diff_max = raw_data[idiff].max()
			else:
				diff_max = 0.0
			mono_diffuse_max = (mono_max, diff_max)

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

		if varname == 'current' and 'data' not in self.variables['potential']:
			self._ensure_var_loaded_for_active('potential')
		potential = self.variables['potential']['data'] if varname == 'current' else None

		plot_polar_field(
			ax, r, theta, data, vmin, vmax, cmap, cblabels[varname],
			contour_step=contour_step, doCB=doCB, doCBVert=doCBVert,
			format_str=format_strs[varname], potential=potential,
			norm=norm, cbtick_abs=cbtick_abs, mono_diffuse_max=mono_diffuse_max,
			min_lat=min_lat,
		)

		return ax
