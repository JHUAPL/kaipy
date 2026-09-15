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
below.

Unlike the legacy REMIX file, where the grid (X, Y) was one cell bigger in
each direction than the field data (i.e. a corner grid with cell-centered
data), the DK grid and field data here share the exact same shape: each
field value is defined at the same point as its corresponding (X, Y).
"""

import collections.abc

import numpy as np

import kaipy.kaiViz as kv
from kaipy.kdefs import RionE
from kaipy.remix._lazydata import LazyStepData
from kaipy.remix._gridutils import _grid_to_spherical, split_hemisphere, close_phi_loop, plot_polar_field, polar_efield

Ri = RionE  # radius of ionosphere in 1000 km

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
			populated by set_hemisphere.
		variables (dict): Data limits (and, after set_hemisphere, data) for
			each supported field.

	Typical usage:

		>>> d = dk('msphere.dk.h5', 10)
		>>> d.init_vars()             # load this Step's global data
		>>> d.set_hemisphere('north')  # cheap: slice the loaded data
		>>> sigmap = d['sigmap']
		>>> joule = d['joule']  # computed on first access

	`init_vars(variables=[...])` restricts which fields are loaded (e.g. to
	skip precipitation fields if only conductance is needed); any field not
	requested there is still available on first access (via `[]`/`plot()`),
	fetched from disk once and reused for either hemisphere.
	"""

	_SOURCE_KEYS = {
		'potential': 'Potential',
		'current': 'Field-aligned current',
		'sigmap': 'Pedersen conductance',
		'sigmah': 'Hall conductance',
		'energy': 'Average energy',
		'flux': 'Number flux',
		'amtype': 'Auroral type',
	}

	def __init__(self, h5file, step):
		self.ion = LazyDKData(h5file, step)
		self.Initialized = False
		self.grid = {}
		self._global_grid = {}
		self._global_variables = {}
		self._active_hemisphere = None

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
		varies along axis 1 of its input. The DK grid's phi axis is axis 0
		(see PHI_AXIS above), so x and y are transposed before the call and
		the result transposed back, to get the wraparound fix applied along
		the correct (phi) axis -- the same approach kaipy.remix.volt uses.

		Parameters:
			x (ndarray): Array of x-coordinates.
			y (ndarray): Array of y-coordinates.

		Returns:
			r (ndarray): Array of radial distances.
			theta (ndarray): Array of azimuthal angles in radians.
		"""
		r, theta = _grid_to_spherical(x.T, y.T)
		return r.T, theta.T

	def init_vars(self, variables=None):
		"""
		Load this Step's global (both-hemisphere) data in one batched HDF5
		read, restricted to `variables` if given.

		Args:
			variables (list of str, optional): Which fields to load now
				(default: all of 'potential', 'current', 'sigmap', 'sigmah',
				'energy', 'flux', 'eflux', 'joule', 'amtype'). Anything left
				out is simply not read yet; it is still available on first
				access via `[]`/`plot()`, fetched from disk (once, for both
				hemispheres) at that point.

		Returns:
			None
		"""
		names = list(self.variables.keys()) if variables is None else list(variables)
		need = set(names)
		if 'eflux' in need:
			need |= {'energy', 'flux'}
		if 'joule' in need:
			need |= {'potential', 'sigmap'}

		source_keys = {self._SOURCE_KEYS[n] for n in need if n in self._SOURCE_KEYS}
		self.ion.preload({'X', 'Y'} | source_keys)

		# Compute spherical coords on the raw (open) grid so _grid_to_spherical's
		# phi-seam fixup (theta[:,0] -= 2pi) is applied to the original first column
		# only, not to the duplicate last column appended by close_phi_loop. Then
		# close r and theta the same way as X/Y so pcolormesh edge-interpolation
		# never straddles the 0/2pi discontinuity.
		r_open, theta_open = self.get_spherical(self.ion['X'], self.ion['Y'])
		self._global_grid = {
			'X': close_phi_loop(self.ion['X'], axis=PHI_AXIS),
			'Y': close_phi_loop(self.ion['Y'], axis=PHI_AXIS),
			'R': close_phi_loop(r_open, axis=PHI_AXIS),
			'THETA': close_phi_loop(theta_open, axis=PHI_AXIS),
		}

		self._global_variables = {}
		for name, key in self._SOURCE_KEYS.items():
			if name in need and key in self.ion:
				self._global_variables[name] = close_phi_loop(self.ion[key], axis=PHI_AXIS)
		if 'eflux' in need and 'energy' in self._global_variables and 'flux' in self._global_variables:
			self._global_variables['eflux'] = (
				self._global_variables['energy'] * self._global_variables['flux'] * 1.6e-9
			)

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
		if name == 'eflux':
			self._finalize_eflux()
			return
		if name == 'joule':
			self._finalize_joule()
			return

		key = self._SOURCE_KEYS.get(name)
		if key is None or key not in self.ion:
			raise KeyError(
				"DK dataset for '%s' is not available in Step#%d" % (name, self.ion.step)
			)
		# One-time global read (closed), reusable for either hemisphere afterward.
		self._global_variables[name] = close_phi_loop(self.ion[key], axis=PHI_AXIS)
		self.variables[name]['data'] = split_hemisphere(
			self._global_variables[name], self._active_hemisphere, THETA_AXIS
		)

	def _finalize_eflux(self):
		self._ensure_var('energy')
		self._ensure_var('flux')
		self.variables['eflux']['data'] = (
			self.variables['energy']['data'] * self.variables['flux']['data'] * 1.6e-9
		)

	def _finalize_joule(self):
		self._ensure_var('potential')
		self._ensure_var('sigmap')
		self.variables['joule']['data'] = self.joule() * 1.e3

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
		if self._active_hemisphere is None:
			raise RuntimeError(
				"Variables should be initialized for the specific hemisphere (call init_vars/set_hemisphere) prior to efield calculation."
			)
		self._ensure_var('potential')
		Psi = self.variables['potential']['data']
		context = 'dk Step#%d %s' % (self.ion.step, self._active_hemisphere)
		return polar_efield(Psi, self.grid['R'], self.grid['THETA'], THETA_AXIS, PHI_AXIS, ri, context=context)

	def joule(self):
		"""
		Calculate the power density in watts per square meter (W/m^2) based
		on the electric field and Pedersen conductance.

		Returns:
			ndarray: The power density in W/m^2.
		"""
		self._ensure_var('sigmap')
		etheta, ephi = self.efield()
		SigmaP = self.variables['sigmap']['data']
		return SigmaP * (etheta ** 2 + ephi ** 2)

	def plot(self, varname, contour_step=15., min_lat=45., gs=None,
			 doCB=True, doCBVert=True, doMNDF=False, hemisphere=None):
		"""
		Plot the specified DK variable on a polar grid for the currently
		selected hemisphere.

		Args:
			varname (str): One of 'current', 'sigmap', 'sigmah', 'energy',
				'flux', 'eflux', 'joule'.
			contour_step (float): Spacing in kV between overplotted potential
				contours on the 'current' panel -- see
				kaipy.remix._gridutils.plot_polar_field/contour_levels.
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
			hemisphere (str, optional): If given, calls set_hemisphere(hemisphere) first.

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

		self._ensure_var(varname)

		r = self.grid['R']
		theta = self.grid['THETA']
		vmin = self.variables[varname]['min']
		vmax = self.variables[varname]['max']
		cmap = cmaps[varname]
		norm = None
		mono_diffuse_max = None
		cbtick_abs = False

		if doMNDF and varname in mndf_amax:
			self._ensure_var('amtype')
			# idiff marks the diffuse population (amtype<=2); the mono
			# population (amtype>2) is left untouched, while the diffuse
			# population is sign-flipped purely so the two-toned colormap
			# (cmr.seaweed) can render them with visually distinct colors.
			idiff = self.variables['amtype']['data'] <= 2
			raw_data = self.variables[varname]['data']
			data = np.array(raw_data, copy=True)
			data[idiff] = -np.abs(data[idiff])

			mono_max = raw_data[~idiff].max() if np.any(~idiff) else 0.0
			diff_max = raw_data[idiff].max() if np.any(idiff) else 0.0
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

		potential = None
		potential_vmin = potential_vmax = None
		if varname == 'current':
			self._ensure_var('potential')
			potential = self.variables['potential']['data']
			potential_vmin = self.variables['potential']['min']
			potential_vmax = self.variables['potential']['max']

		plot_polar_field(
			ax, r, theta, data, vmin, vmax, cmap, cblabels[varname],
			contour_step=contour_step,
			doCB=doCB, doCBVert=doCBVert,
			format_str=format_strs[varname], potential=potential,
			potential_vmin=potential_vmin, potential_vmax=potential_vmax,
			norm=norm, cbtick_abs=cbtick_abs, mono_diffuse_max=mono_diffuse_max,
			min_lat=min_lat,
		)

		return ax
