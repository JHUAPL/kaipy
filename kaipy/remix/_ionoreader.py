"""
Shared base class for the ionosphere readers: kaipy.remix.remix (legacy
combined REMIX file), kaipy.remix.dk and kaipy.remix.volt (split-apart
Voltron files).

Every reader exposes the same "friendly" interface on top of its lazily
loaded HDF5 Step (see kaipy.remix._lazydata.LazyStepData):

	>>> d = dk('msphere.dk.h5', 10)          # or volt(...), remix(...)
	>>> d.init_vars()                        # (remix: d.init_vars('north'))
	>>> d.set_hemisphere('north')
	>>> d['sigmap']                          # registered variable
	>>> d['MHD number flux']                 # ANY dataset in the file, by name
	>>> d.available()                        # everything that can be asked for
	>>> d.add_variable('newp', source='New precip', vmin=0, vmax=5)
	>>> d.add_variable('newEflux', func=lambda d: d['newp'] * d['flux'] * 1.6e-9,
	...                depends=('newp', 'flux'), label='New energy flux')
	>>> d.load(['newp', 'sigmap'])           # batch the reads into one file open
	>>> d.plot('newp')

Variables live in `self.variables` (name -> dict), which doubles as the
registry: besides the plotting limits 'min'/'max' and, once computed for the
active hemisphere, 'data', each entry may hold
	source    - name of the dataset in the file (or a tuple of alternatives,
	            the first one present is used); its meaning per reader is set
	            by `_file_key` (e.g. remix appends ' NORTH'/' SOUTH')
	func      - f(reader) -> array, for variables computed from others
	depends   - names `func` needs, so `load` can batch their reads
	transform - f(array, hemisphere) -> array applied after reading/computing
	            (e.g. a unit conversion or a hemisphere-specific sign)
	label, units, cmap, fmt - plotting metadata (defaults come from the
	            dataset's 'Units' attribute and the data itself)
A dataset that is not registered is registered automatically, with its own
name, the first time it is asked for.

Subclasses define how a source maps to file keys and hemisphere arrays
(`_file_key`, `_raw_names`, `_read_source`, `_grid_for`) and their own
init_vars/efield/plot.
"""

import collections.abc

import numpy as np

import kaipy.kaiViz as kv
from kaipy.kdefs import RionE
from kaipy.remix._gridutils import (_grid_to_spherical, split_hemisphere, close_phi_loop,
									plot_polar_field, polar_efield)

Ri = RionE  # radius of ionosphere in 1000 km

GRID_KEYS = ('X', 'Y', 'R', 'THETA')
HEMISPHERES = ('NORTH', 'SOUTH')

def upward_fac(fac, hemisphere):
	"""
	`transform` turning field-aligned current stored along B (positive
	parallel to the magnetic field, which points down into the northern
	ionosphere and up out of the southern one) into upward=positive: the
	northern sign is flipped, the southern one kept.
	"""
	return -fac if hemisphere == 'NORTH' else fac


class EnergyFlux:
	"""
	`func` computing energy flux [erg/cm2/s] from the variables holding
	average energy [keV] and number flux [1/cm2/s], to conform to Newell++,
	doi:10.1029/2009JA014326, 2009. (A class rather than a lambda so readers
	stay picklable.)
	"""

	def __init__(self, energy, flux):
		self.energy = energy
		self.flux = flux

	def __call__(self, reader):
		return reader[self.energy] * reader[self.flux] * 1.6e-9


def joule_mW(reader):
	"""`func` for the Joule heating rate in mW/m^2."""
	return reader.joule() * 1.e3


# add_variable(cmap=...) default: choose a colormap from the data. (None is a
# valid explicit choice, meaning matplotlib's default colormap.)
AUTO = object()


class IonoReader(collections.abc.Mapping):
	r"""
	Base class for the ionosphere readers; see the module docstring.

	Args:
		h5file (str): Path to the HDF5 file.
		step (int): The step number of the data to be loaded.
	"""

	# LazyStepData subclass used for `self.ion`
	_LAZY = None
	# name -> add_variable() keyword arguments
	_DEFAULT_VARIABLES = {}
	# set_hemisphere() requires a prior init_vars() call
	_REQUIRE_INIT = True

	# Identity semantics: Mapping's default __eq__ would compare (and so
	# load) every variable.
	__eq__ = object.__eq__
	__hash__ = object.__hash__

	def __init__(self, h5file, step):
		self.ion = self._LAZY(h5file, step)
		self.Initialized = False
		self.grid = {}
		self._hemisphere = None
		self.variables = {}
		for name, spec in self._default_variables().items():
			self.add_variable(name, **spec)

	def _default_variables(self):
		"""Default variable registry (a method so subclasses can use runtime values)."""
		return self._DEFAULT_VARIABLES

	# ------------------------------------------------------------------
	# Subclass hooks
	# ------------------------------------------------------------------
	def _file_key(self, source, hemisphere):
		"""Dataset key in self.ion holding `source` for `hemisphere`."""
		return source

	def _raw_names(self):
		"""Names of the file's datasets usable as a `source`."""
		return set(self.ion.dataset_names())

	def _read_source(self, source, hemisphere):
		"""Array of `source` for `hemisphere`, oriented pole (index 0) to equator."""
		raise NotImplementedError

	def _grid_for(self, hemisphere):
		"""{'X','Y','R','THETA'} arrays for `hemisphere`."""
		raise NotImplementedError

	def _extra_load_keys(self):
		"""Dataset keys `load` always reads along with the variables (e.g. the grid)."""
		return set()

	# ------------------------------------------------------------------
	# Registry
	# ------------------------------------------------------------------
	def add_variable(self, name, source=None, func=None, depends=(), transform=None,
					 label=None, units=None, cmap=AUTO, vmin=None, vmax=None, fmt=None):
		"""
		Register (or replace) variable `name`; see the module docstring.

		Exactly one of `source` (a dataset name in the file, or a tuple of
		alternatives) or `func` (f(reader) -> array) may be given; with
		neither, the entry only holds plotting metadata. `vmin`/`vmax` set the
		plotting limits (stored as 'min'/'max'); left out, they are taken from
		the data when plotting.

		`func` and `transform` are stored on the reader, so a lambda or a
		locally defined function there makes the reader unpicklable (e.g. it
		can't then be passed to a multiprocessing worker). Use a module-level
		function, or a class with __call__ (see EnergyFlux), when that matters.
		"""
		if source is not None and func is not None:
			raise ValueError("add_variable(%r): give either source or func, not both" % name)
		spec = {'source': source, 'func': func, 'depends': tuple(depends), 'transform': transform,
				'label': label, 'units': units, 'fmt': fmt}
		if cmap is not AUTO:
			spec['cmap'] = cmap
		if vmin is not None:
			spec['min'] = vmin
		if vmax is not None:
			spec['max'] = vmax
		self.variables[name] = spec

	def available(self):
		"""Sorted names that can be asked for: registered variables and the file's datasets."""
		return sorted(set(self.variables) | self._raw_names())

	def _spec(self, name):
		if name in self.variables:
			return self.variables[name]
		if name in self._raw_names():
			self.add_variable(name, source=name)
			return self.variables[name]
		raise KeyError(
			"%r is neither a registered variable nor a dataset in %s of %s; see available()"
			% (name, self.ion._group, self.ion.h5file)
		)

	def _pick_source(self, spec):
		"""The first of spec['source'] (name or tuple of names) present in the file, or None."""
		sources = spec.get('source')
		if sources is None:
			return None
		if isinstance(sources, str):
			sources = (sources,)
		for source in sources:
			if any(self._file_key(source, h) in self.ion for h in HEMISPHERES):
				return source
		return None

	def _has_data(self, name):
		"""Whether `name` can be produced from this file (without reading it)."""
		spec = self._spec(name)
		if spec.get('func') is not None:
			return all(self._has_data(dep) for dep in spec['depends'])
		return self._pick_source(spec) is not None

	# ------------------------------------------------------------------
	# Loading and hemisphere selection
	# ------------------------------------------------------------------
	def load(self, names, hemisphere=None):
		"""
		Read the datasets behind `names` (and what they depend on) in one
		HDF5 open. Names whose dataset is missing from the file are skipped
		(asking for their data later raises KeyError); names that are
		neither registered nor in the file raise KeyError.

		Args:
			names (iterable of str): Variable or dataset names.
			hemisphere (str, optional): Only read this hemisphere's datasets
				(relevant for readers storing hemispheres separately).
		"""
		hemis = HEMISPHERES if hemisphere is None else (hemisphere.upper(),)
		names = list(names)

		def keys():
			# Evaluated by preload once the file's dataset names are known,
			# so discovering them doesn't cost a separate file open.
			keys = set(self._extra_load_keys())
			todo, seen = list(names), set()
			while todo:
				name = todo.pop()
				if name in seen:
					continue
				seen.add(name)
				spec = self._spec(name)
				todo.extend(spec['depends'])
				source = self._pick_source(spec)
				if source is not None:
					keys.update(self._file_key(source, h) for h in hemis)
			return keys

		self.ion.preload(keys)

	def set_hemisphere(self, hemisphere):
		"""
		Select the hemisphere that data access, efield and plot refer to.
		Variables whose datasets are already loaded get their data right
		away (no file access); everything else is read on first access.
		"""
		if self._REQUIRE_INIT and not self.Initialized:
			raise RuntimeError("Call init_vars() before selecting a hemisphere.")
		h = hemisphere.upper()
		if h not in HEMISPHERES:
			raise ValueError("hemisphere must be 'NORTH' or 'SOUTH'")
		if not self._REQUIRE_INIT:
			self.Initialized = True
		self._hemisphere = h
		self.grid = self._grid_for(h)
		self._drop_data()
		for name, spec in self.variables.items():
			if spec.get('func') is None:
				source = self._pick_source(spec)
				if source is not None and self._file_key(source, h) in self.ion._cache:
					self._ensure(name)

	def _drop_data(self):
		for spec in self.variables.values():
			spec.pop('data', None)

	def _require_hemisphere(self):
		if not self.Initialized or self._hemisphere is None:
			raise RuntimeError(
				"Call init_vars() and select a hemisphere (set_hemisphere) before accessing data."
			)

	def _ensure(self, name):
		"""Data of `name` for the active hemisphere, reading/computing it if needed."""
		self._require_hemisphere()
		spec = self._spec(name)
		if 'data' in spec:
			return spec['data']
		if spec.get('func') is not None:
			data = spec['func'](self)
		else:
			source = self._pick_source(spec)
			if source is None:
				raise KeyError(
					"No dataset for %r (source %r) in %s of %s"
					% (name, spec.get('source'), self.ion._group, self.ion.h5file)
				)
			data = self._read_source(source, self._hemisphere)
		if spec.get('transform') is not None:
			data = spec['transform'](data, self._hemisphere)
		spec['data'] = data
		return data

	# ------------------------------------------------------------------
	# Mapping interface: grid keys plus registered variables
	# ------------------------------------------------------------------
	def __getitem__(self, key):
		self._require_hemisphere()
		if key in GRID_KEYS:
			return self.grid[key]
		return self._ensure(key)

	def __contains__(self, key):
		if not self.Initialized or self._hemisphere is None:
			return False
		return key in GRID_KEYS or key in self.variables or key in self._raw_names()

	def __iter__(self):
		if not self.Initialized or self._hemisphere is None:
			return iter(())
		return iter(list(GRID_KEYS) + list(self.variables))

	def __len__(self):
		return sum(1 for _ in self)

	# ------------------------------------------------------------------
	# Physics and plotting helpers shared by all readers
	# ------------------------------------------------------------------
	def joule(self):
		"""Joule heating rate SigmaP*|E|^2 in W/m^2 for the active hemisphere."""
		etheta, ephi = self.efield()
		return self['sigmap'] * (etheta ** 2 + ephi ** 2)

	def label(self, name):
		"""Plot label of `name`: its registered label, else 'name [Units]' from the file."""
		spec = self._spec(name)
		if spec.get('label'):
			return spec['label']
		units = spec.get('units')
		if units is None:
			source = self._pick_source(spec)
			if source is not None:
				h = self._hemisphere or 'NORTH'
				key = self._file_key(source, h)
				if key not in self.ion:
					key = self._file_key(source, 'SOUTH' if h == 'NORTH' else 'NORTH')
				units = self.ion.attrs(key).get('Units', '')
		return '%s [%s]' % (name, units) if units else name

	def plot_style(self, name, data=None):
		"""
		(label, cmap, vmin, vmax, fmt) for plotting `name`. Anything not
		registered is chosen from the data: a diverging colormap centred on
		zero if it has both signs (else the default sequential one), limits
		at its 1st/99th percentiles, and a '%.2g' number format.
		"""
		spec = self._spec(name)
		if data is None:
			data = self[name]
		finite = np.asarray(data)[np.isfinite(data)]
		signed = finite.size > 0 and finite.min() < 0 < finite.max()
		cmap = spec['cmap'] if 'cmap' in spec else ('RdBu_r' if signed else None)
		vmin, vmax = spec.get('min'), spec.get('max')
		if vmin is None or vmax is None:
			if finite.size == 0:
				lo, hi = 0., 1.
			elif signed:
				hi = float(np.percentile(np.abs(finite), 99))
				lo = -hi
			else:
				lo, hi = (float(v) for v in np.percentile(finite, [1, 99]))
			vmin = lo if vmin is None else vmin
			vmax = hi if vmax is None else vmax
		fmt = spec.get('fmt') or '%.2g'
		return self.label(name), cmap, vmin, vmax, fmt


class GlobalGridReader(IonoReader):
	r"""
	Base for readers whose file stores one global grid/field per Step,
	spanning both hemispheres along THETA_AXIS (kaipy.remix.dk,
	kaipy.remix.volt). A source is read once for the whole globe (phi seam
	closed if `_CLOSE_PHI`), and each hemisphere is a cheap view/flip of it
	(kaipy.remix._gridutils.split_hemisphere). Grid and field values are
	collocated (same shape).
	"""

	THETA_AXIS = 1
	PHI_AXIS = 0
	# Append the first phi slice at the end (for files that don't repeat it)
	_CLOSE_PHI = False
	# Reader name used in messages
	_NAME = ''
	# Root dataset with the grid's third coordinate, for grids not stored on
	# the unit sphere (e.g. Volt's X, Y, Z are in planetary radii, on a
	# sphere of radius Ri/Rp); X and Y are then divided by the grid radius so
	# that R = sqrt(X^2+Y^2) is sin(colatitude), as polar_efield and the
	# plots assume.
	_Z_KEY = None
	# Mono/diffuse colorbar linear-threshold ceilings (see plot's doMNDF)
	_MNDF_AMAX = {'energy': 20, 'flux': 1.e9, 'eflux': 10}

	def __init__(self, h5file, step):
		super().__init__(h5file, step)
		self._global_grid = {}
		self._global_cache = {}  # source -> global (closed) array

	def _extra_load_keys(self):
		return {'X', 'Y'} if self._Z_KEY is None else {'X', 'Y', self._Z_KEY}

	def get_spherical(self, x, y):
		"""
		Convert Cartesian coordinates (x, y) to spherical coordinates (r, theta).

		_grid_to_spherical fixes up the azimuthal wraparound point assuming
		phi varies along axis 1 of its input; here phi varies along axis 0
		(PHI_AXIS), so x and y are transposed for the call and back.
		"""
		r, theta = _grid_to_spherical(x.T, y.T)
		return r.T, theta.T

	def _close(self, arr):
		if self._CLOSE_PHI:
			arr = close_phi_loop(arr, axis=self.PHI_AXIS)
			arr.flags.writeable = False
		return arr

	def _load_grid(self):
		if self._global_grid:
			return
		x, y = self.ion['X'], self.ion['Y']
		if self._Z_KEY is not None:
			radius = np.sqrt(x ** 2 + y ** 2 + self.ion[self._Z_KEY] ** 2)
			x, y = x / radius, y / radius
			x.flags.writeable = False
			y.flags.writeable = False
		# Spherical coords from the raw (open) grid so _grid_to_spherical's
		# phi-seam fixup applies to the original first column only, then
		# closed the same way as X/Y.
		r, theta = self.get_spherical(x, y)
		self._global_grid = {'X': self._close(x), 'Y': self._close(y),
							 'R': self._close(r), 'THETA': self._close(theta)}

	def _grid_for(self, hemisphere):
		self._load_grid()
		return {k: split_hemisphere(v, hemisphere, self.THETA_AXIS) for k, v in self._global_grid.items()}

	def _read_source(self, source, hemisphere):
		g = self._global_cache.get(source)
		if g is None:
			self._load_grid()
			g = self.ion[source]
			if g.shape != self.ion['X'].shape:
				raise ValueError(
					"%r has shape %s but the %s grid is %s: it is not defined on the grid "
					"points (e.g. cell-centred or a vector), which is not supported"
					% (source, g.shape, self._NAME, self.ion['X'].shape)
				)
			g = self._close(g)
			self._global_cache[source] = g
		return split_hemisphere(g, hemisphere, self.THETA_AXIS)

	def init_vars(self, variables=None):
		"""
		Read this Step's global (both-hemisphere) data in one batched HDF5
		read, restricted to `variables` if given (default: every registered
		variable). Anything left out is read on first access instead. Call
		set_hemisphere afterwards to select a hemisphere.

		Args:
			variables (list of str, optional): Variable or dataset names.
		"""
		names = list(self.variables) if variables is None else list(variables)
		self.load(names)
		self.Initialized = True
		self._hemisphere = None
		self.grid = {}
		self._drop_data()

	def efield(self, ri=Ri * 1e3):
		"""
		Electric field E = -grad(Psi) on the collocated grid of the active
		hemisphere, via kaipy.remix._gridutils.polar_efield.

		Args:
			ri (float, optional): Ionosphere radius in meters.

		Returns:
			tuple: (etheta, ephi) in V/m.
		"""
		self._require_hemisphere()
		Psi = self['potential']
		context = '%s Step#%d %s' % (self._NAME, self.ion.step, self._hemisphere)
		return polar_efield(Psi, self.grid['R'], self.grid['THETA'], self.THETA_AXIS, self.PHI_AXIS, ri, context=context)

	def plot(self, varname, contour_step=15., min_lat=45., gs=None,
			 doCB=True, doCBVert=True, doMNDF=False, hemisphere=None, doInset=False):
		"""
		Plot a variable (registered or any grid-shaped dataset in the file)
		on a polar grid for the selected hemisphere.

		Args:
			varname (str): Variable or dataset name; see available().
			contour_step (float): Spacing in kV between overplotted potential
				contours on the 'current' panel -- see
				kaipy.remix._gridutils.plot_polar_field/contour_levels.
			min_lat (float): Lowest latitude (in degrees) to show; crops the
				plotted view without slicing the underlying data.
			gs (GridSpec): The GridSpec cell to use for subplot placement
				(default: None, i.e. a full-figure Axes is created).
			doCB (bool): Whether to show the colorbar.
			doCBVert (bool): Whether the colorbar is vertical.
			doMNDF (bool): For varname in ('energy', 'flux', 'eflux'), split
				the plot into "mono" (amtype > 2) and "diffuse" (<= 2)
				precipitation with a two-toned colormap, mirroring
				kaipy.remix.remix.remix.plot's doMNDF option. Ignored for
				every other varname.
			hemisphere (str, optional): If given, calls set_hemisphere(hemisphere) first.
			doInset (bool): Draw a small, unannotated inset panel (no
				colorbar, text or hour labels; same orientation and grid as
				kaipy.remix.remix.remix.plot(doInset=True)), e.g. for
				kaipy.gamera.msphViz.AddIonBoxes.

		Returns:
			ax (AxesSubplot): The AxesSubplot object containing the plot.
		"""
		import matplotlib.pyplot as plt
		import cmasher  # noqa: F401 (registers the 'cmr.*' colormaps)

		if hemisphere is not None:
			self.set_hemisphere(hemisphere)
		self._require_hemisphere()

		raw = self[varname]
		label, cmap, vmin, vmax, fmt = self.plot_style(varname, raw)
		norm = None
		mono_diffuse_max = None
		cbtick_abs = False

		if doMNDF and varname in self._MNDF_AMAX:
			# idiff marks the diffuse population (amtype<=2); it is
			# sign-flipped (on a copy) purely so the two-toned colormap
			# (cmr.seaweed) renders the two populations distinctly.
			idiff = self['amtype'] <= 2
			data = np.array(raw, copy=True)
			data[idiff] = -np.abs(data[idiff])

			mono_max = raw[~idiff].max() if np.any(~idiff) else 0.0
			diff_max = raw[idiff].max() if np.any(idiff) else 0.0
			mono_diffuse_max = (mono_max, diff_max)

			amax = self._MNDF_AMAX[varname]
			norm = kv.genNorm(amax, doSymLog=False, linP=0.01 * amax)
			cmap = plt.get_cmap('cmr.seaweed')
			cbtick_abs = True
		else:
			data = raw

		fig = plt.gcf()
		if gs is not None:
			ax = fig.add_subplot(gs, polar=True)
		else:
			ax = fig.add_subplot(polar=True)

		potential = None
		potential_vmin = potential_vmax = None
		if varname == 'current':
			potential = self['potential']
			potential_vmin = self.variables['potential'].get('min')
			potential_vmax = self.variables['potential'].get('max')

		plot_polar_field(
			ax, self.grid['R'], self.grid['THETA'], data, vmin, vmax, cmap, label,
			contour_step=contour_step,
			doCB=doCB, doCBVert=doCBVert,
			format_str=fmt, potential=potential,
			potential_vmin=potential_vmin, potential_vmax=potential_vmax,
			norm=norm, cbtick_abs=cbtick_abs, mono_diffuse_max=mono_diffuse_max,
			min_lat=min_lat, doInset=doInset, tOff=0. if doInset else np.pi / 2.,
		)

		return ax
