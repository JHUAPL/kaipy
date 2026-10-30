
# Third-party modules
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
import kaipy.kaiViz as kv
import cmasher as cmr

# Kaipy modules
from kaipy.kdefs import RionE, REarth
from kaipy.remix._gridutils import _grid_to_spherical
from kaipy.remix._lazydata import LazyStepData
from kaipy.remix._ionoreader import IonoReader, GRID_KEYS, upward_fac, EnergyFlux, joule_mW

Ri      = RionE          # radius of ionosphere in 1000km
Re      = REarth*1.e-6   # radius of Earth in 1000km
mu0o4pi = 1.e-7          # mu0=4pi*10^-7 => mu0/4pi=10^-7

#Setting globals here to grab them from other modules
facMax = 1.5
facCM = cm.RdBu_r
flxCM = cm.inferno
eflxCM = plt.get_cmap('cmr.seaweed')


def _floor_energy(energy, hemisphere):
	"""Copy with zero/NaN average energies set to 1e-20 (so flux = eflux/energy is defined)."""
	energy = energy.copy()
	energy[energy == 0] = 1.e-20
	energy[np.isnan(energy)] = 1.e-20
	return energy


def _per_m3_to_per_cc(density, hemisphere):
	"""Density /m^3 -> /cc."""
	return density * 1.0e-6


class _FluxFromEnergyFlux:
	"""
	`func` for number flux [1/cm2/s] from energy flux [erg/cm2/s] and the
	(floored, see _floor_energy) average energy [keV]; zero where the energy
	was floored. (A class rather than a closure so readers stay picklable.)
	"""

	def __init__(self, eflux, energy):
		self.eflux = eflux
		self.energy = energy

	def __call__(self, r):
		flux = r[self.eflux] / r[self.energy] / (1.6e-9)
		flux[r[self.energy] == 1.e-20] = 0.
		return flux


class LazyIonData(LazyStepData):
	r"""
	Lazily-loading, read-only mapping over the REMIX ionosphere Step data.
	See kaipy.remix._lazydata.LazyStepData for the shared lazy-read/cache/
	preload behavior.

	Grid coordinates ('X', 'Y', 'R', 'THETA') are read once at construction
	time since they are small and used throughout the remix class ('R'/
	'THETA' are derived from 'X'/'Y', not stored in the file). Every other
	dataset in the requested Step group (e.g. 'Pedersen conductance NORTH')
	is read from the HDF5 file only the first time it is accessed via
	__getitem__ (e.g. ion['Pedersen conductance NORTH']), then cached in
	memory for the lifetime of this object.

	Args:
		h5file (str): The path to the REMIX file in HDF5 format.
		step (int): The step number of the data to be loaded.
	"""

	_root_keys = frozenset({'X', 'Y'})

	def _discover(self, f):
		x = f['X'][:]
		y = f['Y'][:]
		r, theta = _grid_to_spherical(x, y)
		self._store('X', x)
		self._store('Y', y)
		self._store('R', r)
		self._store('THETA', theta)

	def clear_cache(self, keep=None):
		"""
		Drop cached Step datasets to free memory, keeping the grid
		coordinates ('X', 'Y', 'R', 'THETA') since they are cheap and used
		throughout the remix class. Subsequent access to a cleared key
		transparently re-reads it from disk.
		"""
		super().clear_cache(keep=keep if keep is not None else ('X', 'Y', 'R', 'THETA'))


class remix(IonoReader):
	r"""
	A class for handling and manipulating ion data in the REMIX format.

	Args:
		h5file (str): The path to the REMIX file in HDF5 format.
		step (int): The step number of the data to be loaded.

	Attributes:
		ion (LazyIonData): A lazily-loading, dict-like mapping of ion data and
			grid coordinates. Grid coordinates ('X', 'Y', 'R', 'THETA') are read
			at construction time; every other Step dataset (e.g. 'Pedersen
			conductance NORTH') is read from disk only the first time it is
			accessed, then cached in memory.
		Initialized (bool): Indicates whether the object has been initialized.

	Methods:
		__init__(self, h5file, step)
			Initializes the remix object and loads the ion data.

		init_vars(self, hemisphere)
			Initializes the variables based on the specified hemisphere.
	
		get_spherical(self, x, y)
			Converts Cartesian coordinates to spherical coordinates.
	
		distance(self, p0, p1)
			Calculates the Euclidean distance between two points in R^3.
	
		calcFaceAreas(self, x, y)
			Calculates the area of each face in a quad mesh.
	
		plot(self, varname, ncontours=16, addlabels={}, gs=None, doInset=False, doCB=True, doCBVert=True, doGTYPE=False, nPP=0, doMNDF=False)
			Plots the specified variable.
	
		efield(self, returnDeltas=False, ri=Ri*1e3)
			Calculates the electric field at each point in the grid.
	
		joule(self)
			Calculates the power density in watts per square meter (W/m^2) based on the electric field and conductivity.
	
		cartesianCellCenters(self)
			Calculates the Cartesian cell centers.
	
		hCurrents(self)
			Calculates the horizontal currents.
	
		dB(self, xyz, hallOnly=True, Rin=2.0, rsegments=10)
			Computes the magnetic field (B-field) at given points.
	
		BSFluxTubeInt(self,xyz,Rinner,rsegments = 10)
			Computes flux-tube Biot-Savart integral \int dl bhat x r'/|r'|^3.

	Note: 
		This class assumes that the REMIX file is in a specific format and follows certain naming conventions for the variables.
	"""

	_LAZY = LazyIonData
	_REQUIRE_INIT = False

	# Variables populated by init_vars for each `sliced` choice
	_POT_VARS = ['potential', 'current', 'sigmap', 'sigmah', 'energy', 'flux', 'eflux']
	_ALL_VARS = ['beta', 'deltae', 'amtype', 'gtype', 'npsp',
				 'Menergy', 'Mflux', 'Meflux', 'Denergy', 'Deflux', 'Dflux',
				 'Penergy', 'Peflux', 'Pflux']
	_PRECIP_VARS = ['Benergy', 'Bflux', 'Beflux', 'Cenergy', 'Cflux', 'Ceflux', 'Cusp', 'Spar']
	_SLICES = {
		'pot': _POT_VARS,
		'all': _POT_VARS + _ALL_VARS + _PRECIP_VARS,
		'precip': _PRECIP_VARS,
	}

	def __init__(self, h5file, step):
		"""
		Initialize the Remix object.

		Args:
			h5file (str): The path to the H5 file.
			step (int): The step number.

		Attributes:
			ion (LazyIonData): The lazily-loading ion object to store data and coordinates.
			Initialized (bool): Flag indicating if a hemisphere has been selected.
			variables (dict): The variable registry: data limits for plotting,
				where each variable comes from, and (for the selected
				hemisphere) its data.
		"""
		# Step datasets (e.g. 'Pedersen conductance NORTH') are read from
		# h5file lazily, on first access, instead of eagerly loading every
		# variable up front. Which ones init_vars reads is controlled by its
		# 'sliced' argument.
		super().__init__(h5file, step)
		# Slice of the last init_vars call (restored by dB)
		self._sliced = None

	def _default_variables(self):
		# A method (not a class attribute) so 'current' picks up the module's
		# facMax at construction time, as before.
		def eflux(energy, flux):
			# energy flux in erg/cm2/s, to conform to Newell++, doi:10.1029/2009JA014326, 2009
			return dict(func=EnergyFlux(energy, flux), depends=(energy, flux))

		def flux_from_eflux(eflux_name, energy):
			return dict(func=_FluxFromEnergyFlux(eflux_name, energy), depends=(eflux_name, energy))

		return {
			'potential': dict(source='Potential', vmin=-100, vmax=100),
			# note, converting north to common convention (upward=positive)
			'current': dict(source='Field-aligned current', transform=upward_fac, vmin=-facMax, vmax=facMax),
			'sigmap': dict(source='Pedersen conductance', vmin=1, vmax=20),
			'sigmah': dict(source='Hall conductance', vmin=2, vmax=40),
			'energy': dict(source='Average energy', vmin=0, vmax=20),
			'flux': dict(source='Number flux', vmin=0, vmax=1.e9),
			'eflux': dict(eflux('energy', 'flux'), vmin=0, vmax=10.),
			'efield': dict(vmin=-1, vmax=1),
			'joule': dict(func=joule_mW, depends=('potential', 'sigmap'), vmin=0, vmax=10),  # mW/m^2
			'jhall': dict(vmin=-2, vmax=2),
			'gtype': dict(source='RCM grid type', vmin=0, vmax=1),
			'npsp': dict(source='RCM plasmasphere density', transform=_per_m3_to_per_cc, vmin=0, vmax=1.e3),  # /m^3 -> /cc
			'Menergy': dict(source='Zhang average energy', vmin=0, vmax=20),
			'Mflux': dict(source='Zhang number flux', vmin=0, vmax=1.e10),
			'Meflux': dict(eflux('Menergy', 'Mflux'), vmin=0, vmax=10.),
			'Denergy': dict(source='IM average energy', transform=_floor_energy, vmin=0, vmax=20),
			'Dflux': dict(flux_from_eflux('Deflux', 'Denergy'), vmin=0, vmax=1.e10),
			'Deflux': dict(source='IM Energy flux', vmin=0, vmax=10.),
			'Penergy': dict(source='IM average energy proton', transform=_floor_energy, vmin=0, vmax=240),
			'Pflux': dict(flux_from_eflux('Peflux', 'Penergy'), vmin=0, vmax=1.e7),
			'Peflux': dict(source='IM Energy flux proton', vmin=0, vmax=1.),
			'beta': dict(source='RCM beta', vmin=0.0, vmax=0.5),
			'deltae': dict(source='Mono potential drop', vmin=0, vmax=20),
			'amtype': dict(source='Auroral model type', vmin=0, vmax=3),
			'Benergy': dict(source='BBE average energy', vmin=0, vmax=1),
			'Bflux': dict(source='BBE number flux', vmin=0, vmax=1.e10),
			'Beflux': dict(eflux('Benergy', 'Bflux'), vmin=0, vmax=5.),
			'Cenergy': dict(source='CUSP average energy', vmin=0, vmax=2),
			'Cflux': dict(source='CUSP number flux', vmin=0, vmax=1.e10),
			'Ceflux': dict(eflux('Cenergy', 'Cflux'), vmin=0, vmax=5.),
			'Cusp': dict(source='CUSP mask', vmin=0, vmax=1),
			'Spar': dict(source='HL Field-aligned Poynting flux', vmin=-2.0, vmax=2.0),
		}

	# Datasets are stored per hemisphere as '<source> NORTH'/'<source> SOUTH'
	def _file_key(self, source, hemisphere):
		return '%s %s' % (source, hemisphere)

	def _raw_names(self):
		return {k.rsplit(' ', 1)[0] for k in self.ion.dataset_names() if k.endswith((' NORTH', ' SOUTH'))}

	def _read_source(self, source, hemisphere):
		data = self.ion[self._file_key(source, hemisphere)]
		# southern data is mirrored so it is viewed from above like the north
		return data if hemisphere == 'NORTH' else data[:, ::-1]

	def _grid_for(self, hemisphere):
		# one (corner) grid shared by both hemispheres
		return {k: self.ion[k] for k in GRID_KEYS}

	def init_vars(self, hemisphere, sliced='all'):
		"""
		Select a hemisphere and read its variables in one file open.

		Args:
			hemisphere (str): The hemisphere ('north' or 'south').
			sliced (str): Which group of variables to read now: 'pot'
				(potential, FAC, conductances, energy/number flux), 'precip'
				(BBE/cusp precipitation, Poynting flux) or 'all' (both, plus
				the RCM/IM fields). Variables whose dataset is not in the file
				are skipped. Anything not read here is still available on
				first access (r['name'], plot), read from disk at that point.

		Returns:
			None
		"""
		h = hemisphere.upper()
		names = self._SLICES.get(sliced, ())
		self.load(names, hemisphere=h)
		self.set_hemisphere(h)
		for name in names:
			if self._has_data(name):
				self._ensure(name)
		self._sliced = sliced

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
	

	def distance(self, p0, p1):
		"""Calculate the Euclidean distance between two points in R^3.

		Args:
			p0 (tuple): The coordinates of the first point in R^3.
			p1 (tuple): The coordinates of the second point in R^3.

		Returns:
			float: The Euclidean distance between p0 and p1.

		"""
		return np.sqrt((p0[0] - p1[0]) ** 2 +
					   (p0[1] - p1[1]) ** 2 + (p0[2] - p1[2]) ** 2)

	def calcFaceAreas(self, x, y):
		"""
		Calculate the area of each face in a quad mesh.

		Args:
			x (numpy.ndarray): Array of x-coordinates of shape (nLonP1, nLatP1).
			y (numpy.ndarray): Array of y-coordinates of shape (nLonP1, nLatP1).

		Returns:
			area (numpy.ndarray): Array of face areas of shape (nLon, nLat).

		Example:
			>>> calcFaceAreas(numpy.array([[0., 1.], [1., 0.]]), numpy.array([[0., 1.], [1., 0.]]))
			array([[2.]])
		"""
		z = np.sqrt(1.0 - x ** 2 - y ** 2)
		p = np.stack((x, y, z))  # corner positions, shape (3, nLonP1, nLatP1)

		def dist(a, b):
			return np.sqrt(((a - b) ** 2).sum(axis=0))

		left  = dist(p[:, :-1, :-1], p[:, :-1, 1:])
		right = dist(p[:, 1:, :-1], p[:, 1:, 1:])
		top   = dist(p[:, :-1, 1:], p[:, 1:, 1:])
		bot   = dist(p[:, :-1, :-1], p[:, 1:, :-1])

		return 0.5 * (left + right) * 0.5 * (top + bot)


	# TODO: define and consolidate allowed variable names
	def plot(self, varname, ncontours=16, addlabels={}, gs=None, doInset=False, doCB=True, doCBVert=True, doGTYPE=False, nPP=0, doMNDF=False):
		"""
		Plot the specified variable on a polar grid.

		Args:
			varname (str): The name of the variable to plot.
			ncontours (int): The number of potential contours to plot (default: 16).
			addlabels (dict): Additional colorbar labels to add (default: {}).
			gs (GridSpec): The GridSpec object to use for subplot placement (default: None).
			doInset (bool): Whether to create an inset plot (default: False).
			doCB (bool): Whether to show the colorbar (default: True).
			doCBVert (bool): Whether to show the colorbar vertically (default: True).
			doGTYPE (bool): Whether to overplot grid type contours (default: False).
			nPP (real): plasmaspheric number density contour (default: 0 and not shown).
			doMNDF (bool): Whether to plot mono/diffuse using gree/blue colorbar (default: False).

		Returns:
			ax (AxesSubplot): The AxesSubplot object containing the plot.
		"""
		# define function for potential contour overplotting
		# to keep code below clean and compact
		def potential_overplot(doInset=False):
			"""
			Plot contours of the potential.

			Args:
				doInset (bool): Whether to create an inset plot. Default is False.

			Returns:
				None
			"""
			tc = 0.25*(theta[:-1,:-1]+theta[1:,:-1]+theta[:-1,1:]+theta[1:,1:])
			rc = 0.25*(r[:-1,:-1]+r[1:,:-1]+r[:-1,1:]+r[1:,1:])

			# trick to plot contours smoothly across the periodic boundary:
			# wrap around: note, careful with theta -- need to add 2*pi to keep it ascending
			# otherwise, contours mess up
			tc = np.hstack([tc,2.*np.pi+tc[:,[0]]])
			rc = np.hstack([rc,rc[:,[0]]])
			tmp=self['potential']
			lower = self.variables['potential']['min']
			upper = self.variables['potential']['max']
			tmp = np.hstack([tmp,tmp[:,[0]]])

			# similar trick to make contours go through the pole
			# add pole
			tc = np.vstack([tc[[0],:],tc])
			rc = np.vstack([0.*rc[[0],:],rc])            
			tmp = np.vstack([tmp[0,:].mean()*np.ones_like(tmp[[0],:]),tmp])                           

			# finally, plot
			if (doInset):
				LW = 0.25
				alpha = 1
				tOff = 0.0
			else:
				LW = 0.5
				alpha = 1
				tOff = np.pi/2.
			contours = np.linspace(lower,upper,ncontours)
			ax.contour(tc+tOff,rc,tmp,contours,colors='black',linewidths=LW,alpha=alpha)

			if (not doInset):
				# also, print min/max values of the potential
				ax.text(73.*np.pi/180.,1.03*r.max(),('min: '+format_str+'\nmax: ' +format_str) % 
					  (tmp.min() ,tmp.max()))

		# define function for grid type contour overplotting
		# to keep code below clean and compact
		def boundary_overplot(con_name, con_level, con_color, doInset=False):
			"""
			Plot contours on a polar plot with optional boundary wrapping and pole extension.

			Args:
				con_name (str): The name of the contour variable.
				con_level (list): The contour levels to plot.
				con_color (str): The color of the contours.
				doInset (bool, optional): Whether to create an inset plot. Defaults to False.

			Returns:
				None
			"""
			tc = 0.25 * (theta[:-1, :-1] + theta[1:, :-1] + theta[:-1, 1:] + theta[1:, 1:])
			rc = 0.25 * (r[:-1, :-1] + r[1:, :-1] + r[:-1, 1:] + r[1:, 1:])

			# trick to plot contours smoothly across the periodic boundary:
			# wrap around: note, careful with theta -- need to add 2*pi to keep it ascending
			# otherwise, contours mess up
			tc = np.hstack([tc, 2. * np.pi + tc[:, [0]]])
			rc = np.hstack([rc, rc[:, [0]]])
			tmp = self[con_name]
			tmp = np.hstack([tmp, tmp[:, [0]]])

			# similar trick to make contours go through the pole
			# add pole
			tc = np.vstack([tc[[0], :], tc])
			rc = np.vstack([0. * rc[[0], :], rc])
			tmp = np.vstack([tmp[0, :].mean() * np.ones_like(tmp[[0], :]), tmp])

			# finally, plot
			if doInset:
				LW = 0.5
				alpha = 1
				tOff = 0.0
			else:
				LW = 0.75
				alpha = 1
				tOff = np.pi / 2.
			contour = ax.contour(tc + tOff, rc, tmp, levels=con_level, colors=con_color, linewidths=LW, alpha=alpha)
			if con_name=='npsp':
				cl_con = 'red'
				ax.clabel(contour, inline=False, fontsize=8, fmt=lambda val: f"Npsph={val:.1f}", colors=cl_con, use_clabeltext=True)
			if con_name=='gtype':
				cl_con = 'purple'
				ax.clabel(contour, inline=False, fontsize=8, fmt=lambda val: f"GIMAG={val:.2f}", colors=cl_con, use_clabeltext=True)

		if not self.Initialized:
			raise RuntimeError("Variables should be initialized for the specific hemisphere (call init_vars) prior to plotting.")
		self._ensure(varname)

		# Aliases to keep things short
		x = self.ion['X']
		y = self.ion['Y']
		r = self.ion['R']
		theta = self.ion['THETA']

		# List all possible variable names here, add more from the input parameter if needed
		cblabels = {'potential' : r'Potential [kV]',
					'current'   : r'Current density [$\mu$A/m$^2$]',
					'sigmap'    : r'Pedersen conductance [S]',
					'sigmah'    : r'Hall conductance [S]',
					'energy'    : r'Energy [keV]',
					'flux'      : r'Flux [1/cm$^2$s]',
					'eflux'     : r'Energy flux [erg/cm$^2$s]',
					'gtype'     : r'IMAG grid type',
					'beta'      : r'$\beta$',
					'deltae'    : r'$\Delta$E [kV]',
					'amtype'    : r'Auroral model type',
					'ephi'      : r'$E_\phi$ [mV/m]',
					'etheta'    : r'$E_\theta$ [mV/m]',
					'efield'    : r'|E| [mV/m]',
					'joule'     : r'Joule heating [mW/m$^2$]',
					'jped'      : r'Pedersen current [$\mu$A/m]',
					'magpert'   : r'Magnetic perturbation [nT]',
					'Menergy'    : r'Mono Energy [keV]',
					'Mflux'      : r'Mono Flux [1/cm$^2$s]',
					'Meflux'     : r'Mono Energy flux [erg/cm$^2$s]',
					'Denergy'    : r'Diffuse Energy [keV]',
					'Dflux'      : r'Diffuse Flux [1/cm$^2$s]',
					'Deflux'     : r'Diffuse Energy flux [erg/cm$^2$s]',
					'Penergy'    : r'Diffuse Proton Energy [keV]',
					'Pflux'      : r'Diffuse Proton Flux [1/cm$^2$s]',
					'Peflux'     : r'Diffuse Proton Energy flux [erg/cm$^2$s]',
					'npsp'      : r'Plasmaspheric density [1/cc]',
					'Benergy'    : r'BBE Energy [keV]',
					'Bflux'      : r'BBE Flux [1/cm$^2$s]',
					'Beflux'     : r'BBE Energy flux [erg/cm$^2$s]',
					'Cenergy'    : r'CUSP Energy [keV]',
					'Cflux'      : r'CUSP Flux [1/cm$^2$s]',
					'Ceflux'     : r'CUSP Energy flux [erg/cm$^2$s]',
					'Cusp'       : r'CUSP region',
					'Spar'       : r'Parallel Poynting flux [mW/m$^2$]'
					}
		cblabels.update(addlabels)  # a way to add cb labels directly through function arguments (e.g., for new variables)

		# Variables without a label above (e.g. any other dataset in the file)
		# get their label/colormap/limits/format from plot_style
		known = varname in cblabels
		if not known:
			cblabels[varname], cmap_auto, lower_auto, upper_auto, format_auto = self.plot_style(varname)

		# if limits are given use them, if not use the variables min/max values
		if not known:
			lower, upper = lower_auto, upper_auto
		elif ('min' in self.variables[varname]):
			lower = self.variables[varname]['min']
		else:
			lower = self.variables[varname]['data'].min()

		if not known:
			pass
		elif ('max' in self.variables[varname]):
			upper = self.variables[varname]['max']
		else:
			upper = self.variables[varname]['data'].max()

		# define number format string for min/max labels
		if varname not in ['flux','Dflux','Mflux','Pflux','Bflux','Cflux']:
			if varname == 'jped':
				format_str = '%.2f'
			else:
				format_str = '%.1f'
		else:
			format_str = '%.1e'
		if not known:
			format_str = format_auto

		if varname in ['potential', 'current', 'Spar'] :
			cmap=facCM
		elif varname in ['flux','energy','eflux','joule',
				   'Mflux','Menergy','Meflux',
				   'Dflux','Denergy','Deflux',
				   'Pflux','Penergy','Peflux',
				   'Bflux','Benergy','Beflux',
				   'Cflux','Cenergy','Ceflux']:
			if not doMNDF:
				cmap=flxCM
			else:
				cmap=eflxCM
			latlblclr = 'white'
		elif (varname == 'velocity'): 
			cmap=cm.YlOrRd
		elif (varname == 'efield'): 
			cmap=None #cm.RdBu_r#None # cm.hsv
		elif (varname == 'magpert'): 
			cmap = cm.YlOrRd
		elif (varname == 'beta'): 
			cmap=cm.inferno
		elif (varname in ['gtype', 'Cusp']): 
			cmap=cm.magma_r
		elif (varname == 'deltae'): 
			cmap=cm.viridis
		else:
			cmap=None if known else cmap_auto # default is used
		
		if varname in ['eflux','Meflux','Deflux','Peflux','Beflux','Ceflux']:
			ri=6500.e3
			areaMixGrid = self.calcFaceAreas(x,y)*ri*ri
			hp = areaMixGrid*self.variables[varname]['data'][:,:]/(1.6e-9)
			power = hp.sum()*1.6e-21
		if (varname == 'current'):
			ri=6500.e3
			areaMixGrid = self.calcFaceAreas(x,y)*ri*ri
			fac = self.variables[varname]['data'][:,:]
			dfac = areaMixGrid[fac>0.]*fac[fac>0.]/1.0e12
			pfac = dfac.sum()

		# DEFINE GRID LINES AND LABELS
		if (doInset):
			circle_list = [15,30,45]
			lbls = ["","",str(45)+u'\xb0']
			hour_labels = ["","","",""]
			LW = 0.25
			latlblclr = 'silver'
			tOff = 0.0
		else:
			circle_list = [10,20,30,40]
		# convert to string and add degree symbol
			lbls = [str(elem)+u'\xb0' for elem in circle_list] 
			hour_labels = ['06','12','18','00']
			LW = 1.0
			latlblclr = 'black'
			tOff = np.pi/2.
		circles = np.sin(np.array(circle_list)*np.pi/180.)


#		variable = self.variables[varname]['data']

		fig = plt.gcf()
		
		# Now plotting
		if gs != None:
			ax=fig.add_subplot(gs,polar=True)
		else:
			ax=fig.add_subplot(polar=True) 

#		p=ax.pcolormesh(theta+tOff,r,variable,cmap=cmap,vmin=lower,vmax=upper)

		if not doMNDF:
			# traditional colorbar limits and maps
			variable = self.variables[varname]['data']
			p=ax.pcolormesh(theta+tOff,r,variable,cmap=cmap,vmin=lower,vmax=upper)
		else:
			# for mono/diffuse, use different colorbar limits and maps
			efxAmax = 10 # limit in the Mono-diffuse asymmetric colorbar.
			numAmax = 1e9
			engAmax = 20
			idiff = self['amtype']<=2
			if varname in ['eflux','Meflux','Deflux','thmeflux','Peflux','Beflux','Ceflux']:
				variable = self.variables[varname]['data'].copy()
				variable[idiff] = -abs(variable[idiff])
				# use linear scale if below 0.1 mW/m^2
				# set color bar limit at efxAmax mW/m^2
				vQ = kv.genNorm(efxAmax,doSymLog=False,linP=0.01*efxAmax)
				p=ax.pcolormesh(theta+tOff,r,variable,cmap=cmap,norm=vQ)
			elif varname in ['flux','Mflux','Dflux','thmflux','Pflux','Bflux','Cflux']:
				variable = self.variables[varname]['data'].copy()
				variable[idiff] = -abs(variable[idiff])
				# use linear scale if below 1e7 #/cm^2/s
				# set color bar limit at numAmax #/cm^2/s
				vQ = kv.genNorm(numAmax,doSymLog=False,linP=0.01*numAmax)
				p=ax.pcolormesh(theta+tOff,r,variable,cmap=cmap,norm=vQ)
			elif varname in ['energy','Menergy','Denergy','thmenergy','Penergy','Benergy','Cenergy']:
				variable = self.variables[varname]['data'].copy()
				variable[idiff] = -abs(variable[idiff])
				# use linear scale if below 0.1 keV
				# set color bar limit at engAmax keV
				vQ = kv.genNorm(engAmax,doSymLog=False,linP=0.01*engAmax)
				p=ax.pcolormesh(theta+tOff,r,variable,cmap=cmap,norm=vQ)

		if (not doInset):
			if (doCB):
				if (doCBVert):
					cb=plt.colorbar(p,ax=ax,pad=0.1,shrink=0.85,orientation="vertical")
				else:
					cb=plt.colorbar(p,ax=ax,pad=0.1,shrink=0.85,orientation="horizontal")
				cb.set_label(cblabels[varname])

				if doMNDF:
					if varname in ['flux','Mflux','Dflux','Pflux','Bflux','Cflux']:
						cticks = cb.get_ticks()
						cticklab = [str('{:6.1e}'.format(abs(tick))) for tick in cticks]
						cb.set_ticklabels(cticklab)
					if varname in ['eflux','Meflux','Deflux','energy','Menergy','Denergy','Peflux','Beflux','Ceflux','Benergy','Cenergy']:
						cticks = cb.get_ticks()
						cticklab = [str('{:.1f}'.format(abs(tick))) for tick in cticks]
						cb.set_ticklabels(cticklab)
				if varname in ['gtype']:
					cb.set_ticks([0,1])
					cb.set_ticklabels(['MHD','IMAG'])
				if varname in ['Cusp']:
					cb.set_ticks([0,1])
					cb.set_ticklabels(['Empty','Cusp'])
			
		lines, labels = plt.thetagrids((0.,90.,180.,270.),hour_labels)
		lines, labels = plt.rgrids(circles,lbls,fontsize=8,color=latlblclr)
		# if (doInset):
		# 	lines, labels = plt.rgrids(circles,lbls,fontsize=8,color=latlblclr)

		ax.grid(True,linewidth=LW)
		# ax.axis([0,2*np.pi,0,r.max()],'tight')
		ax.axis([0,2*np.pi,0,r.max()])
		if (not doInset):
			if doMNDF and varname in ['eflux','Meflux','Deflux','flux','Mflux','Dflux','energy','Menergy','Denergy','Peflux','Beflux','Ceflux','Benergy','Cenergy','Pflux','Bflux','Cflux']:
				mono=variable.copy()
				diff=variable.copy()
				mono[ idiff]=0.0
				diff[~idiff]=0.0
#				print('mono min/max:',mono.min(),mono.max())
#				print('diff min/max:',diff.min(),diff.max())
				ax.text(-77.*np.pi/180.,1.1*r.max(),('Diff max: '+format_str) % (-diff.min()))
				ax.text( 75.*np.pi/180.,1.1*r.max(),('Mono max: '+format_str) % ( mono.max()))
			else:
				ax.text(-75.*np.pi/180.,1.2*r.max(),('min: '+format_str+'\nmax: ' +format_str) % (variable.min() ,variable.max()))

			if varname in ['eflux','Meflux','Deflux','Peflux','Beflux','Ceflux']:
				ax.text(75.*np.pi/180.,1.3*r.max(),('GW: '+format_str) % power)
			if (varname == 'current'):
				ax.text(-(73.+45.)*np.pi/180.,1.3*r.max(),('MA: '+format_str) % pfac)
		ax.grid(True)

		if varname=='current': 
			potential_overplot(doInset)
		if doGTYPE and varname=='eflux': 
			cl_con = 'purple'
			boundary_overplot('gtype',[0.5],cl_con,doInset)
		if nPP>0.0 and varname=='eflux':
			cl_con = 'red'
			boundary_overplot('npsp',[nPP],cl_con,doInset)

		return ax
	# mpl.rcParams['contour.negative_linestyle'] = 'solid'
	# if (varname == 'efield' or varname == 'velocity' or varname =='joule'): 
	#     contour(theta+pi/2.,r,variables['potential']['data'][:,2:-1],21,colors='black')
#                                      arange(variables['potential']['min'],variables['potential']['max'],21.),colors='purple')

	# FIXME: MAKE WORK FOR SOUTH (I THINK IT DOES BUT MAKE SURE)
	def efield(self, returnDeltas=False, ri=Ri*1e3):
		"""
		Calculate the electric field at each point in the grid.

		Args:
			returnDeltas (bool, optional): Whether to return the differences in theta and phi along with the electric field.
			ri (float, optional): The value of Ri multiplied by 1e3.

		Returns:
			tuple: A tuple containing the electric field components (-etheta, -ephi) in V/m.
				   If `returnDeltas` is True, it also includes the differences in theta and phi (dtheta, dphi).

		Raises:
			RuntimeError: If the variables have not been initialized for the specific hemisphere.

		Note:
			This method assumes that the variables have been initialized for the specific hemisphere
			by calling the `init_var` method prior to calculating the electric field.
		"""
		if not self.Initialized:
			raise RuntimeError("Variables should be initialized for the specific hemisphere (call init_vars) prior to efield calculation.")

		Psi = self['potential']  # note, these are numbers of cells. self.ion['X'].shape = Nr+1,Nt+1
		Nt,Np = Psi.shape

		# Aliases to keep things short
		x = self.ion['X']
		y = self.ion['Y']

		# note the change in naming convention from above
		# i.e., theta is now the polar angle
		# and phi is the azimuthal (what was theta)
		# TODO: make consistent throughout
		theta = np.arcsin(self.ion['R'])
		phi   = self.ion['THETA']

		# interpolate Psi to corners
		Psi_c = np.zeros(x.shape)
		Psi_c[1:-1,1:-1] = 0.25*(Psi[1:,1:]+Psi[:-1,1:]+Psi[1:,:-1]+Psi[:-1,:-1])

		# fix up periodic
		Psi_c[1:-1,0]  = 0.25*(Psi[1:,0]+Psi[:-1,0]+Psi[1:,-1]+Psi[:-1,-1])
		Psi_c[1:-1,-1] = Psi_c[1:-1,0]

		# fix up pole
		Psi_pole = Psi[0,:].mean()
		Psi_c[0,1:-1] = 0.25*(2.*Psi_pole + Psi[0,:-1]+Psi[0,1:])
		Psi_c[0,0]    = 0.25*(2.*Psi_pole + Psi[0,-1]+Psi[0,0])		
		Psi_c[0,-1]   = 0.25*(2.*Psi_pole + Psi[0,-1]+Psi[0,0])				

		# fix up low lat boundary
		# extrapolate linearly just like we did for the coordinates
		# (see genOutGrid in src/remix/mixio.F90)
		# note, neglecting the possibly non-uniform spacing (don't care)
		Psi_c[-1,:] = 2*Psi_c[-2,:]-Psi_c[-3,:]

		# now, do the differencing
		# for each cell corner on the original grid, I have the coordinates and Psi_c
		# need to find the gradient at cell center
		# the result is the same size as Psi

		# first etheta
		tmp    = 0.5*(Psi_c[:,1:]+Psi_c[:,:-1])  # move to edge center
		dPsi   = tmp[1:,:]-tmp[:-1,:]
		tmp    = 0.5*(theta[:,1:]+theta[:,:-1])
		dtheta = tmp[1:,:]-tmp[:-1,:]
		etheta = dPsi/dtheta/ri  # this is in V/m

		# now ephi
		tmp    = 0.5*(Psi_c[1:,:]+Psi_c[:-1,:])  # move to edge center
		dPsi   = tmp[:,1:]-tmp[:,:-1]
		tmp    = 0.5*(phi[1:,:]+phi[:-1,:])
		dphi   = tmp[:,1:]-tmp[:,:-1]
		tc = 0.25*(theta[:-1,:-1]+theta[1:,:-1]+theta[:-1,1:]+theta[1:,1:]) # need this additionally 
		ephi = dPsi/dphi/np.sin(tc)/ri  # this is in V/m

		if returnDeltas:
			return (-etheta,-ephi,dtheta,dphi)  # E = -grad Psi
		else:	
			return (-etheta,-ephi)  # E = -grad Psi			

	# note, here we're taking the Cartesian average for cell centers
	# this is less accurate than the angular averages that are used in efield above
	# furthermore, I'm lazily mixing this with dtheta,dphi that came from efield in hCurrents
	# TODO: this should be fixed by pulling out the cell-centered tc,pc, and dtheta,dphi
	# from the efield calculation and using throughout.
	# note, however, that the staggered grid for storage is currently created in the remix Fortran code
	# by Cartesian averaging, so if we go to angular in this python postprocessing code, 
	# we should probably start with going angular in the Fortran code.
	def cartesianCellCenters(self):
		"""
		Calculate the Cartesian cell centers.

		This method calculates the Cartesian cell centers based on the given ion coordinates.
		It performs the following steps:
		1. Alias the ion coordinates for convenience.
		2. Calculate the x and y coordinates of the cell centers using the average of neighboring ion coordinates.
		3. Convert the Cartesian coordinates to spherical coordinates (r, phi).
		4. Calculate the theta angle using the inverse sine of r.
		5. Return the Cartesian cell centers (xc, yc), theta, and phi.

		Returns:
			tuple: A tuple containing the Cartesian cell centers (xc, yc), theta, and phi.
		"""
		# Aliases to keep things short
		x = self.ion['X']
		y = self.ion['Y']

		xc = 0.25*(x[:-1,:-1]+x[1:,:-1]+x[:-1,1:]+x[1:,1:])
		yc = 0.25*(y[:-1,:-1]+y[1:,:-1]+y[:-1,1:]+y[1:,1:])        

		r,phi = self.get_spherical(xc,yc)

		theta = np.arcsin(r)

		return(xc,yc,theta,phi)
		
	# FIXME: MAKE WORK FOR SOUTH
	# TODO: write a separate geom function to define cell-centered coords, deltas, and even cosDipAngle (see comment above cartesianCellCenters)
	# right now, it's just ugly below where I take dtheta,phi from efield
	# and the coordinates separately from cartesianCellCenters.
	# it was a lazy solution
	def hCurrents(self):
			"""
			Calculate the horizontal currents.

			Returns:
				tuple: A tuple containing the following elements:
					- xc (ndarray): x-coordinates of the cell centers.
					- yc (ndarray): y-coordinates of the cell centers.
					- theta (ndarray): Theta values of the cell centers.
					- phi (ndarray): Phi values of the cell centers.
					- dtheta (float): Delta theta value.
					- dphi (float): Delta phi value.
					- Jh_theta (ndarray): Horizontal current in the theta direction.
					- Jh_phi (ndarray): Horizontal current in the phi direction.
					- Jp_theta (ndarray): Horizontal current in the theta direction.
					- Jp_phi (ndarray): Horizontal current in the phi direction.
					- cosDipAngle (ndarray): Cosine of the dip angle.
			"""
			etheta,ephi,dtheta,dphi = self.efield(returnDeltas=True)
			SigmaH = self['sigmah']
			SigmaP = self['sigmap']		

			xc,yc,theta,phi = self.cartesianCellCenters()

			cosDipAngle = -2.*np.cos(theta)/np.sqrt(1.+3.*np.cos(theta)**2)
			Jh_theta = -SigmaH*ephi/cosDipAngle
			Jh_phi   =  SigmaH*etheta/cosDipAngle
			Jp_theta =  SigmaP*etheta/cosDipAngle**2
			Jp_phi   =  SigmaP*ephi


			# current above is in SI units [A/m]
			# i.e., height-integrated current density
			return(xc,yc,theta,phi,dtheta,dphi,Jh_theta,Jh_phi,Jp_theta,Jp_phi,cosDipAngle)

	# Main function to compute magnetic perturbations using the Biot-Savart integration
	# This includes Hall, Pedersen and FAC with the option to do Hall only
	# Rin = Inner boundary of MHD grid [Re]
	# See Slava's paper notes
	def dB(self, xyz, hallOnly=True, Rin=2.0, rsegments=10, maxChunkBytes=256*1024**2):
		"""
		Compute the magnetic field (B-field) at given points.

		The currents are always taken from the northern hemisphere (see the
		ASSUME NORTH / FIXME notes in the code). The hemisphere selected by
		the caller's last init_vars call is restored on return, so
		self.variables is left as it was.

		Args:
			xyz (numpy.ndarray): Array of points where to compute the B-field. The shape should be (N, 3), where N is the number of points and each point is represented by (x, y, z) coordinates in units of Ri.
			hallOnly (bool): Flag indicating whether to consider only the Hall current or both Hall and Pedersen currents. Default is True.
			Rin (float): Inner radius of the flux tube in units of Ri. Default is 2.0.
			rsegments (int): Number of segments to divide the flux tube into. Default is 10.
			maxChunkBytes (int): Approximate memory budget for the temporary arrays. Destination points are processed in chunks sized to stay within it. Default is 256 MB.

		Returns:
			dBr (numpy.ndarray): Array of radial component of the B-field at each point.
			dBtheta (numpy.ndarray): Array of theta component of the B-field at each point.
			dBphi (numpy.ndarray): Array of phi component of the B-field at each point.
		"""
		# xyz = array of points where to compute dB
		# xyz.shape should be (N,3), where N is the number of points
		# xyz = (x,y,z) in units of Ri

		if len(xyz.shape)!=2 or xyz.shape[1]!=3:
			raise ValueError("dB input assumes the array of points of (N,3) size.")

		prevHemisphere, prevSliced = self._hemisphere, self._sliced
		try:
			self.init_vars('NORTH', sliced='pot')
			x,y,theta,phi,dtheta,dphi,jht,jhp,jpt,jpp,cosDipAngle = self.hCurrents()
			# FIXME: don't fix sign for south
			jpara = -self['current'] # note, the sign was inverted by the reader for north, put it back to recover true FAC 
		finally:
			if prevHemisphere is not None:
				self.init_vars(prevHemisphere, sliced=prevSliced)
		z =  np.sqrt(1.-x**2-y**2)  # ASSUME NORTH
#		z = -np.sqrt(1.-x**2-y**2)	# ASSUME SOUTH

		# fake dimensions for numpy broadcasting
		xSource = x[:,:,np.newaxis]		
		ySource = y[:,:,np.newaxis]		
		zSource = z[:,:,np.newaxis]						

		tSource = theta[:,:,np.newaxis]
		pSource = phi[:,:,np.newaxis]
		dtSource = dtheta[:,:,np.newaxis]
		dpSource = dphi[:,:,np.newaxis]		

		# Hall
		jhTheta = jht[:,:,np.newaxis]
		jhPhi   = jhp[:,:,np.newaxis]
		# Pedersen
		jpTheta = jpt[:,:,np.newaxis]
		jpPhi   = jpp[:,:,np.newaxis]

		if not hallOnly:
			jTheta = jpTheta + jhTheta
			jPhi   = jpPhi   + jhPhi
		else:
			jTheta = jhTheta
			jPhi   = jhPhi

		# convert to Cartesian for the Biot-Savart summation
		# otherwise, spherical coordinates get mixed up betwen the source and destination grids
		# theta_unit and phi_unit vectors rotate from point to point and are different on the two grids
		jx = jTheta*np.cos(tSource)*np.cos(pSource) - jPhi*np.sin(pSource)
		jy = jTheta*np.cos(tSource)*np.sin(pSource) + jPhi*np.cos(pSource)
		jz =-jTheta*np.sin(tSource)

		# note the multiplication by sin(tSource)*dtSource*dpSource -- area of the surface element
		dA = np.sin(tSource)*dtSource*dpSource

		if not hallOnly:
			jpara = jpara[:,:,np.newaxis]
			cosd  = abs(cosDipAngle[:,:,np.newaxis])  # note, only need abs value of cosd regardless of hemisphere

		# The source-destination arrays below are (ntheta,nphi,npoints), and
		# BSFluxTubeInt's are (rsegments,ntheta,nphi,npoints): a full 90x720
		# destination grid would need ~30GB. Process the destination points in
		# chunks that keep the temporaries within maxChunkBytes (measured peak:
		# ~7 (ntheta,nphi) float64 arrays per point for the Hall/Pedersen sum,
		# ~75 more with the flux-tube integral at rsegments=10).
		bytesPerPoint = 8*x.size*(8 if hallOnly else 8 + 8*rsegments)
		nChunk = max(1, int(maxChunkBytes // bytesPerPoint))
		N = xyz.shape[0]
		dBx = np.zeros(N)
		dBy = np.zeros(N)
		dBz = np.zeros(N)
		for i0 in range(0, N, nChunk):
			sl = slice(i0, i0 + nChunk)
			xyzChunk = xyz[sl]

			# x,y,z are size (ntheta,nphi)
			# make array of destination points
			# add fake dimension for numpy broadcasting
			xD = xyzChunk[np.newaxis,np.newaxis,:,0]
			yD = xyzChunk[np.newaxis,np.newaxis,:,1]
			zD = xyzChunk[np.newaxis,np.newaxis,:,2]

			# vector between destination and source
			Rx = xD - xSource
			Ry = yD - ySource
			Rz = zD - zSource
			R  = np.sqrt(Rx**2+Ry**2+Rz**2)

			# vector product with the current
			#
			# note on normalization
			# Efield is computed in V/m, sigma is also in SI units
			# Current coming out of hCurrents() should be in SI units [A/m] (height integrated).
			# The Biot-Savart law is mu0/4pi*Int( j x r' dV/|r'|^3 ) = 
			# mu0/4pi Int( j x r'hat r^2 dr sin(theta) dtheta dphi /|r'|^2) = 
			# mu0/4pi Int( (j dr) x r'hat (r/Ri)^2 sin(theta) dtheta dphi /(|r'|/Ri)^2)
			# where we have combined j and dr (= j dr) which is what is coming out of hCurrents in SI units
			# and normalized everything else to Ri, which it already is in the code below
			# in other words the fields below should be in [T]		
			dBx[sl] = mu0o4pi*np.sum( (jy*Rz - jz*Ry)*dA/R**3,axis=(0,1))
			dBy[sl] = mu0o4pi*np.sum( (jz*Rx - jx*Rz)*dA/R**3,axis=(0,1))
			dBz[sl] = mu0o4pi*np.sum( (jx*Ry - jy*Rx)*dA/R**3,axis=(0,1))

			if not hallOnly:
				intx,inty,intz = self.BSFluxTubeInt(xyzChunk,Rinner=Rin*Re/Ri,rsegments=rsegments)

				# note on normalization
				# jpara is in microA/m^2 -- convert to A (1.e-6)
				# further, after all is said and done and all distance-like variables are accounted for
				# the answer below should be multiplied by Ri in m (6.5e6)
				# factors of 1.e6 cancel out and we only have Ri
				dBx[sl] += Ri*mu0o4pi*np.sum(jpara*dA*cosd*intx,axis=(0,1))
				dBy[sl] += Ri*mu0o4pi*np.sum(jpara*dA*cosd*inty,axis=(0,1))
				dBz[sl] += Ri*mu0o4pi*np.sum(jpara*dA*cosd*intz,axis=(0,1))

		xDest = xyz[np.newaxis,np.newaxis,:,0]
		yDest = xyz[np.newaxis,np.newaxis,:,1]
		zDest = xyz[np.newaxis,np.newaxis,:,2]

		# finally, convert to spherical *at the destination*
		# note, this is ugly because we specified the spherical grid before passing to this function (in calcdB.py)
		# FIXME: think about how to make it less ugly
		rDest = np.sqrt(xDest**2+yDest**2+zDest**2)
		tDest = np.arccos(zDest/rDest)
		pDest = np.arctan2(yDest,xDest)

		dBr     = dBx*np.sin(tDest)*np.cos(pDest) + dBy*np.sin(tDest)*np.sin(pDest) + dBz*np.cos(tDest)
		dBtheta = dBx*np.cos(tDest)*np.cos(pDest) + dBy*np.cos(tDest)*np.sin(pDest) - dBz*np.sin(tDest)	
		dBphi   =-dBx*np.sin(pDest) + dBy*np.cos(pDest)
		return(dBr,dBtheta,dBphi)

	# FIXME: Make work for SOUTH
	def BSFluxTubeInt(self,xyz,Rinner,rsegments = 10):
		r"""
		Compute flux-tube Biot-Savart integral \int dl bhat x r'/|r'|^3

		Args:
			xyz (numpy.ndarray): array of points where to compute dB  (same as above in dB). xyz.shape should be (N,3), where N is the number of points. xyz = (x,y,z) in units of Ri
			Rinner (float): The radius of the inner boundary of the MHD domain expressed in Ri

		Returns:
			intx (float): x component of the flux tube integral
			inty (float): y component of the flux tube integral
			intz (float): z component of the flux tube integral		
		"""
		

		if len(xyz.shape)!=2 or xyz.shape[1]!=3:
			raise ValueError("dB input assumes the array of points of (N,3) size.")

		xc,yc,theta,phi = self.cartesianCellCenters()

		# radii of centers of segments of the flux tube
		Rs = np.linspace(1.,Rinner,rsegments+1)
		Rcenters = 0.5*(Rs[:-1]+Rs[1:])
		dR = Rs[1:]-Rs[:-1]

		# add fake dims to conform to theta & phi size
		Rcenters = Rcenters[:,np.newaxis,np.newaxis]
		dR = dR[:,np.newaxis,np.newaxis]		

		# theta on the field line (m for magnetosphere)
		# note, since theta is in [0,45] deg range or so,
		# Rcenters is in the range [1,2] or so, and
		# arsin is in the range [-pi/2,pi/2]
		# the result below is >0, i.e., we only take the part of the field line
		# that lies in the same hemisphere as the ionospheric footpoint
		# A footpoint's dipole field line peaks at L = 1/sin^2(theta); segments
		# with Rcenters > L do not exist (arcsin argument > 1 -> NaN, which
		# would poison every sum below), so they are dropped from the integral.
		sinm = np.sqrt(Rcenters)*np.sin(theta)
		onLine = sinm < 1.
		thetam = np.arcsin(np.where(onLine, sinm, 0.))

		# note order: R, theta, phi
		x = Rcenters*np.sin(thetam)*np.cos(phi)
		y = Rcenters*np.sin(thetam)*np.sin(phi)
		z = np.sqrt(Rcenters**2-x**2-y**2)

		# distance along flux tube for given dR
#		dl = dR*np.sqrt(1.+Rcenters*np.sin(theta)**2/4./(1.-Rcenters*np.sin(theta)**2))
		dl = np.where(onLine, dR*np.sqrt(1.+3.*np.cos(thetam)**2)/2./np.cos(thetam), 0.)

		# unit vector in B-direction (e.g., Baumjohann Eq. 3.1 -- note their use of latitude vs colatitude)
#		br = -2.*np.sqrt(1-Rcenters*np.sin(theta)**2)/np.sqrt(4.-3.*Rcenters*np.sin(theta)**2)
#		bt = -np.sqrt(Rcenters)*np.sin(theta)/np.sqrt(4.-3.*Rcenters*np.sin(theta)**2)
		br = -2.*np.cos(thetam)/np.sqrt(np.sin(thetam)**2+4.*np.cos(thetam)**2)
		bt = -np.sin(thetam)/np.sqrt(np.sin(thetam)**2+4.*np.cos(thetam)**2)

		# now the same in cartesian
		bx = br*np.sin(thetam)*np.cos(phi) + bt*np.cos(thetam)*np.cos(phi)
		by = br*np.sin(thetam)*np.sin(phi) + bt*np.cos(thetam)*np.sin(phi)
		bz = br*np.cos(thetam) - bt*np.sin(thetam)

		# fake dimensions for numpy broadcasting
		# remember dimenstions: R,t,p along field line + adding the destination point number
		xSource = x[:,:,:,np.newaxis]
		ySource = y[:,:,:,np.newaxis]
		zSource = z[:,:,:,np.newaxis]

		bx = bx[:,:,:,np.newaxis]
		by = by[:,:,:,np.newaxis]
		bz = bz[:,:,:,np.newaxis]
		dl = dl[:,:,:,np.newaxis]

		xDest = xyz[np.newaxis,np.newaxis,np.newaxis,:,0]
		yDest = xyz[np.newaxis,np.newaxis,np.newaxis,:,1]
		zDest = xyz[np.newaxis,np.newaxis,np.newaxis,:,2]				

		# vector between destination and source
		Rx = xDest - xSource
		Ry = yDest - ySource
		Rz = zDest - zSource
		R  = np.sqrt(Rx**2+Ry**2+Rz**2)

		# vector product with the current
		intx = np.sum( dl*(by*Rz - bz*Ry)/R**3,axis=0)
		inty = np.sum( dl*(bz*Rx - bx*Rz)/R**3,axis=0)
		intz = np.sum( dl*(bx*Ry - by*Rx)/R**3,axis=0)

		return(intx,inty,intz)
