"""
Shared helpers for the ionosphere "component" readers (kaipy.remix.dk,
kaipy.remix.volt) that read the newer, split-apart Voltron output files.

Unlike the legacy combined REMIX file (kaipy.remix.remix), where the northern
and southern hemispheres were stored as two separate, pre-split 2D arrays
(with the southern arrays being mirrored copies of a northern-style grid),
the newer DK/Volt output files store a single global grid/field spanning
both hemispheres, stacked along whichever grid axis follows colatitude
(theta). These helpers split that global grid into a single hemisphere,
using the same "pole first, ascending toward the equator" convention that
kaipy.remix.remix.LazyIonData/remix already use, so that plotting code
written against one hemisphere's worth of data can be shared between the
old and new readers.
"""

import warnings

import numpy as np
import matplotlib.pyplot as plt


def _center_to_edge_grid(arr):
	"""Estimate cell-corner grid (M+1,N+1) from center grid (M,N)."""
	arr_pad = np.pad(arr, ((1, 1), (1, 1)), mode='edge')
	return 0.25 * (
		arr_pad[:-1, :-1] + arr_pad[1:, :-1] +
		arr_pad[:-1, 1:] + arr_pad[1:, 1:]
	)


def polar_mesh_edges(r, theta, tOff=np.pi / 2.):
	"""Build explicit polar pcolormesh edge grids from center grids."""
	theta_u = np.unwrap(np.unwrap(theta + tOff, axis=0), axis=1)
	theta_e = _center_to_edge_grid(theta_u)
	r_e = np.clip(_center_to_edge_grid(r), 0.0, None)
	return r_e, theta_e


def _grid_to_spherical(x, y):
	"""
	Convert Cartesian ionosphere grid coordinates (x, y) to spherical
	coordinates (r, theta).

	This is shared by kaipy.remix.remix (get_spherical/LazyIonData) and the
	newer kaipy.remix.dk/kaipy.remix.volt readers so that all code paths
	compute R/THETA identically.

	Parameters:
		x (ndarray): Array of x-coordinates.
		y (ndarray): Array of y-coordinates.

	Returns:
		r (ndarray): Array of radial distances.
		theta (ndarray): Array of azimuthal angles in radians.
	"""
	# note, because of how the grid is set up in the h5 file,
	# the code below produces the first theta that's just shy of 2pi.
	# this is because the original grid is staggered at half-cells from data.
	# empirically, this is OK for pcolormesh plots under remix.plot.
	# but I still fix it manually.
	theta = np.arctan2(y, x)
	theta[theta < 0] = theta[theta < 0] + 2 * np.pi
	theta[:, 0] -= 2 * np.pi  # fixing the first theta point to just below 0
	r = np.sqrt(x ** 2 + y ** 2)

	return r, theta


def split_hemisphere(arr, hemisphere, theta_axis):
	"""
	Slice a global (both-hemisphere) grid/field array down to one hemisphere.

	The array is assumed to span colatitude (theta) from 0 (north pole) to
	pi (south pole) along `theta_axis`, split evenly at the midpoint of that
	axis. With an even length (e.g. the DK grid), the two halves need not
	meet at an exactly shared point; each hemisphere owns its own
	near-equator boundary element, same as the legacy per-hemisphere REMIX
	files. With an odd length (e.g. the Volt grid), the middle element lies
	on the equator itself and is included in both hemispheres, so they
	have the same size. The northern half is returned as-is
	(already ascending pole -> equator along `theta_axis`). The southern
	half is reversed along `theta_axis` so that it is also ordered pole
	(index 0) -> equator (index -1), matching the northern convention.

	Args:
		arr (ndarray): Global grid or field array.
		hemisphere (str): 'NORTH' or 'SOUTH' (case-insensitive).
		theta_axis (int): Axis of `arr` along which colatitude varies.

	Returns:
		ndarray: The requested hemisphere's slice of `arr`, ordered pole
			(index 0 along `theta_axis`) to equator (index -1).
	"""
	h = hemisphere.upper()
	n = arr.shape[theta_axis]
	half = n // 2

	north_idx = [slice(None)] * arr.ndim
	north_idx[theta_axis] = slice(0, n - half)  # includes the equator if n is odd

	south_idx = [slice(None)] * arr.ndim
	south_idx[theta_axis] = slice(half, n)

	if h == 'NORTH':
		return arr[tuple(north_idx)]
	elif h == 'SOUTH':
		return np.flip(arr[tuple(south_idx)], axis=theta_axis)
	else:
		raise ValueError("hemisphere must be 'NORTH' or 'SOUTH', got %r" % hemisphere)


def polar_efield(Psi, r, phi, theta_axis, phi_axis, ri, context=''):
	r"""
	Compute the electric field (E = -grad Psi) on a collocated polar grid
	(kaipy.remix.dk/kaipy.remix.volt's grid, where field values are defined
	at the same points as the grid coordinates), for a single hemisphere
	ordered pole (index 0 along `theta_axis`) to equator, matching
	split_hemisphere's convention.

	At the pole, every grid point along `phi_axis` maps to the same
	physical location (the grid's X, Y both vanish there), so the azimuthal
	angle `phi` computed there by arctan2 is undefined (and generally comes
	out non-monotonic / repeated), which would otherwise make a plain
	finite-difference dPsi/dphi both noisy (divide-by-zero) and wrong
	(differencing through a degenerate coordinate) right at the pole. Some
	grids repeat the pole across more than one leading ring (all at
	colatitude ~0 -- the same idea as close_phi_loop's azimuthal duplicate,
	but along the colatitude axis), so this is not assumed to be exactly
	one ring: however many leading rings (starting at index 0) are all at
	the same colatitude are treated together as "the pole".

	This mirrors the pole fix-up in kaipy.remix.remix.remix.efield's
	corner-grid version: the poleward radial derivative uses the pole
	ring's mean potential (single-valued, as it physically must be at a
	point), differenced against the first ring that is actually away from
	the pole; the azimuthal component -- which has no preferred direction
	at the pole -- is set to zero there, rather than differencing through
	the degenerate coordinate.

	Args:
		Psi (ndarray): Potential, same shape as `r`/`phi`.
		r (ndarray): Normalized radius (sin of colatitude).
		phi (ndarray): Azimuthal angle in radians.
		theta_axis (int): Axis along which colatitude increases from the
			pole (index 0) to the equator.
		phi_axis (int): Axis along which the azimuthal angle varies.
		ri (float): Ionosphere radius in meters.
		context (str): Optional text (e.g. "dk Step#12 NORTH") included in
			the degenerate-grid warning below, to help identify which
			Step/hemisphere triggered it.

	Returns:
		(etheta, ephi): E-field components, same shape as `Psi`.
	"""
	theta_colat = np.arcsin(np.clip(r, -1., 1.))
	# phi jumps by ~2pi at the periodic seam (_grid_to_spherical shifts the
	# first column to just below 0, and close_phi_loop's appended column
	# repeats it); unwrap so the differences there are one grid spacing,
	# not ~2pi, which would otherwise suppress ephi along the seam.
	phi_u = np.unwrap(phi, axis=phi_axis)

	with np.errstate(divide='ignore', invalid='ignore'):
		dPsi_dtheta = np.gradient(Psi, axis=theta_axis) / np.gradient(theta_colat, axis=theta_axis)
		dPsi_dphi = np.gradient(Psi, axis=phi_axis) / np.gradient(phi_u, axis=phi_axis)

	def _ring(idx):
		"""Index at a fixed position along theta_axis (all of phi_axis)."""
		sl = [slice(None)] * Psi.ndim
		sl[theta_axis] = idx
		return tuple(sl)

	def _column(idx):
		"""Index at a fixed position along phi_axis (all of theta_axis)."""
		sl = [slice(None)] * Psi.ndim
		sl[phi_axis] = idx
		return tuple(sl)

	n_theta = Psi.shape[theta_axis]
	pole_colat = theta_colat[_ring(0)]
	n_pole_rings = 1
	while n_pole_rings < n_theta and np.allclose(theta_colat[_ring(n_pole_rings)], pole_colat):
		n_pole_rings += 1
	if n_pole_rings >= n_theta:
		# Degenerate grid (every ring at the same colatitude -- e.g. a
		# placeholder/all-zero Step), OR theta_axis/phi_axis are swapped
		# relative to how this file's grid is actually laid out (in which
		# case "ring 0" is not really the pole and this comparison is
		# meaningless). There is no meaningful gradient to take either way;
		# return zero rather than raising, so one bad Step doesn't abort an
		# entire multi-step video render.
		#
		# within_ring_std (spread across phi_axis at one fixed theta_axis
		# index) should be ~0 for a true pole ring; within_column_std
		# (spread across theta_axis at one fixed phi_axis index) should be
		# large (comparable to the whole array's std) if theta_axis really
		# captures the pole-to-equator sweep. If that's reversed --
		# within_ring_std is large and within_column_std is small --
		# theta_axis/phi_axis are swapped for this file's actual layout.
		warnings.warn(
			"polar_efield%s: every ring is at the same colatitude (degenerate grid); "
			"returning zero E-field. r: min=%.6g max=%.6g mean=%.6g std=%.3g | "
			"colat: min=%.6g max=%.6g | shape=%s theta_axis=%d phi_axis=%d | "
			"within_ring_std(phi @ theta_axis=0)=%.3g within_column_std(theta @ phi_axis=0)=%.3g" % (
				(' [' + context + ']') if context else '',
				r.min(), r.max(), r.mean(), r.std(),
				theta_colat.min(), theta_colat.max(),
				Psi.shape, theta_axis, phi_axis,
				theta_colat[_ring(0)].std(), theta_colat[_column(0)].std(),
			),
			RuntimeWarning,
		)
		zeros = np.zeros_like(Psi, dtype=float)
		return zeros, zeros.copy()

	pole = _ring(slice(0, n_pole_rings))
	ref = _ring(n_pole_rings)

	psi_pole_mean = Psi[_ring(0)].mean()
	dtheta_ref = theta_colat[ref] - pole_colat
	dPsi_dtheta_ref = (Psi[ref] - psi_pole_mean) / dtheta_ref
	# Every degenerate leading ring represents the same physical point, so
	# they all get the same (broadcast) poleward derivative.
	dPsi_dtheta[pole] = np.broadcast_to(
		np.expand_dims(dPsi_dtheta_ref, axis=theta_axis), dPsi_dtheta[pole].shape
	)
	dPsi_dphi[pole] = 0.

	etheta = dPsi_dtheta / ri
	with np.errstate(divide='ignore', invalid='ignore'):
		ephi = dPsi_dphi / (ri * np.sin(theta_colat))
	ephi[pole] = 0.  # removes the pole's 0/0 (sin(colat)=0 there too)

	return (-etheta, -ephi)


def close_phi_loop(arr, axis):
	"""
	Append a copy of the first slice along `axis` to the end of `arr`.

	Some global grids (e.g. the DK output's azimuthal/phi axis) do not
	repeat their first grid point at the end to explicitly close the
	periodic loop. This appends that duplicate point so that pcolormesh
	(and contouring) don't leave a visible gap at the phi=0/phi=2*pi seam.

	Args:
		arr (ndarray): Array with a periodic axis that is not yet closed.
		axis (int): The periodic axis to close.

	Returns:
		ndarray: `arr` with the first slice along `axis` appended at the end.
	"""
	first = np.take(arr, [0], axis=axis)
	return np.concatenate([arr, first], axis=axis)


def contour_levels(vmin, vmax, step, max_levels=20):
	"""
	Generate contour levels spaced by a fixed `step`, symmetric about zero
	but offset by half a step so no level lands exactly on zero (a contour
	line drawn directly on a diverging colormap's zero-crossing reads as a
	stray/duplicate line rather than a meaningful contour) -- e.g. for
	step=10, levels fall at ..., -15, -5, 5, 15, ... instead of
	..., -10, 0, 10, ....

	Levels always extend far enough to cover max(abs(vmin), abs(vmax)),
	however large that is (e.g. an unusually strong storm's potential going
	well beyond the usual +/-100 kV) -- rather than stopping at a fixed
	preset range. To keep that from producing dozens of tightly-packed
	lines at extreme ranges, `step` is doubled (repeatedly, so it stays a
	round-ish number: 10 -> 20 -> 40 -> ...) until the resulting level
	count is at most `max_levels`.

	Args:
		vmin (float): Lower bound to cover (only its magnitude matters).
		vmax (float): Upper bound to cover (only its magnitude matters).
		step (float): Base spacing between contour levels.
		max_levels (int or None): Cap on the total number of levels;
			`step` is doubled as needed to stay within it. None disables
			the cap (always use `step` exactly, however many levels that
			implies).

	Returns:
		ndarray: Contour levels at +/-(0.5, 1.5, 2.5, ...)*step (or a
			doubled multiple of it), out to the smallest such level at or
			beyond max(abs(vmin), abs(vmax)).
	"""
	amax = max(abs(vmin), abs(vmax))
	n = int(np.ceil(amax / step - 0.5 - 1e-9))
	if max_levels is not None:
		while 2 * (n + 1) > max_levels:
			step *= 2
			n = int(np.ceil(amax / step - 0.5 - 1e-9))
	pos = step * (np.arange(n + 1) + 0.5)
	return np.concatenate([-pos[::-1], pos])

def plot_polar_field(ax, r, theta, data, vmin, vmax, cmap, cblabel,
					  contour_step=15.,
					  doCB=True, doCBVert=True, format_str='%.1f',
					  potential=None, potential_vmin=None, potential_vmax=None,
					  tOff=np.pi / 2., norm=None,
					  cbtick_abs=False, mono_diffuse_max=None, min_lat=45.,
					  r_edge=None, theta_edge=None, doInset=False):
	"""
	Draw one hemisphere's worth of a collocated (r, theta, data) field on a
	polar Axes, with the same visual conventions (grid circles, hour labels,
	colorbar, min/max annotation) as kaipy.remix.remix.remix.plot.

	Unlike kaipy.remix.remix.remix.plot, `r`, `theta` and `data` here are
	all assumed to be collocated (identical shape), since the DK/Volt output
	stores field values at the same grid points as the coordinate arrays,
	rather than at cell centers of a separate, larger corner grid.

	Args:
		ax (matplotlib.axes.Axes): Polar Axes to draw into.
		r (ndarray): Radial coordinate (sin of colatitude), pole (0) first.
		theta (ndarray): Azimuthal angle in radians, same shape as `r`.
		data (ndarray): Field values, same shape as `r`.
		vmin (float): Lower color/contour limit (ignored if `norm` is given).
		vmax (float): Upper color/contour limit (ignored if `norm` is given).
		cmap: Matplotlib colormap (or None for default).
		cblabel (str): Colorbar label.
		contour_step (float): Spacing (in the same units as `potential`,
			e.g. kV) between overplotted potential contour levels, via
			`contour_levels` -- symmetric about zero and skipping a level
			exactly at zero (which would otherwise draw a contour line
			directly on a diverging colormap's zero-crossing, reading as a
			stray line), doubled as needed if the potential is unusually
			large (e.g. a strong storm going well beyond the typical
			+/-100 kV) to avoid piling up dozens of tightly-packed lines.
		doCB (bool): Whether to draw a colorbar.
		doCBVert (bool): Whether the colorbar is vertical (else horizontal).
		format_str (str): Number format string for min/max annotation.
		potential (ndarray or None): If given, contours of this array
			(assumed collocated with `r`/`theta`) are overplotted, e.g. to
			show the potential pattern on top of a current density plot.
		potential_vmin, potential_vmax (float or None): The potential's own
			value range, used to generate its contour levels -- NOT the
			same as this call's `vmin`/`vmax`, which scale `data` (a
			different variable, e.g. current density) onto `cmap`. Defaults
			to `potential.min()`/`potential.max()` if not given.
		tOff (float): Azimuthal rotation offset (kept at pi/2, same as
			kaipy.remix.remix, so noon is at the top of the plot).
		norm (matplotlib.colors.Normalize or None): If given, used instead of
			`vmin`/`vmax` to scale `data` onto `cmap` (e.g. the asymmetric
			linear/log norm used for the mono/diffuse split colorbar).
		cbtick_abs (bool): If True, colorbar tick labels show the absolute
			value of each tick (formatted with `format_str`), for use with
			the mono/diffuse split, where `data` is sign-flipped on the
			diffuse half purely to separate the two populations by color.
		mono_diffuse_max (tuple or None): If given, a (mono_max, diff_max)
			pair to annotate instead of the usual min/max text, for the
			mono/diffuse split.
		min_lat (float): Lowest latitude (in degrees) to show; the plotted
			view (grid circles, hour labels, and axis radial limit) is
			cropped to this latitude, though `data` itself is not sliced
			(it is still fully computed/passed in for the whole hemisphere).
		doInset (bool): Draw a small inset panel in the style of
			kaipy.remix.remix.remix.plot(doInset=True): no colorbar or text
			annotations, thin lines, circles at 15/30/45 degrees colatitude
			(only 45 labelled) and no hour labels. Pass tOff=0 for that
			plot's orientation.

	Returns:
		matplotlib.axes.Axes: The same `ax` that was passed in.
	"""
	# Build explicit cell edges to avoid matplotlib inferring edges from
	# center coordinates that can be non-monotonic near periodic seams.
	if r_edge is None or theta_edge is None:
		r_e, theta_e = polar_mesh_edges(r, theta, tOff=tOff)
	else:
		r_e, theta_e = r_edge, theta_edge

	if norm is not None:
		p = ax.pcolormesh(theta_e, r_e, data, cmap=cmap, norm=norm, shading='flat')
	else:
		p = ax.pcolormesh(theta_e, r_e, data, cmap=cmap, vmin=vmin, vmax=vmax, shading='flat')

	if potential is not None:
		pot_vmin = potential.min() if potential_vmin is None else potential_vmin
		pot_vmax = potential.max() if potential_vmax is None else potential_vmax
		levels = contour_levels(pot_vmin, pot_vmax, contour_step)
		# Unwrap theta the same way polar_mesh_edges does for the pcolormesh
		# above -- otherwise the backward jump at the phi=0/2pi seam (the
		# last column repeats the first, at a *smaller* raw angle) can make
		# the contour tracer draw spurious extra segments right at the
		# seam, most noticeable when the potential is small and there's
		# little other contour structure to hide it among.
		theta_u = np.unwrap(np.unwrap(theta + tOff, axis=0), axis=1)
		ax.contour(theta_u, r, potential, levels=levels, colors='black', linewidths=0.25 if doInset else 0.5)

	if doCB and not doInset:
		orientation = 'vertical' if doCBVert else 'horizontal'
		cb = ax.get_figure().colorbar(p, ax=ax, pad=0.1, shrink=0.85, orientation=orientation)
		cb.set_label(cblabel)
		if cbtick_abs:
			cticks = cb.get_ticks()
			cb.set_ticks(cticks)
			cb.set_ticklabels([format_str % abs(tick) for tick in cticks])

	# Radial limit of the plotted view (crops down to min_lat without
	# slicing the underlying data).
	r_limit = np.cos(np.radians(min_lat))

	if doInset:
		pass
	elif mono_diffuse_max is not None:
		mono_max, diff_max = mono_diffuse_max
		ax.text(75. * np.pi / 180., 1.1 * r_limit, ('Mono max: ' + format_str) % mono_max)
		ax.text(-77. * np.pi / 180., 1.1 * r_limit, ('Diff max: ' + format_str) % diff_max)
	else:
		ax.text(-75. * np.pi / 180., 1.2 * r_limit, ('min: ' + format_str + '\nmax: ' + format_str) %
				(data.min(), data.max()))

	if potential is not None and not doInset:
		# Potential's own min/max, same position/style as
		# kaipy.remix.remix.remix.plot's potential_overplot.
		ax.text(73. * np.pi / 180., 1.03 * r_limit, ('min: ' + format_str + '\nmax: ' + format_str) %
				(potential.min(), potential.max()))

	if doInset:
		circle_list = [15, 30, 45]
		lbls = ['', '', str(45) + u'\xb0']
		hour_labels = ['', '', '', '']
		lblclr, LW = 'silver', 0.25
	else:
		# Grid circles every 10 degrees of latitude, from 80 degrees latitude
		# (10 degrees colatitude) down to min_lat.
		circle_list = list(range(10, int(90. - min_lat) + 1, 10))
		lbls = [str(elem) + u'\xb0' for elem in circle_list]
		hour_labels = ['06', '12', '18', '00']
		lblclr, LW = 'black', 1.0
	circles = np.sin(np.array(circle_list) * np.pi / 180.)

	plt.sca(ax)
	plt.thetagrids((0., 90., 180., 270.), hour_labels)
	plt.rgrids(circles, lbls, fontsize=8, color=lblclr)

	ax.grid(True, linewidth=LW)
	ax.axis([0, 2 * np.pi, 0, r_limit])

	return ax
