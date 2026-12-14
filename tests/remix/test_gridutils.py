import warnings

import numpy as np
import pytest

from kaipy.remix._gridutils import close_phi_loop, polar_efield, split_hemisphere


def _pole_grid(n_theta=6, n_phi=8):
    """Global, single-hemisphere-shaped grid with a true pole at row 0
    (colatitude 0), where X=Y=0 for every phi -- the degenerate case
    split_hemisphere always produces at index 0 along theta_axis.
    """
    colat = np.linspace(0., 1.4, n_theta)
    phi_raw = np.linspace(0., 2. * np.pi, n_phi, endpoint=False)
    COLAT, PHI = np.meshgrid(colat, phi_raw, indexing='ij')
    x = np.sin(COLAT) * np.cos(PHI)
    y = np.sin(COLAT) * np.sin(PHI)
    theta = np.arctan2(y, x)
    theta[theta < 0] += 2. * np.pi
    theta[:, 0] -= 2. * np.pi
    r = np.sqrt(x ** 2 + y ** 2)
    return r, theta


def test_polar_efield_no_warnings_at_pole():
    """A true pole ring (r=0, degenerate azimuthal angle) must not raise
    RuntimeWarning: divide by zero / invalid value -- see kaipy.remix.dk.dk
    and kaipy.remix.volt.volt's efield(), which both delegate here."""
    r, phi = _pole_grid()
    Psi = np.arange(r.size, dtype=np.float64).reshape(r.shape)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        etheta, ephi = polar_efield(Psi, r, phi, theta_axis=0, phi_axis=1, ri=6500.e3)

    assert np.all(np.isfinite(etheta))
    assert np.all(np.isfinite(ephi))


def test_polar_efield_pole_values_are_physical():
    r, phi = _pole_grid()
    Psi = np.arange(r.size, dtype=np.float64).reshape(r.shape)

    etheta, ephi = polar_efield(Psi, r, phi, theta_axis=0, phi_axis=1, ri=6500.e3)

    # No preferred azimuthal direction at a single point: the azimuthal
    # field component must vanish there.
    assert np.allclose(ephi[0, :], 0.)
    # The poleward field should use the pole ring's *mean* potential, not a
    # per-phi-index difference through a coordinate that isn't meaningful there.
    theta_colat = np.arcsin(np.clip(r, -1., 1.))
    expected_etheta_pole = -(Psi[1, :] - Psi[0, :].mean()) / (theta_colat[1, :] - theta_colat[0, :]) / 6500.e3
    assert np.allclose(etheta[0, :], expected_etheta_pole)


def test_polar_efield_matches_naive_formula_away_from_pole():
    """Away from the pole, the result should match the plain finite-difference
    formula (this function only special-cases row 0)."""
    r, phi = _pole_grid()
    Psi = np.arange(r.size, dtype=np.float64).reshape(r.shape)
    theta_colat = np.arcsin(np.clip(r, -1., 1.))

    etheta, ephi = polar_efield(Psi, r, phi, theta_axis=0, phi_axis=1, ri=6500.e3)

    with np.errstate(divide='ignore', invalid='ignore'):
        naive_dtheta = np.gradient(Psi, axis=0) / np.gradient(theta_colat, axis=0)
        naive_dphi = np.gradient(Psi, axis=1) / np.gradient(np.unwrap(phi, axis=1), axis=1)
        naive_etheta = -naive_dtheta / 6500.e3
        naive_ephi = -naive_dphi / (6500.e3 * np.sin(theta_colat))

    assert np.allclose(etheta[1:], naive_etheta[1:])
    assert np.allclose(ephi[1:], naive_ephi[1:])


def _bipolar_grid(n_theta=12, n_phi=8, n_dup_pole=2):
    """Global, both-hemisphere grid (colatitude 0..pi) where the first
    `n_dup_pole` rings (north pole) and last `n_dup_pole` rings (south
    pole) are all exactly duplicated -- some real DK/Volt grids repeat the
    pole point across more than one ring, not just a single row."""
    colat = np.linspace(0., np.pi, n_theta)
    colat[:n_dup_pole] = 0.
    colat[-n_dup_pole:] = np.pi
    phi_raw = np.linspace(0., 2. * np.pi, n_phi, endpoint=False)
    COLAT, PHI = np.meshgrid(colat, phi_raw, indexing='ij')
    x = np.sin(COLAT) * np.cos(PHI)
    y = np.sin(COLAT) * np.sin(PHI)
    theta = np.arctan2(y, x)
    theta[theta < 0] += 2. * np.pi
    theta[:, 0] -= 2. * np.pi
    r = np.sqrt(x ** 2 + y ** 2)
    return r, theta


@pytest.mark.parametrize('hemisphere', ['NORTH', 'SOUTH'])
def test_polar_efield_multiple_degenerate_pole_rings(hemisphere):
    """Regression test: some real grids repeat the pole across more than
    one leading ring after hemisphere splitting (not just row 0), which
    must not raise a warning nor leave non-finite values."""
    r_full, phi_full = _bipolar_grid(n_dup_pole=2)
    Psi_full = np.arange(r_full.size, dtype=np.float64).reshape(r_full.shape)

    r = split_hemisphere(r_full, hemisphere, theta_axis=0)
    phi = split_hemisphere(phi_full, hemisphere, theta_axis=0)
    Psi = split_hemisphere(Psi_full, hemisphere, theta_axis=0)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        etheta, ephi = polar_efield(Psi, r, phi, theta_axis=0, phi_axis=1, ri=6500.e3)

    assert np.all(np.isfinite(etheta))
    assert np.all(np.isfinite(ephi))
    # Both degenerate leading rings represent the same physical (pole)
    # point, so they must get the same etheta and a zero ephi.
    assert np.allclose(ephi[0, :], 0.) and np.allclose(ephi[1, :], 0.)
    assert np.allclose(etheta[0, :], etheta[1, :])


def test_polar_efield_fully_degenerate_grid_does_not_raise():
    """A fully degenerate grid (every ring at the same colatitude -- e.g. an
    all-zero placeholder Step) must not crash the whole render; it should
    warn and return a zero field instead."""
    n_theta, n_phi = 6, 8
    r = np.zeros((n_theta, n_phi))
    phi = np.tile(np.linspace(0., 2. * np.pi, n_phi, endpoint=False), (n_theta, 1))
    Psi = np.zeros((n_theta, n_phi))

    with pytest.warns(RuntimeWarning, match='degenerate grid'):
        etheta, ephi = polar_efield(Psi, r, phi, theta_axis=0, phi_axis=1, ri=6500.e3, context='test Step#0 NORTH')

    assert np.all(etheta == 0.)
    assert np.all(ephi == 0.)


@pytest.mark.parametrize('close_loop', [False, True])
def test_polar_efield_phi_seam(close_loop):
    """Regression test: phi jumps by ~2pi at the periodic seam (first column
    shifted below 0 by the grid conversion, and, for DK-style grids, a
    closing column repeating it). The azimuthal derivative there must use
    one grid spacing, not ~2pi, or ephi is suppressed along the seam."""
    r, phi = _pole_grid(n_theta=10, n_phi=72)
    if close_loop:
        r = close_phi_loop(r, axis=1)
        phi = close_phi_loop(phi, axis=1)
    Psi = np.sin(phi)  # dPsi/dphi = cos(phi), largest exactly at the seam

    etheta, ephi = polar_efield(Psi, r, phi, theta_axis=0, phi_axis=1, ri=1.)

    theta_colat = np.arcsin(r)
    # E_phi = -dPsi/dphi / sin(colat); compare -E_phi*sin(colat) to cos(phi)
    # away from the pole row (set to zero by design).
    assert np.allclose(-ephi[1:] * np.sin(theta_colat[1:]), np.cos(phi[1:]), atol=1e-2)


@pytest.mark.parametrize('n, north, south', [
    (6, [0, 1, 2], [5, 4, 3]),     # even: each hemisphere owns its own half
    (7, [0, 1, 2, 3], [6, 5, 4, 3]),  # odd: the equator element is shared
])
def test_split_hemisphere_sizes(n, north, south):
    arr = np.arange(n)
    assert list(split_hemisphere(arr, 'NORTH', theta_axis=0)) == north
    assert list(split_hemisphere(arr, 'SOUTH', theta_axis=0)) == south
