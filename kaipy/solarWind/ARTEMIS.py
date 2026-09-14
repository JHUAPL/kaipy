# Standard modules
import datetime
import time
import numpy
import kaipy.transform
from cdasws import CdasWs
from kaipy.solarWind.OMNI import OMNI
from kaipy.solarWind.SolarWind import SolarWind
from kaipy.kdefs import *

class ARTEMIS(OMNI):
    """
    Processes ARTEMIS (THEMIS) Solar Wind data using pyspedas with bowshock positions and activity indices from CDAWeb.
    All data is interpolated to a 1-second time grid.
    Data stored as a kaipy.solarWind.SolarWind object in GSM coordinates.

    Parameters:
        trange (list): Time range [start, end] in format ['YYYY-MM-DD', 'YYYY-MM-DD'].
        doFilter (bool): Flag indicating whether to apply coarse filtering to remove outliers. Default is False.
        sigmaVal (float): The number of standard deviations to use for coarse filtering. Default is 3.0.
        spacecraft (str): Spacecraft to use for bowshock position ('ARTEMIS_P2', 'MMS1', 'WIND', 'ACE'). Default is 'ARTEMIS_P2'.
        temperature_source (str): Which value populates the primary 'Temperature' output column,
            'omni' or 'instrument'. Default is 'omni'.

    Attributes:
        filter (bool): Flag indicating whether filtering is enabled.
        sigma (float): The number of standard deviations used for filtering.
        bad_data (list): List of values considered as bad data.
        data (TimeSeries): TimeSeries object to store the solar wind data.

    Methods:
        __init__(self, trange=None, doFilter=False, sigmaVal=3.0, spacecraft='ARTEMIS_P2'): Initializes the ARTEMIS object.
        __read(self, trange): Reads the solar wind data and stores results in self.data.
        __readData(self, trange): Reads variables from pyspedas and CDAWeb, returns a 2D array.
        __get_position(self, dataset, var_name, start_time_str, end_time_str): Retrieves spacecraft position data.
        __get_activity_indices(self, start_time_str, end_time_str): Retrieves OMNI activity indices.
        __create_1sec_grid(self, start_time, end_time): Creates a 1-second time grid.
        __appendMetaData(self, startDate, trange): Adds standard metadata to the data dictionary.
        _removeBadData(self, data, datanames, hasBeenInterpolated=None): Linearly interpolates over bad data.
        _coarseFilter(self, dataArray, hasBeenInterpolated): Removes outliers using coarse filtering.
        _storeDataDict(self, dates, dataArray, hasBeenInterpolated): Populates TimeSeries with data.
        _deltaMinutes(self, t1, startDate): Calculates minutes elapsed between two times.
        _interpolate_nans(self, arr): Interpolates NaN values in an array.
    """

    def __init__(self, t0=None, t1=None, doFilter=False, sigmaVal=3.0, spacecraft=None,
                 temperature_source='omni', temperature_fit_method='linear',
                 temperature_fit_robust=False, temperature_fit_target='omni',
                 omni_velocity_consistency_check=False, omni_velocity_max_deviation_kms=200.0,
                 p1p2_disagreement_check=True, p1p2_disagreement_max_kms=150.0,
                 p1p2_disagreement_min_sustained_sec=600.0,
                 propagation_velocity_mode='bulk', propagation_smooth_window_sec=1800.0):
        """
        Initialize the ARTEMIS class.

        Args:
            trange (list, optional): Time range [start, end] in format ['YYYY-MM-DD', 'YYYY-MM-DD']. Defaults to None.
            doFilter (bool, optional): Flag indicating whether to apply filtering. Defaults to False.
            sigmaVal (float, optional): The value of sigma for filtering. Defaults to 3.0.
            spacecraft (str, optional): Spacecraft for bowshock position. Defaults to 'ARTEMIS_P2'.
            temperature_source (str, optional): Which value populates the primary 'Temperature'
                output column -- 'omni' (default) uses the OMNI temperature propagated to
                target_x; 'instrument' uses the P1/P2 instrument-merged temperature. The other
                one is always still available in 'Temperature_Instrument' (instrument-merged,
                regardless of this setting).
            temperature_fit_method (str, optional): How each probe's raw instrument temperature
                is calibrated against OMNI before being used (as 'Temperature_Instrument' and,
                if temperature_source='instrument', as 'Temperature'):
                'linear' (default): per-probe ordinary least squares, T_omni ~= a + b*T_instrument
                    (a constant offset plus a constant gain).
                'velocity': the velocity-dependent model from Artemyev et al. (2018, JGR Space
                    Physics, https://doi.org/10.1029/2018JA025904) for the THEMIS/ARTEMIS ESA's
                    known velocity-dependent overestimate of solar wind ion temperature (poor
                    angular resolution outside its ~400 km/s nominal solar wind beam energy):
                    T_omni ~= a*W + (b0 + b1*W)*T_instrument, W = (|v_instrument|/400 km/s)^2,
                    fit per probe via ordinary least squares on [W, T_instrument, W*T_instrument]
                    (or Huber-weighted IRLS if temperature_fit_robust=True).
            temperature_fit_robust (bool, optional): Default False (plain ordinary least
                squares, unchanged behavior). Only affects temperature_fit_method='velocity':
                a handful of genuinely very fast (but not otherwise invalid -- quality-passing,
                radial, sunward) velocity samples give W=(v/400)^2 values many times the
                typical magnitude, which are large-leverage points in the unweighted [W,
                T_instrument, W*T_instrument] design matrix and can measurably drag the fitted
                (a, b0, b1) for the ENTIRE probe/window -- e.g. a fast shock/CME-front cluster
                early in the window corrupting the calibrated temperature everywhere else in
                that same window, not just at the fast points. When True, fits with iteratively
                reweighted least squares (Huber loss) instead, which down-weights
                large-residual points after an initial OLS pass rather than letting them
                dominate the fit outright, while still returning a calibration that's applied
                to every point (fast ones included). Caveat confirmed against WIND H1 SWE
                ground truth: IRLS cannot distinguish a genuine large excursion (e.g. a real
                shock-heating spike) from a bad leverage point -- both look like high-residual
                outliers to the M-estimator, so a robust fit can end up flattening a real event
                right along with suppressing the leverage artifact it was meant to fix. There
                is no free lunch here; if a window contains both a known-bad leverage cluster
                and a genuine large temperature excursion, consider fitting each separately
                rather than relying on one robust pass to handle both.
            temperature_fit_target (str, optional): Default 'omni' (unchanged behavior) --
                which propagated reference the per-probe calibration fit
                (temperature_fit_method) trains against. 'omni' uses OMNI_HRO_1MIN's own T,
                propagated from BSN_x to target_x exactly as before. 'wind' instead fetches
                WI_H1_SWE's Proton_W_nonlin (proton thermal speed, km/s), converts it to a
                temperature via the most-probable-speed convention T = w^2*m_p/(2k), and
                propagates it from WIND's own measured position (xgse) to target_x using
                WIND's own Proton_VX_nonlin -- bypassing OMNI's real-time T entirely, which can
                carry substantial gaps (its own bad-data fill value, 9999999 K) during exactly
                the kind of dynamic events (shocks, CMEs) where an accurate calibration target
                matters most. Only changes what the FIT is calibrated against; 'Temperature'
                output when temperature_source='omni' still uses OMNI's own T unchanged.
            omni_velocity_consistency_check (bool, optional): Default False (unchanged
                behavior). When True, additionally requires |Vx_probe - Vx_omni| <=
                omni_velocity_max_deviation_kms (OMNI's Vx propagated to target_x, same
                reference plane) for a probe to count as valid at all, on top of the existing
                p1_valid/p2_valid criteria. Confirmed against a real event: a probe's own
                quality flags (e.g. THEMIS ESA's "electron density > 2x ion density, possible
                photoelectron effect") and spacecraft potential do NOT reliably discriminate a
                genuinely biased velocity reading from a fine one -- both the flag and elevated
                potential can be present continuously regardless of whether the derived bulk
                velocity is actually wrong, and the OTHER probe can show an even higher
                potential while remaining accurate. A photoelectron-contaminated velocity
                moment is systematically biased LOW (photoelectrons are ~stationary in the
                spacecraft frame, diluting the density-weighted bulk velocity), which is exactly
                what an independent cross-check against OMNI catches directly, without needing
                to find an instrument-side threshold that isn't actually there. Deliberately
                narrow in scope -- a probe only loses validity at the specific instants it
                disagrees with OMNI, not for its whole quality-flagged duration, so it remains
                fully available (and can still be geometrically preferred) everywhere else,
                including other windows where it's the only or clearly better probe.
            omni_velocity_max_deviation_kms (float, optional): Default 200.0. Tolerance for
                omni_velocity_consistency_check. A point where OMNI's own propagated Vx is
                itself unavailable is never penalized (treated as unverifiable, not invalid).
            p1p2_disagreement_check (bool, optional): Default True. Internal (no OMNI/WIND
                dependency) counterpart to omni_velocity_consistency_check: wherever P1 and P2
                are both otherwise valid but their Vx sustainedly disagree by more than
                p1p2_disagreement_max_kms for at least p1p2_disagreement_min_sustained_sec, P2
                is preferred regardless of the geometric score (r_perp_sse etc.) that otherwise
                decides between them. Rationale confirmed against a real event: P1 read Vx
                ~40% too low for 90+ minutes (photoelectron contamination diluting the
                density-weighted bulk velocity) while P2 stayed accurate; per-sample quality
                flag and spacecraft potential were checked and do NOT reliably separate P1's
                good periods from its bad ones (both are present continuously regardless of
                whether the velocity is actually biased), so this doesn't try to threshold on
                either. The sustained-duration requirement exists so a real, brief local
                structure passing one probe before the other (legitimate physical
                disagreement, not an instrument fault) isn't mistaken for contamination. P2 is
                the fallback choice, not P1, because the same investigation found P2 routinely
                achieves a genuinely clean (quality flag 0, Ne/Ni < 2) density reading in
                windows where P1 never did.
            p1p2_disagreement_max_kms (float, optional): Default 150.0. Vx deviation threshold
                for p1p2_disagreement_check.
            p1p2_disagreement_min_sustained_sec (float, optional): Default 600.0 (10 min).
                Minimum duration a P1/P2 Vx disagreement must persist before it's treated as an
                instrument issue (favoring P2) rather than transient real structure, for
                p1p2_disagreement_check.
            propagation_velocity_mode (str, optional): What Vx drives each probe's per-sample
                ballistic propagation delay ((target_x - x)*RE_km/vx) to target_x -- 'instantaneous'
                (default) uses that exact sample's own interpolated Vx, which can stagger the
                shifted timeline unevenly (samples bunch up or spread out) whenever Vx itself is
                changing quickly. 'bulk' uses one representative (median) Vx for the whole probe/
                fetch window for every sample's delay. 'sliding' uses a centered rolling median of
                Vx over propagation_smooth_window_sec, tracking the overall trend without reacting
                to sample-to-sample noise.
            propagation_smooth_window_sec (float, optional): Centered window width (seconds) for
                propagation_velocity_mode='sliding'. Default 1800.0 (30 min). Unused otherwise.
        """
        SolarWind.__init__(self)

        self.filter = doFilter
        self.sigma = sigmaVal
        self.spacecraft = spacecraft
        if temperature_source not in ('omni', 'instrument'):
            raise ValueError(f"temperature_source must be 'omni' or 'instrument', got {temperature_source!r}")
        self.temperature_source = temperature_source
        if temperature_fit_method not in ('linear', 'velocity'):
            raise ValueError(f"temperature_fit_method must be 'linear' or 'velocity', got {temperature_fit_method!r}")
        self.temperature_fit_method = temperature_fit_method
        self.temperature_fit_robust = temperature_fit_robust
        if temperature_fit_target not in ('omni', 'wind'):
            raise ValueError(f"temperature_fit_target must be 'omni' or 'wind', got {temperature_fit_target!r}")
        self.temperature_fit_target = temperature_fit_target
        self.omni_velocity_consistency_check = omni_velocity_consistency_check
        self.omni_velocity_max_deviation_kms = omni_velocity_max_deviation_kms
        self.p1p2_disagreement_check = p1p2_disagreement_check
        self.p1p2_disagreement_max_kms = p1p2_disagreement_max_kms
        self.p1p2_disagreement_min_sustained_sec = p1p2_disagreement_min_sustained_sec
        if propagation_velocity_mode not in ('instantaneous', 'bulk', 'sliding'):
            raise ValueError(
                f"propagation_velocity_mode must be 'instantaneous', 'bulk', or 'sliding', "
                f"got {propagation_velocity_mode!r}"
            )
        self.propagation_velocity_mode = propagation_velocity_mode
        self.propagation_smooth_window_sec = propagation_smooth_window_sec

        self.bad_data = [-999.900, 
                         99999.9, # V
                         9999.99, # B
                         999.990, # density
                         1.00000E+07, # Temperature
                         9999999.0, # Temperature
                         99999, # Activity indices 
                         9999000, # SWE del_time
                         -1e31 # SWE & MFI                      
                         ]

        self.__read(t0,t1)

    def __read(self, t0,t1):
        """
        Read the ARTEMIS solar wind data and store results in self.data TimeSeries object.

        Args:
            trange (list): Time range [start, end] in format ['YYYY-MM-DD', 'YYYY-MM-DD'].

        Returns:
            None
        """
        (startDate, dates, data, datanames, metadata) = self.__readData(t0,t1)
        (dataArray, hasBeenInterpolated) = self._removeBadData(data, datanames)
        if self.filter:
            (dataArray, hasBeenInterpolated) = self._coarseFilter(dataArray, hasBeenInterpolated)
        self._storeDataDict(dates, dataArray, hasBeenInterpolated)
        self.__appendMetaData(startDate, t0, t1, metadata)
        self._appendDerivedQuantities()

    def __cdas_get_data(self, cdas, dataset, variables, start_time_str, end_time_str,
                        max_retries=4, base_delay_sec=2.0):
        """
        Fetch CDAWeb data with retry/backoff to handle transient network disconnects.
        """
        last_error = None
        for attempt in range(1, max_retries + 1):
            try:
                status, result = cdas.get_data(dataset, variables, start_time_str, end_time_str)
                if result is None or len(result) == 0:
                    raise ValueError(f"Empty response for dataset={dataset}")
                return status, result
            except Exception as err:
                last_error = err
                if attempt < max_retries:
                    wait_sec = base_delay_sec * (2 ** (attempt - 1))
                    print(
                        f"CDAWeb fetch failed for {dataset} (attempt {attempt}/{max_retries}): {err}. "
                        f"Retrying in {wait_sec:.1f}s..."
                    )
                    time.sleep(wait_sec)

        raise RuntimeError(
            f"CDAWeb fetch failed for {dataset} after {max_retries} attempts. "
            f"Last error: {last_error}"
        ) from last_error

    def __readData(self, t0, t1):
        """
        Read dual-ARTEMIS solar wind data, evaluate spatial priority and wake vetos 
        using direct SSE coordinates, propagate timelines to X_GSE = 30 RE, and compile 
        the final integrated matrix in Earth GSM coordinates.
        """
        target_x = 30.0  # RE - common downstream propagation point in GSE
        cdas = CdasWs()

        # Grab a wider data window to account for downstream propagation delays
        buffer = datetime.timedelta(minutes=20.)
        t0b = t0 - buffer
        t1b = t1 + buffer

        t0r = t0b.strftime("%Y-%m-%dT%H:%M:%SZ")
        t1r = t1b.strftime("%Y-%m-%dT%H:%M:%SZ")

        # Spacecraft definitions
        spacecrafts = {
            'ARTEMIS_P1': ('THB_L2_MERGED', 'b'),
            'ARTEMIS_P2': ('THC_L2_MERGED', 'c')
        }

        # ===== FETCH DATA FOR BOTH SPACECRAFT =====
        print("\n=== FETCHING DUAL-SPACECRAFT DATA ===")
        data_p1 = {}
        data_p2 = {}
        
        for sc_name, (dataset, probe) in spacecrafts.items():
            print(f"Fetching {sc_name} (probe {probe})...")
            
            status, fgm = self.__cdas_get_data(
                cdas, f'TH{probe.upper()}_L2_FGM',
                [f'th{probe}_fgs_gsm', f'th{probe}_fgm_fgs_quality'], t0r, t1r
            )
            
            status, mom = self.__cdas_get_data(
                cdas, f'TH{probe.upper()}_L2_MOM',
                [
                    f'th{probe}_peem_velocity_gsm', f'th{probe}_peem_density',
                    f'th{probe}_peim_t3_mag', f'th{probe}_peem_data_quality',
                    f'th{probe}_peim_data_quality'
                ], t0r, t1r
            )
            
            # Fetch BOTH GSE and direct SSE positions from the state files
            status, pos = self.__cdas_get_data(
                cdas, f'TH{probe.upper()}_L2_MERGED', 
                ['XYZ_GSE', 'XYZ_SSE'], t0r, t1r
            )
            
            # Rotate GSE Position from GSE to GSM for base data structure dictionary consistency
            pos_time = pos['Epoch'][:]
            pos_xyz_gse = pos['XYZ_GSE'][:]
            pos_xyz_sse = pos['XYZ_SSE'][:]
            pos_xyz_gsm = numpy.zeros_like(pos_xyz_gse)
            for i, dt in enumerate(pos_time):
                if numpy.isfinite(pos_xyz_gse[i, 0]):
                    p_rot = kaipy.transform.GSEtoGSM(pos_xyz_gse[i, 0], pos_xyz_gse[i, 1], pos_xyz_gse[i, 2], dt)
                    pos_xyz_gsm[i, 0], pos_xyz_gsm[i, 1], pos_xyz_gsm[i, 2] = p_rot[0], p_rot[1], p_rot[2]
                else:
                    pos_xyz_gsm[i, :] = numpy.nan

            data_dict = {
                'fgm_time': fgm[f'th{probe}_fgs_epoch'][:],
                'fgm_qual': fgm[f'th{probe}_fgm_fgs_quality'][:],
                'B': fgm[f'th{probe}_fgs_gsm'][:],
                'peem_time': mom[f'th{probe}_peem_epoch'][:],
                'peem_qual': mom[f'th{probe}_peem_data_quality'][:],
                'vel': mom[f'th{probe}_peem_velocity_gsm'][:],
                'density': mom[f'th{probe}_peem_density'][:],
                'peim_time': mom[f'th{probe}_peim_epoch'][:],
                'peim_qual': mom[f'th{probe}_peim_data_quality'][:],
                'temp': mom[f'th{probe}_peim_t3_mag'][:],
                'pos_time': pos_time,
                'pos_xyz_gse': pos_xyz_gse,  # GSE coordinates for propagation math
                'pos_xyz_sse': pos_xyz_sse,  # Direct SSE coordinates for lunar wake checks
                'pos_xyz': pos_xyz_gsm
            }
            
            if sc_name == 'ARTEMIS_P1': data_p1 = data_dict
            else: data_p2 = data_dict

        def apply_quality_masks(data_dict):
            mask = (data_dict['fgm_qual'] != 0) & (data_dict['fgm_qual'] != 2)
            data_dict['B'][mask, :] = numpy.nan
            mask = (data_dict['peim_qual'] != 0) & (data_dict['peim_qual'] != 16)
            data_dict['temp'][mask] = numpy.nan
            data_dict['temp'][data_dict['temp'] < 0] = numpy.nan
            mask = (data_dict['peem_qual'] != 0) & (data_dict['peem_qual'] != 16)
            data_dict['vel'][mask, :] = numpy.nan
            data_dict['density'][mask] = numpy.nan
            
            vx_abs, vy_abs, vz_abs = numpy.abs(data_dict['vel'][:, 0]), numpy.abs(data_dict['vel'][:, 1]), numpy.abs(data_dict['vel'][:, 2])
            v_mag = numpy.sqrt(data_dict['vel'][:, 0]**2 + data_dict['vel'][:, 1]**2 + data_dict['vel'][:, 2]**2)
            bad_vel = (vy_abs > vx_abs) | (vz_abs > vx_abs) | (data_dict['vel'][:, 0] > 0) | (vx_abs < 0.60 * v_mag)
            data_dict['vel'][bad_vel, :] = numpy.nan
            data_dict['density'][bad_vel] = numpy.nan
            data_dict['temp'][bad_vel] = numpy.nan
            
            bad_ne = data_dict['density'] < 1.0
            data_dict['vel'][bad_ne, :] = numpy.nan
            data_dict['density'][bad_ne] = numpy.nan
            data_dict['temp'][bad_ne] = numpy.nan

        apply_quality_masks(data_p1)
        apply_quality_masks(data_p2)

        # ===== PROPAGATION TO EARTH REFERENCE PLANE (X_GSE = 30 RE) =====
        print(f"\n=== PROPAGATION CALCULATION ===")
        def propagate_timeline(sample_time, pos_x, pos_time, vel_x, vel_time, target_x, t0):
            """
            Per-sample ballistic propagation delay for an arbitrary `sample_time` timeline
            (position and velocity are independently interpolated onto that same timeline
            first, so B-field/position channels get their own per-sample delay rather than a
            single scalar offset borrowed from the velocity channel's first point).
            """
            sample_time_delta = numpy.array([(dt - t0).total_seconds() for dt in sample_time])
            pos_time_delta = numpy.array([(dt - t0).total_seconds() for dt in pos_time])
            vel_time_delta = numpy.array([(dt - t0).total_seconds() for dt in vel_time])
            x_at_sample = numpy.interp(sample_time_delta, pos_time_delta, pos_x)
            vx_at_sample = numpy.interp(sample_time_delta, vel_time_delta, vel_x)
            distance_km = (target_x - x_at_sample) * 6371.0
            propagation_delay = distance_km / vx_at_sample
            return sample_time_delta + propagation_delay

        pos_x_p1 = data_p1['pos_xyz'][:, 0]
        pos_x_p2 = data_p2['pos_xyz'][:, 0]

        def prepare_propagation_vx(vel_x, vel_time):
            """
            The Vx that drives each sample's ballistic propagation delay
            ((target_x - x)*RE_km/vx), per self.propagation_velocity_mode:
            'instantaneous' (default) uses the sample's own Vx unchanged; 'bulk' replaces it
            with one representative (median) Vx for the whole probe/fetch window; 'sliding'
            uses a centered rolling median over propagation_smooth_window_sec. The latter two
            avoid the shifted timeline staggering (samples locally bunching up or spreading
            out) that a rapidly-changing instantaneous Vx can otherwise cause.
            """
            vel_x = numpy.asarray(vel_x, dtype=float)
            if self.propagation_velocity_mode == 'instantaneous':
                return vel_x
            vt = numpy.array([(dt - t0).total_seconds() for dt in vel_time])
            finite = numpy.isfinite(vel_x)
            if not finite.any():
                return vel_x
            if self.propagation_velocity_mode == 'bulk':
                return numpy.full(len(vel_x), numpy.nanmedian(vel_x[finite]))
            # 'sliding': centered rolling median, two-pointer scan (vt is native-cadence sorted)
            ft, fv = vt[finite], vel_x[finite]
            half = self.propagation_smooth_window_sec / 2.0
            out = numpy.full(len(vel_x), numpy.nan)
            j0 = j1 = 0
            m = len(ft)
            for i in range(len(vel_x)):
                while j0 < m and ft[j0] < vt[i] - half:
                    j0 += 1
                if j1 < j0:
                    j1 = j0
                while j1 < m and ft[j1] <= vt[i] + half:
                    j1 += 1
                if j1 > j0:
                    out[i] = numpy.median(fv[j0:j1])
            return out

        vx_prop_p1 = prepare_propagation_vx(data_p1['vel'][:, 0], data_p1['peem_time'])
        vx_prop_p2 = prepare_propagation_vx(data_p2['vel'][:, 0], data_p2['peem_time'])

        shifted_time_p1 = propagate_timeline(
            data_p1['peem_time'], pos_x_p1, data_p1['pos_time'], vx_prop_p1, data_p1['peem_time'], target_x, t0
        )
        shifted_time_p2 = propagate_timeline(
            data_p2['peem_time'], pos_x_p2, data_p2['pos_time'], vx_prop_p2, data_p2['peem_time'], target_x, t0
        )

        # The propagation delay varies per sample (it depends on Vx), so the shifted timeline
        # is not guaranteed to stay monotonic even though the native timeline is -- sort once
        # here and reorder every PEEM-cadence channel the same way before any interpolation
        # that requires a monotonic x_old (interp_finite uses searchsorted).
        sort_peem_p1 = numpy.argsort(shifted_time_p1)
        shifted_time_p1 = shifted_time_p1[sort_peem_p1]
        data_p1_vel = data_p1['vel'][sort_peem_p1]
        data_p1_density = data_p1['density'][sort_peem_p1]
        data_p1_peem_qual = data_p1['peem_qual'][sort_peem_p1]

        sort_peem_p2 = numpy.argsort(shifted_time_p2)
        shifted_time_p2 = shifted_time_p2[sort_peem_p2]
        data_p2_vel = data_p2['vel'][sort_peem_p2]
        data_p2_density = data_p2['density'][sort_peem_p2]
        data_p2_peem_qual = data_p2['peem_qual'][sort_peem_p2]

        all_shifted_times = numpy.sort(numpy.concatenate([shifted_time_p1, shifted_time_p2]))
        common_times = all_shifted_times[~numpy.isnan(all_shifted_times)]
        requested_duration_sec = (t1 - t0).total_seconds()
        common_times = common_times[(common_times >= 0.0) & (common_times <= requested_duration_sec)]

        def interp_finite(x_new, x_old, y_old, max_gap_seconds=300.0):
            x_old, y_old = numpy.asarray(x_old), numpy.asarray(y_old)
            good = numpy.isfinite(x_old) & numpy.isfinite(y_old)
            if numpy.sum(good) < 2: return numpy.full(len(x_new), numpy.nan)
            xg, yg = x_old[good], y_old[good]
            y_new = numpy.interp(x_new, xg, yg, left=numpy.nan, right=numpy.nan)
            right_idx = numpy.clip(numpy.searchsorted(xg, x_new, side='left'), 0, len(xg) - 1)
            left_idx = numpy.clip(right_idx - 1, 0, len(xg) - 1)
            d_near = numpy.minimum(numpy.abs(x_new - xg[left_idx]), numpy.abs(xg[right_idx] - x_new))
            y_new[d_near > max_gap_seconds] = numpy.nan
            return y_new
        
        # Fetch Background OMNI Fields
        status, fOMNI = self.__cdas_get_data(cdas, 'OMNI_HRO_1MIN', ['BX_GSE','BY_GSE','BZ_GSE','Vx','Vy','Vz','proton_density','T','AE_INDEX','AL_INDEX','AU_INDEX','SYM_H','BSN_x','BSN_y','BSN_z'], t0r, t1r)
        tOMNI, ae, al, au, symh, oden = fOMNI['Epoch'], fOMNI['AE_INDEX'], fOMNI['AL_INDEX'], fOMNI['AU_INDEX'], fOMNI['SYM_H'], fOMNI['proton_density']
        
        def clean_omni_series(arr, abs_max=None):
            arr = numpy.array(arr, dtype=float)
            arr[~numpy.isfinite(arr)] = numpy.nan
            for bad_val in self.bad_data: arr[arr == bad_val] = numpy.nan
            if abs_max is not None: arr[numpy.abs(arr) > abs_max] = numpy.nan
            return arr

        ae, al, au, symh, oden = clean_omni_series(ae, 20000.0), clean_omni_series(al, 20000.0), clean_omni_series(au, 20000.0), clean_omni_series(symh, 2000.0), clean_omni_series(oden, 10000.0)
        omni_time_delta = numpy.array([(dt - t0).total_seconds() for dt in tOMNI])
        
        # ===== NATIVE TEMPERATURE TRANSFORMATION (Preserved for Future Use) =====
        print(f"\n=== PROCESSING TEMPERATURES ===")
        with numpy.errstate(all='ignore'):
            if data_p1['temp'].ndim > 1: total_t_p1 = numpy.nanmean(data_p1['temp'], axis=1)
            else: total_t_p1 = numpy.abs(data_p1['temp'])
            if data_p2['temp'].ndim > 1: total_t_p2 = numpy.nanmean(data_p2['temp'], axis=1)
            else: total_t_p2 = numpy.abs(data_p2['temp'])
        
        peim_time_delta_p1 = numpy.array([(dt - t0).total_seconds() for dt in data_p1['peim_time']])
        peim_time_delta_p2 = numpy.array([(dt - t0).total_seconds() for dt in data_p2['peim_time']])

        # Convert eV to Kelvin
        temp_p1_k = total_t_p1 * 11604.0
        temp_p2_k = total_t_p2 * 11604.0

        # Grid the instrument temperatures onto the common timeline. Merged with the same
        # per-sample source selection (src_vx_filled, computed below) as B/V/n, rather than a
        # separate 3D-lunar-distance tiebreaker -- so temperature can no longer come from a
        # different probe than the fields at the same instant.
        te_p1_grid = interp_finite(common_times, peim_time_delta_p1, temp_p1_k)
        te_p2_grid = interp_finite(common_times, peim_time_delta_p2, temp_p2_k)

        # ===== SHIFT OMNI TEMPERATURE UPSTREAM TO X_GSE = 30 =====
        print(f"Propagating OMNI temperature upstream from BSN to X = {target_x} RE...")
        
        # FIX: Extract the raw OMNI temperature vector from the fOMNI dictionary
        # OMNI standard key is typically 'T'. We fallback to 'Temperature' if it uses long-names.
        if 'T' in fOMNI:
            oT = numpy.array(fOMNI['T'], dtype=float)
        elif 'Temperature' in fOMNI:
            oT = numpy.array(fOMNI['Temperature'], dtype=float)
        else:
            raise KeyError("Could not find temperature variable ('T' or 'Temperature') in fOMNI dictionary fields.")

        # This channel is now the primary 'Temperature' output (see row-building below), so
        # it needs the same fill-value/outlier cleaning every other OMNI channel here already
        # gets -- previously it fed only the unused 'Temperature_Instrument' slot, so an
        # uncleaned near-fill value (e.g. ~9999999 K) never mattered downstream.
        oT = clean_omni_series(oT, 5.0e6)


        # Extract the OMNI timeline array (seconds relative to t0)
        # Note: If omni_time_delta wasn't calculated above, build it here:
        omni_time_delta = numpy.array([(dt - t0).total_seconds() for dt in fOMNI['Epoch']])

        # Ensure we have continuous, non-NaN arrays for the shift math
        vx_omni_clean = clean_omni_series(fOMNI['Vx'], 2000.0)
        bsn_x_clean = clean_omni_series(fOMNI['BSN_x'], 300.0)
        # Keep the real (NaN-preserving) values before the delay-math fill below overwrites
        # gaps with a placeholder -- needed for the actual OMNI-Vx cross-check grid further down.
        vx_omni_raw = vx_omni_clean.copy()

        vx_omni_clean[numpy.isnan(vx_omni_clean)] = -400.0
        bsn_x_clean[numpy.isnan(bsn_x_clean)] = 12.0
        
        # Calculate dynamic ballistic delay
        omni_propagation_delays = ((target_x - bsn_x_clean) * 6371.0) / vx_omni_clean
        omni_time_delta_shifted = omni_time_delta + omni_propagation_delays
        
        # Apply quality sorting to handle dynamic timeline stretching safely
        sort_idx = numpy.argsort(omni_time_delta_shifted)
        t_omni_shifted_sorted = omni_time_delta_shifted[sort_idx]
        oT_sorted = oT[sort_idx]
        
        # Interpolate the upstream-shifted baseline straight onto the 1-second grid
        te_omni_merged = interp_finite(common_times, t_omni_shifted_sorted, oT_sorted, max_gap_seconds=numpy.inf)

        # OMNI density, propagated/gridded exactly like OMNI temperature above (same
        # sort_idx/t_omni_shifted_sorted) -- this lands the OMNI reference density on the same
        # target_x-propagated common_times grid the ARTEMIS density will be gridded onto below,
        # so the density-scaling comparison further down is time-aligned instead of comparing
        # each series at its own native (unshifted) clock.
        oden_sorted = oden[sort_idx]
        n_omni_merged = interp_finite(common_times, t_omni_shifted_sorted, oden_sorted, max_gap_seconds=numpy.inf)

        # OMNI Vx, gridded the same way -- used only as an independent cross-check reference
        # for omni_velocity_consistency_check below, never as a value that itself gets reported.
        vx_omni_raw_sorted = vx_omni_raw[sort_idx]
        vx_omni_merged = interp_finite(common_times, t_omni_shifted_sorted, vx_omni_raw_sorted, max_gap_seconds=numpy.inf)

        # ===== OPTIONAL: WIND H1 SWE AS THE TEMPERATURE-FIT CALIBRATION TARGET =====
        # See temperature_fit_target docstring -- only replaces what the per-probe fit trains
        # against, not te_omni_merged itself (still used verbatim wherever temperature_source
        # =='omni' or elsewhere in this method).
        if self.temperature_fit_target == 'wind':
            try:
                print("Fetching WIND H1 SWE proton thermal speed as temperature-fit calibration target...")
                status, fWind = self.__cdas_get_data(
                    cdas, 'WI_H1_SWE',
                    ['Proton_W_nonlin', 'Proton_VX_nonlin', 'xgse', 'fit_flag'], t0r, t1r
                )
                wind_time_delta = numpy.array([(dt - t0).total_seconds() for dt in fWind['Epoch']])
                wind_w = clean_omni_series(numpy.array(fWind['Proton_W_nonlin'], dtype=float), 600.0)
                wind_vx = clean_omni_series(numpy.array(fWind['Proton_VX_nonlin'], dtype=float), 2000.0)
                wind_x = clean_omni_series(numpy.array(fWind['xgse'], dtype=float), 300.0)

                # fit_flag denotes contingencies in SWE's bimax VDF fit -- empirically checked
                # against a real event (2026-01-19 solar wind shock): every fit_flag value other
                # than 10 ("solar wind parameters OK") or 11 (undocumented but the dominant value
                # in quiet/normal intervals) was found concentrated on a spurious ~250-400 km/s
                # thermal-speed spike coincident with "alpha particle" contingency flags (1, 2, 5,
                # 7 -- e.g. "alphas too fast, out of SWE range") during a period the actual proton
                # thermal speed was ordinary. Keeping only 10/11 errs toward excluding legitimate
                # points rather than risking another such spike -- a deliberate conservative
                # choice (prefer this reference reading too cold over too hot).
                wind_flag = numpy.array(fWind['fit_flag'], dtype=int)
                wind_w[~numpy.isin(wind_flag, [10, 11])] = numpy.nan
                n_flag_rejected = int(numpy.sum(~numpy.isin(wind_flag, [10, 11]) & numpy.isfinite(wind_vx)))
                if n_flag_rejected > 0:
                    print(f"  WIND H1 SWE: rejecting {n_flag_rejected} pt(s) with fit_flag not in {{10, 11}}")

                # Most-probable-speed convention (matches SWE's own W definition): w = sqrt(2kT/m).
                MP_SI, KB_SI = 1.6726e-27, 1.380649e-23
                wind_T = (wind_w * 1000.0) ** 2 * MP_SI / (2.0 * KB_SI)

                wind_vx_filled = numpy.where(numpy.isfinite(wind_vx), wind_vx, -400.0)
                wind_x_filled = numpy.where(numpy.isfinite(wind_x), wind_x, 220.0)
                wind_propagation_delays = ((target_x - wind_x_filled) * 6371.0) / wind_vx_filled
                wind_time_delta_shifted = wind_time_delta + wind_propagation_delays

                sort_wind = numpy.argsort(wind_time_delta_shifted)
                t_wind_shifted_sorted = wind_time_delta_shifted[sort_wind]
                wind_T_sorted = wind_T[sort_wind]
                te_fit_target_merged = interp_finite(
                    common_times, t_wind_shifted_sorted, wind_T_sorted, max_gap_seconds=numpy.inf
                )
                n_wind_finite = int(numpy.isfinite(te_fit_target_merged).sum())
                print(f"  WIND H1 SWE: {len(fWind['Epoch'])} native pts, "
                      f"{n_wind_finite}/{len(common_times)} gridded pts finite")
            except Exception as e:
                print(f"  WIND H1 SWE fetch failed ({e}), falling back to OMNI as fit target")
                te_fit_target_merged = te_omni_merged
        else:
            te_fit_target_merged = te_omni_merged

        # ===== INTERPOLATE CHANNELS TO TIMELINE =====
        print(f"\n=== INTERPOLATION TO COMMON GRID ===")

        # B-field and position each get their own per-sample propagation delay (via
        # propagate_timeline) rather than borrowing a single scalar offset from the velocity
        # channel's first point -- that scalar-offset approach meant one masked velocity
        # sample could NaN out every B/position value for the whole probe/interval.
        fgm_time_p1_shifted = propagate_timeline(
            data_p1['fgm_time'], pos_x_p1, data_p1['pos_time'], vx_prop_p1, data_p1['peem_time'], target_x, t0
        )
        fgm_time_p2_shifted = propagate_timeline(
            data_p2['fgm_time'], pos_x_p2, data_p2['pos_time'], vx_prop_p2, data_p2['peem_time'], target_x, t0
        )
        sort_fgm_p1 = numpy.argsort(fgm_time_p1_shifted)
        sort_fgm_p2 = numpy.argsort(fgm_time_p2_shifted)
        fgm_time_p1_shifted = fgm_time_p1_shifted[sort_fgm_p1]
        fgm_time_p2_shifted = fgm_time_p2_shifted[sort_fgm_p2]

        # Dynamic tracking fields in GSM for final merge array
        bx_p1 = interp_finite(common_times, fgm_time_p1_shifted, data_p1['B'][sort_fgm_p1, 0])
        by_p1 = interp_finite(common_times, fgm_time_p1_shifted, data_p1['B'][sort_fgm_p1, 1])
        bz_p1 = interp_finite(common_times, fgm_time_p1_shifted, data_p1['B'][sort_fgm_p1, 2])
        vx_p1 = interp_finite(common_times, shifted_time_p1, data_p1_vel[:, 0])
        vy_p1 = interp_finite(common_times, shifted_time_p1, data_p1_vel[:, 1])
        vz_p1 = interp_finite(common_times, shifted_time_p1, data_p1_vel[:, 2])
        ne_p1 = interp_finite(common_times, shifted_time_p1, data_p1_density)

        bx_p2 = interp_finite(common_times, fgm_time_p2_shifted, data_p2['B'][sort_fgm_p2, 0])
        by_p2 = interp_finite(common_times, fgm_time_p2_shifted, data_p2['B'][sort_fgm_p2, 1])
        bz_p2 = interp_finite(common_times, fgm_time_p2_shifted, data_p2['B'][sort_fgm_p2, 2])
        vx_p2 = interp_finite(common_times, shifted_time_p2, data_p2_vel[:, 0])
        vy_p2 = interp_finite(common_times, shifted_time_p2, data_p2_vel[:, 1])
        vz_p2 = interp_finite(common_times, shifted_time_p2, data_p2_vel[:, 2])
        ne_p2 = interp_finite(common_times, shifted_time_p2, data_p2_density)

        # ===== TEMPERATURE FIT =====
        # Raw THEMIS ESA ion-temperature moment was previously used uncalibrated against OMNI
        # (unlike density, calibrated just below via calc_density_scaling) -- any real
        # instrument-to-OMNI offset passed straight through. self.temperature_fit_method picks
        # the calibration model, both fit per probe via ordinary least squares over the
        # time-aligned common_times overlap:
        #   'linear'   -- T_omni ~= a + b*T_instrument (constant offset + constant gain).
        #   'velocity' -- Artemyev et al. (2018, JGR Space Physics, doi:10.1029/2018JA025904)
        #                 model for the ESA's velocity-dependent overestimate (poor angular
        #                 resolution outside its ~400 km/s nominal solar wind beam energy):
        #                 T_omni ~= a*W + (b0 + b1*W)*T_instrument, W = (|v_instrument|/400)^2.
        print(f"\n=== TEMPERATURE FIT (method={self.temperature_fit_method!r}, per-probe, vs. OMNI) ===")

        def calc_temperature_fit_linear(te_grid, te_omni_grid):
            valid = numpy.isfinite(te_grid) & (te_grid > 0) & numpy.isfinite(te_omni_grid) & (te_omni_grid > 0)
            if valid.sum() < 2:
                return {'a': 0.0, 'b': 1.0}  # not enough overlap to fit -- identity
            b, a = numpy.polyfit(te_grid[valid], te_omni_grid[valid], 1)
            return {'a': float(a), 'b': float(b)}

        def apply_temperature_fit_linear(te_grid, coeffs):
            return coeffs['a'] + coeffs['b'] * te_grid

        def huber_irls_fit(design, Yv, n_iter=10, huber_k=1.345):
            """
            Iteratively reweighted least squares with a Huber loss -- an initial OLS pass
            (every point weighted equally) is used only to get residuals; from there, points
            with a large residual (in units of a robust MAD-based scale) are progressively
            down-weighted rather than left free to pull the fit toward themselves, which is
            what plain OLS does with a high-leverage outlier (see temperature_fit_robust
            docstring). huber_k=1.345 is the standard constant giving ~95% efficiency under
            purely Gaussian residuals while still bounding outlier influence.
            """
            beta, *_ = numpy.linalg.lstsq(design, Yv, rcond=None)
            for _ in range(n_iter):
                resid = Yv - design @ beta
                scale = 1.4826 * numpy.median(numpy.abs(resid - numpy.median(resid)))
                if not numpy.isfinite(scale) or scale < 1e-12:
                    break
                u = numpy.abs(resid) / scale
                weights = numpy.where(u <= huber_k, 1.0, huber_k / u)
                sw = numpy.sqrt(weights)
                beta_new, *_ = numpy.linalg.lstsq(design * sw[:, None], Yv * sw, rcond=None)
                if numpy.allclose(beta_new, beta, rtol=1e-6, atol=1e-9):
                    beta = beta_new
                    break
                beta = beta_new
            return beta

        def calc_temperature_fit_velocity(te_grid, v_mag_grid, te_omni_grid):
            W = (v_mag_grid / 400.0) ** 2
            valid = numpy.isfinite(te_grid) & (te_grid > 0) & numpy.isfinite(te_omni_grid) & \
                (te_omni_grid > 0) & numpy.isfinite(W)
            if valid.sum() < 3:
                return {'a': 0.0, 'b0': 1.0, 'b1': 0.0}  # not enough overlap to fit -- identity
            Wv, Tv, Yv = W[valid], te_grid[valid], te_omni_grid[valid]
            design = numpy.column_stack([Wv, Tv, Wv * Tv])
            if self.temperature_fit_robust:
                a, b0, b1 = huber_irls_fit(design, Yv)
            else:
                (a, b0, b1), *_ = numpy.linalg.lstsq(design, Yv, rcond=None)
            return {'a': float(a), 'b0': float(b0), 'b1': float(b1)}

        def apply_temperature_fit_velocity(te_grid, v_mag_grid, coeffs):
            W = (v_mag_grid / 400.0) ** 2
            return coeffs['a'] * W + (coeffs['b0'] + coeffs['b1'] * W) * te_grid

        target_label = 'wind' if self.temperature_fit_target == 'wind' else 'omni'
        if self.temperature_fit_method == 'velocity':
            v_mag_p1 = numpy.sqrt(vx_p1 ** 2 + vy_p1 ** 2 + vz_p1 ** 2)
            v_mag_p2 = numpy.sqrt(vx_p2 ** 2 + vy_p2 ** 2 + vz_p2 ** 2)
            temp_fit_p1 = calc_temperature_fit_velocity(te_p1_grid, v_mag_p1, te_fit_target_merged)
            temp_fit_p2 = calc_temperature_fit_velocity(te_p2_grid, v_mag_p2, te_fit_target_merged)
            print(f"  P1 temperature fit: T_{target_label} ~= {temp_fit_p1['a']:.3e}*W + "
                  f"({temp_fit_p1['b0']:.3f} + {temp_fit_p1['b1']:.3e}*W) * T_p1")
            print(f"  P2 temperature fit: T_{target_label} ~= {temp_fit_p2['a']:.3e}*W + "
                  f"({temp_fit_p2['b0']:.3f} + {temp_fit_p2['b1']:.3e}*W) * T_p2")
            te_p1_grid = apply_temperature_fit_velocity(te_p1_grid, v_mag_p1, temp_fit_p1)
            te_p2_grid = apply_temperature_fit_velocity(te_p2_grid, v_mag_p2, temp_fit_p2)
        else:
            temp_fit_p1 = calc_temperature_fit_linear(te_p1_grid, te_fit_target_merged)
            temp_fit_p2 = calc_temperature_fit_linear(te_p2_grid, te_fit_target_merged)
            print(f"  P1 temperature fit: T_{target_label} ~= {temp_fit_p1['a']:.3e} + {temp_fit_p1['b']:.3f} * T_p1")
            print(f"  P2 temperature fit: T_{target_label} ~= {temp_fit_p2['a']:.3e} + {temp_fit_p2['b']:.3f} * T_p2")
            te_p1_grid = apply_temperature_fit_linear(te_p1_grid, temp_fit_p1)
            te_p2_grid = apply_temperature_fit_linear(te_p2_grid, temp_fit_p2)

        # A fit can push low raw inputs negative (near the intercept, or for 'velocity' at low
        # W) -- not physical for a temperature, so treat those as missing rather than passing a
        # negative K value through to everything downstream that assumes temperature >= 0.
        te_p1_grid[te_p1_grid < 0] = numpy.nan
        te_p2_grid[te_p2_grid < 0] = numpy.nan

        # ===== DENSITY SCALING =====
        # ARTEMIS PEEM (electron ESA moment) density is not usable raw -- it needs calibrating
        # against a trusted reference. Do this here, now that ne_p1/ne_p2 and n_omni_merged are
        # all already propagated to target_x and gridded onto the same common_times, so the
        # comparison is time-aligned (previously this ran on each series' own native, unshifted
        # clock, off by the L1->target_x ballistic transit delay). Each probe gets its own
        # scalar, computed as the median of per-point OMNI/ARTEMIS ratios (robust to outliers,
        # unlike a ratio of means) over points where both sides are valid.
        print(f"\n=== DENSITY SCALING ===")
        def calc_density_scaling(ne_grid, n_omni_grid):
            valid = numpy.isfinite(ne_grid) & (ne_grid > 0.5) & numpy.isfinite(n_omni_grid) & \
                (n_omni_grid > 0) & (n_omni_grid < 999.0)
            if not valid.any():
                return 1.0
            return float(numpy.nanmedian(n_omni_grid[valid] / ne_grid[valid]))

        scale_p1 = calc_density_scaling(ne_p1, n_omni_merged)
        scale_p2 = calc_density_scaling(ne_p2, n_omni_merged)
        print(f"  P1 density scale factor: {scale_p1:.3f} | P2 density scale factor: {scale_p2:.3f}")
        ne_p1 = ne_p1 * scale_p1
        ne_p2 = ne_p2 * scale_p2

        # ===== INTERPOLATION TO COMMON GRID (Temperature Segment) =====
        te_p1 = te_p1_grid
        te_p2 = te_p2_grid

        pos_time_p1_shifted = propagate_timeline(
            data_p1['pos_time'], pos_x_p1, data_p1['pos_time'], vx_prop_p1, data_p1['peem_time'], target_x, t0
        )
        pos_time_p2_shifted = propagate_timeline(
            data_p2['pos_time'], pos_x_p2, data_p2['pos_time'], vx_prop_p2, data_p2['peem_time'], target_x, t0
        )
        sort_pos_p1 = numpy.argsort(pos_time_p1_shifted)
        sort_pos_p2 = numpy.argsort(pos_time_p2_shifted)
        pos_time_p1_shifted = pos_time_p1_shifted[sort_pos_p1]
        pos_time_p2_shifted = pos_time_p2_shifted[sort_pos_p2]

        # Raw orbital GSE coordinates (used as a fallback tracker if direct SSE fails)
        x_p1_gse = interp_finite(common_times, pos_time_p1_shifted, data_p1['pos_xyz_gse'][sort_pos_p1, 0])
        x_p2_gse = interp_finite(common_times, pos_time_p2_shifted, data_p2['pos_xyz_gse'][sort_pos_p2, 0])

        # Base GSM coordinates for final spatial position outputs
        y_p1_gsm = interp_finite(common_times, pos_time_p1_shifted, data_p1['pos_xyz'][sort_pos_p1, 1])
        z_p1_gsm = interp_finite(common_times, pos_time_p1_shifted, data_p1['pos_xyz'][sort_pos_p1, 2])
        y_p2_gsm = interp_finite(common_times, pos_time_p2_shifted, data_p2['pos_xyz'][sort_pos_p2, 1])
        z_p2_gsm = interp_finite(common_times, pos_time_p2_shifted, data_p2['pos_xyz'][sort_pos_p2, 2])

        # Interpolate quality flags to the common timeline ----
        p1_peem_qual_grid = interp_finite(common_times, shifted_time_p1, data_p1_peem_qual)
        p2_peem_qual_grid = interp_finite(common_times, shifted_time_p2, data_p2_peem_qual)
        # -------------------------------------------------------------------

        # Direct SSE grids from state tracks
        sse_x_p1 = interp_finite(common_times, pos_time_p1_shifted, data_p1['pos_xyz_sse'][sort_pos_p1, 0])
        sse_y_p1 = interp_finite(common_times, pos_time_p1_shifted, data_p1['pos_xyz_sse'][sort_pos_p1, 1])
        sse_z_p1 = interp_finite(common_times, pos_time_p1_shifted, data_p1['pos_xyz_sse'][sort_pos_p1, 2])

        sse_x_p2 = interp_finite(common_times, pos_time_p2_shifted, data_p2['pos_xyz_sse'][sort_pos_p2, 0])
        sse_y_p2 = interp_finite(common_times, pos_time_p2_shifted, data_p2['pos_xyz_sse'][sort_pos_p2, 1])
        sse_z_p2 = interp_finite(common_times, pos_time_p2_shifted, data_p2['pos_xyz_sse'][sort_pos_p2, 2])

        # ---- STORM FALLBACK FOR MISSING COORDINATES ----
        # If Berkeley's direct SSE channel is missing (full of NaNs), use raw GSE distance differentials as a backup
        bad_sse_p1 = ~numpy.isfinite(sse_x_p1)
        if numpy.any(bad_sse_p1):
            sse_x_p1[bad_sse_p1] = x_p1_gse[bad_sse_p1] - x_p2_gse[bad_sse_p1]
            sse_y_p1[bad_sse_p1], sse_z_p1[bad_sse_p1] = 0.0, 0.0
            
        bad_sse_p2 = ~numpy.isfinite(sse_x_p2)
        if numpy.any(bad_sse_p2):
            sse_x_p2[bad_sse_p2] = x_p2_gse[bad_sse_p2] - x_p1_gse[bad_sse_p2]
            sse_y_p2[bad_sse_p2], sse_z_p2[bad_sse_p2] = 0.0, 0.0

        # ===== VECTORIZED SPACECRAFT MERGE (DIRECT LUNAR SSE FRAME) =====
        print(f"\n=== VECTORIZED SPACECRAFT MERGE (DIRECT LUNAR SSE FRAME) ===")
        
        r_perp_sse_p1 = numpy.sqrt(sse_y_p1**2 + sse_z_p1**2)
        r_perp_sse_p2 = numpy.sqrt(sse_y_p2**2 + sse_z_p2**2)

        # 1. Lunar wake veto: within 1.5 RE of the Sun-Moon line
        p1_in_geometric_wake = (r_perp_sse_p1 <= 1.5)
        p2_in_geometric_wake = (r_perp_sse_p2 <= 1.5)

        # 2. Plasma & Shadow Validity Check
        p1_valid = numpy.isfinite(vx_p1) & numpy.isfinite(ne_p1) & (ne_p1 > 0.5) & (vx_p1 < -200.0) & (~p1_in_geometric_wake)
        p2_valid = numpy.isfinite(vx_p2) & numpy.isfinite(ne_p2) & (ne_p2 > 0.5) & (vx_p2 < -200.0) & (~p2_in_geometric_wake)

        # 2b. Optional cross-check against OMNI's own (independently measured) Vx -- see
        # omni_velocity_consistency_check docstring. A probe's own quality flags/spacecraft
        # potential do not reliably catch a photoelectron-contaminated (systematically too-low)
        # bulk velocity; comparing directly against an independent reference does. A point where
        # OMNI itself is unavailable is never penalized -- unverifiable, not invalid.
        if self.omni_velocity_consistency_check:
            omni_finite = numpy.isfinite(vx_omni_merged)
            p1_deviation_ok = ~omni_finite | (numpy.abs(vx_p1 - vx_omni_merged) <= self.omni_velocity_max_deviation_kms)
            p2_deviation_ok = ~omni_finite | (numpy.abs(vx_p2 - vx_omni_merged) <= self.omni_velocity_max_deviation_kms)
            n_p1_rejected = int((p1_valid & ~p1_deviation_ok).sum())
            n_p2_rejected = int((p2_valid & ~p2_deviation_ok).sum())
            if n_p1_rejected > 0 or n_p2_rejected > 0:
                print(f"  omni_velocity_consistency_check: rejecting P1 at {n_p1_rejected} pt(s), "
                      f"P2 at {n_p2_rejected} pt(s) for deviating from OMNI Vx by more than "
                      f"{self.omni_velocity_max_deviation_kms:.0f} km/s")
            p1_valid = p1_valid & p1_deviation_ok
            p2_valid = p2_valid & p2_deviation_ok

        # 3. Calculate absolute 3D distance from the center of the Moon (Lunar Altitude)
        r_3d_sse_p1 = numpy.sqrt(sse_x_p1**2 + sse_y_p1**2 + sse_z_p1**2)
        r_3d_sse_p2 = numpy.sqrt(sse_x_p2**2 + sse_y_p2**2 + sse_z_p2**2)

        # 4. Near-Moon Nightside Flank Sheath Penalty
        # Heavily penalize any probe sitting within 3.0 RE of the Moon on the nightside flank edge
        p1_flank_sheath_penalty = numpy.where((sse_x_p1 < -1.0) & (r_3d_sse_p1 < 2.0), 10.0, 0.0)
        p2_flank_sheath_penalty = numpy.where((sse_x_p2 < -1.0) & (r_3d_sse_p2 < 2.0), 10.0, 0.0)

        # 5. Premium Flag '0' Tier Bonus
        p1_quality_bonus = numpy.where(p1_peem_qual_grid == 0, 2.0, 0.0)
        p2_quality_bonus = numpy.where(p2_peem_qual_grid == 0, 2.0, 0.0)

        # 6. Score: prefer whichever probe is farther from the Sun-Moon line, penalized near
        # the Moon on the nightside flank, bonused for a nominal (0) quality flag.
        score_p1 = r_perp_sse_p1 - p1_flank_sheath_penalty + p1_quality_bonus
        score_p2 = r_perp_sse_p2 - p2_flank_sheath_penalty + p2_quality_bonus

        # 6b. Internal (ARTEMIS-only, no OMNI/WIND dependency) mutual-consistency override.
        # The geometric score above has no way to know a probe's own velocity moment is wrong --
        # confirmed against a real event: P1 read Vx ~40% too low for 90+ minutes (photoelectron
        # contamination diluting the density-weighted bulk velocity) while P2 stayed accurate,
        # and neither probe's own quality flag nor spacecraft potential cleanly separated good
        # from bad samples enough to filter on directly (see omni_velocity_consistency_check's
        # docstring for why an EXTERNAL reference isn't the right primary tool either -- P1/P2
        # exist precisely to see real local structure OMNI/WIND can miss, so a single external
        # disagreement shouldn't disqualify a probe). What IS internally checkable: P1 and P2 are
        # close enough (both within ~tens of RE of the Moon) that a large, SUSTAINED disagreement
        # between them -- not a brief one, which could be real local structure moving past one
        # probe before the other -- means at least one of them is currently wrong. When that
        # happens and both are otherwise "valid", break the tie toward P2: the same investigation
        # found P2 routinely achieves a genuinely clean (qual=0, Ne/Ni<2) electron density
        # reading, while P1 did not do so even once in the comparable window -- a real, if
        # imperfectly-predictive, asymmetry in which probe's contamination is currently better
        # controlled.
        if self.p1p2_disagreement_check:
            both_valid = p1_valid & p2_valid
            vx_disagreement = numpy.abs(vx_p1 - vx_p2)
            large_disagreement = both_valid & (vx_disagreement > self.p1p2_disagreement_max_kms)
            # Keep only runs of sustained disagreement at least min_sustained_sec long -- same
            # edge-detection pattern as the "ARTEMIS BURST ERASER" below, applied to a boolean
            # mask instead of a source-id array.
            sustained_disagreement = numpy.zeros(len(common_times), dtype=bool)
            run_edges = numpy.diff(numpy.concatenate(([0], large_disagreement.astype(int), [0])))
            run_starts = numpy.where(run_edges == 1)[0]
            run_ends = numpy.where(run_edges == -1)[0]
            for rs, re_ in zip(run_starts, run_ends):
                if (common_times[re_ - 1] - common_times[rs]) >= self.p1p2_disagreement_min_sustained_sec:
                    sustained_disagreement[rs:re_] = True
            n_sustained = int(sustained_disagreement.sum())
            if n_sustained > 0:
                print(f"  p1p2_disagreement_check: {n_sustained} pt(s) where P1/P2 Vx sustainedly "
                      f"disagree by more than {self.p1p2_disagreement_max_kms:.0f} km/s -- "
                      f"defaulting to P2 there")
        else:
            sustained_disagreement = numpy.zeros(len(common_times), dtype=bool)

        # 7. Execution Matrix
        # Defer entirely to the physical score rankings, bypassing fragile velocity vector checks
        # -- except where 6b overrides toward P2 during a confirmed sustained disagreement.
        p1_preferred = (score_p1 >= score_p2) & ~sustained_disagreement

        src_vx_filled = numpy.zeros(len(common_times), dtype=int)
        src_vx_filled[p1_preferred & p1_valid] = 1
        src_vx_filled[(~p1_preferred) & p2_valid] = 2
        src_vx_filled[(src_vx_filled == 0) & p1_valid] = 1
        src_vx_filled[(src_vx_filled == 0) & p2_valid] = 2

        # ARTEMIS BURST ERASER (15-Minute Minimum Dwell Time)
        # A run containing a confirmed 6b disagreement override is exempt, regardless of its
        # duration -- otherwise a bad-P1 stretch between p1p2_disagreement_min_sustained_sec
        # (default 600s) and min_artemis_burst_seconds (900s) gets correctly switched to P2 by
        # 6b, then silently reverted straight back to the known-bad P1 value by this eraser a
        # few lines later, since it has no knowledge the short run was a deliberate quality
        # override rather than an ordinary geometric switch. Confirmed as the mechanism behind
        # a real event where the P2 fallback still let a low-biased P1 Vx through.
        min_artemis_burst_seconds = 900.0
        edges = numpy.diff(numpy.concatenate(([0], src_vx_filled, [0])))
        burst_starts = numpy.where(edges != 0)[0]
        for i in range(len(burst_starts) - 1):
            s, e = burst_starts[i], burst_starts[i+1]
            if src_vx_filled[s] in [1, 2]:
                if sustained_disagreement[s:e].any():
                    continue
                if (common_times[e - 1] - common_times[s]) < min_artemis_burst_seconds:
                    left_id = src_vx_filled[s - 1] if s > 0 else 0
                    right_id = src_vx_filled[e] if e < len(src_vx_filled) else 0
                    if left_id == right_id and left_id != 0: src_vx_filled[s:e] = left_id
                    elif left_id != 0: src_vx_filled[s:e] = left_id
                    elif right_id != 0: src_vx_filled[s:e] = right_id

        # LAYERED MERGING FUNCTION
        def merge_using_source(arr_p1, arr_p2, src):
            out = numpy.full_like(arr_p1, numpy.nan)
            out[src == 1] = arr_p1[src == 1]
            out[src == 2] = arr_p2[src == 2]
            out = interp_finite(common_times, common_times, out, max_gap_seconds=900.0)
            bad = numpy.isnan(out)
            out[bad & numpy.isfinite(arr_p1)] = arr_p1[bad & numpy.isfinite(arr_p1)]
            bad = numpy.isnan(out)
            out[bad & numpy.isfinite(arr_p2)] = arr_p2[bad & numpy.isfinite(arr_p2)]
            if numpy.any(numpy.isnan(out)):
                out = interp_finite(common_times, common_times, out, max_gap_seconds=numpy.inf)
            return out

        # ===== COMPILING OUTPUTS IN GSM COORDINATES =====
        vx_merged = merge_using_source(vx_p1, vx_p2, src_vx_filled)
        vy_merged = merge_using_source(vy_p1, vy_p2, src_vx_filled)
        vz_merged = merge_using_source(vz_p1, vz_p2, src_vx_filled)
        bx_merged = merge_using_source(bx_p1, bx_p2, src_vx_filled)
        by_merged = merge_using_source(by_p1, by_p2, src_vx_filled)
        bz_merged = merge_using_source(bz_p1, bz_p2, src_vx_filled)
        ne_merged = merge_using_source(ne_p1, ne_p2, src_vx_filled)
        te_merged = merge_using_source(te_p1, te_p2, src_vx_filled)
        
        n_p1, n_p2 = numpy.sum(src_vx_filled == 1), numpy.sum(src_vx_filled == 2)
        n_sw = numpy.sum(src_vx_filled[1:] != src_vx_filled[:-1])
        print(f"P1 used: {n_p1} pts ({100*n_p1/len(common_times):.1f}%) | P2 used: {n_p2} pts ({100*n_p2/len(common_times):.1f}%)")
        print(f"Switch count (Direct SSE Trajectory-lock): {n_sw}")
        
        ae_merged = interp_finite(common_times, omni_time_delta, ae)
        al_merged = interp_finite(common_times, omni_time_delta, al)
        au_merged = interp_finite(common_times, omni_time_delta, au)
        symh_merged = interp_finite(common_times, omni_time_delta, symh)
        
        # Reference planes positions remain in GSM format for downstream simulation compatibility
        xBS = numpy.full(len(common_times), float(target_x))
        yBS = merge_using_source(y_p1_gsm, y_p2_gsm, src_vx_filled)
        zBS = merge_using_source(z_p1_gsm, z_p2_gsm, src_vx_filled)

        # 'Temperature' is populated from whichever source self.temperature_source selects
        # (see __init__); 'Temperature_Instrument' always carries the P1/P2 instrument-merged
        # value regardless of that choice, so it's available either way.
        te_primary = te_omni_merged if self.temperature_source == 'omni' else te_merged

        # Build output rows
        rows = []
        for i in range(len(common_times)):
            rows.append([
                common_times[i] / 60.0, bx_merged[i], by_merged[i], bz_merged[i],
                vx_merged[i], vy_merged[i], vz_merged[i], ne_merged[i],
                te_primary[i],
                ae_merged[i], al_merged[i], au_merged[i], symh_merged[i], xBS[i], yBS[i], zBS[i],
                te_merged[i]
            ])

        datanames = ['Time', 'Bx', 'By', 'Bz', 'Vx', 'Vy', 'Vz', 'n', 'Temperature', 'AE', 'AL', 'AU', 'SYMH', 'BowShockX', 'BowShockY', 'BowShockZ', 'Temperature_Instrument']
        times = [t0 + datetime.timedelta(seconds=float(sec)) for sec in common_times]
        
        metadata = {
            'spacecraft_source': src_vx_filled, 'spacecraft_usage_p1': float(n_p1), 'spacecraft_usage_p2': float(n_p2),
            'source_switch_sustain_seconds': 0.0, 'source_switch_hold_seconds': 0.0, 'source_switch_prebuffer_seconds': 900.0,
            'density_scaling_p1': float(scale_p1), 'density_scaling_p2': float(scale_p2),
            'temperature_fit_method': self.temperature_fit_method,
            'temperature_fit_p1': temp_fit_p1, 'temperature_fit_p2': temp_fit_p2,
            'propagation_target_x': float(target_x)
        }
        return (t0, times, rows, datanames, metadata)

    def __appendMetaData(self, startDate, t0, t1, readdata_metadata=None):
        """
        Add standard metadata to the data dictionary.

        Args:
            startDate (datetime): The start date of the data.
            t0 (datetime): The start time of the data range.
            t1 (datetime): The end time of the data range.
            readdata_metadata (dict, optional): Metadata from __readData including spacecraft info.

        Returns:
            None
        """
        metadata = {
            'Model': 'ARTEMIS (Dual-Spacecraft)',
            'Source': 'THEMIS (ARTEMIS P1+P2), OMNI (T, AE, AL, AU, SYM_H), 1-second interpolation',
            'Date processed': datetime.datetime.now(),
            'Start date': startDate,
            'Processing': 'Dual-spacecraft merging with continuity-first switching, propagation to common downstream point'
        }
        
        # Add processing metadata from __readData
        if readdata_metadata:
            metadata.update(readdata_metadata)
        
        self.data.append(key='meta', name='Metadata for ARTEMIS Solar Wind data', units='n/a', data=metadata)

    def _storeDataDict(self, dates, dataArray, hasBeenInterpolated):
        """
        Populate self.data TimeSeries object with the 2D dataArray.

        Args:
            dates (list): List of datetime objects.
            dataArray (numpy.ndarray): 2D array of solar wind data.
            hasBeenInterpolated (numpy.ndarray): Boolean array tracking interpolated points.

        Returns:
            None
        """

        #self._gsm2sm(dates, dataArray)

        self.data.append('time_min', 'Time (Seconds since start)', 'sec', dataArray[:,0])

        # Magnetic field
        self.data.append('bx', 'Bx (gsm)', r'$\mathrm{nT}$', dataArray[:,1])
        self.data.append('isBxInterped', 'Is index i of By interpolated from bad data?', r'$\mathrm{boolean}$', hasBeenInterpolated[:,0])
        
        self.data.append('by', 'By (gsm)', r'$\mathrm{nT}$', dataArray[:,2])
        self.data.append('isByInterped', 'Is index i of By interpolated from bad data?', r'$\mathrm{boolean}$', hasBeenInterpolated[:,1])

        self.data.append('bz', 'Bz (gsm)', r'$\mathrm{nT}$', dataArray[:,3])
        self.data.append('isBzInterped', 'Is index i of Bz interpolated from bad data?', r'$\mathrm{boolean}$', hasBeenInterpolated[:,2])

        # Velocity
        self.data.append('vx', 'Vx (gsm)', r'$\mathrm{km/s}$', dataArray[:,4])
        self.data.append('isVxInterped', 'Is index i of Vx interpolated from bad data?', r'$\mathrm{boolean}$', hasBeenInterpolated[:,3])

        self.data.append('vy', 'Vy (gsm)', r'$\mathrm{km/s}$', dataArray[:,5])
        self.data.append('isVyInterped', 'Is index i of Vy interpolated from bad data?', r'$\mathrm{boolean}$', hasBeenInterpolated[:,4])

        self.data.append('vz', 'Vz (gsm)', r'$\mathrm{km/s}$', dataArray[:,6])
        self.data.append('isVzInterped', 'Is index i of Vz interpolated from bad data?', r'$\mathrm{boolean}$', hasBeenInterpolated[:,5])

        # Density
        self.data.append('n', 'Density', r'$\mathrm{1/cm^3}$', dataArray[:,7])
        self.data.append('isNInterped', 'Is index i of N interpolated from bad data?', r'$\mathrm{boolean}$', hasBeenInterpolated[:,6])

        # Temperature
        self.data.append('t', 'Temperature', r'$\mathrm{kK}$', dataArray[:,8]*1e-3)
        self.data.append('isTInterped', 'Is index i of T interpolated from bad data?', r'$\mathrm{boolean}$', hasBeenInterpolated[:,7])

        # Activity Indices
        self.data.append('ae', 'AE-Index', r'$\mathrm{nT}$', dataArray[:,9])
        self.data.append('isAeInterped', 'Is index i of N interpolated from bad data?', r'$\mathrm{boolean}$', hasBeenInterpolated[:,8])

        self.data.append('al', 'AL-Index', r'$\mathrm{nT}$', dataArray[:,10])
        self.data.append('isAlInterped', 'Is index i of N interpolated from bad data?', r'$\mathrm{boolean}$', hasBeenInterpolated[:,9])

        self.data.append('au', 'AU-Index', r'$\mathrm{nT}$', dataArray[:,11])
        self.data.append('isAuInterped', 'Is index i of N interpolated from bad data?', r'$\mathrm{boolean}$', hasBeenInterpolated[:,10])

        self.data.append('symh', 'SYM/H', r'$\mathrm{nT}$', dataArray[:,12])
        self.data.append('isSymHInterped', 'Is index i of N interpolated from bad data?', r'$\mathrm{boolean}$', hasBeenInterpolated[:,11])
        
        # Bowshock Location
        self.data.append('xBS', 'BowShockX (gsm)', r'$\mathrm{RE}$', dataArray[:,13])
        self.data.append('isxBSInterped', 'Is index i of N interpolated from bad data?', r'$\mathrm{boolean}$', hasBeenInterpolated[:,12])

        self.data.append('yBS', 'BowShockY (gsm)', r'$\mathrm{RE}$', dataArray[:,14])
        self.data.append('isyBSInterped', 'Is index i of N interpolated from bad data?', r'$\mathrm{boolean}$', hasBeenInterpolated[:,13])

        self.data.append('zBS', 'BowShockZ (gsm)', r'$\mathrm{RE}$', dataArray[:,15])
        self.data.append('iszBSInterped', 'Is index i of N interpolated from bad data?', r'$\mathrm{boolean}$', hasBeenInterpolated[:,14]) 
    
