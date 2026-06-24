# Standard modules
import datetime
import sys
import time
import numpy
import numpy as np
import kaipy.transform
from cdasws import CdasWs
from kaipy.solarWind.OMNI import OMNI
from kaipy.solarWind.SolarWind import SolarWind
from kaipy.kdefs import *
from scipy.signal import medfilt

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

    def __init__(self, t0=None, t1=None, doFilter=False, sigmaVal=3.0, spacecraft=None):
        """
        Initialize the ARTEMIS class.

        Args:
            trange (list, optional): Time range [start, end] in format ['YYYY-MM-DD', 'YYYY-MM-DD']. Defaults to None.
            doFilter (bool, optional): Flag indicating whether to apply filtering. Defaults to False.
            sigmaVal (float, optional): The value of sigma for filtering. Defaults to 3.0.
            spacecraft (str, optional): Spacecraft for bowshock position. Defaults to 'ARTEMIS_P2'.
        """
        SolarWind.__init__(self)

        self.filter = doFilter
        self.sigma = sigmaVal
        self.spacecraft = spacecraft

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

    def __get_position(self, dataset, var_name, start_time_str, end_time_str):
        """
        Retrieve spacecraft position data from CDAWeb in Earth radii (RE).

        Args:
            dataset (str): CDAWeb dataset name.
            var_name (str): Variable name for position data.
            start_time_str (str): Start time in format 'YYYY-MM-DDTHH:MM:SSZ'.
            end_time_str (str): End time in format 'YYYY-MM-DDTHH:MM:SSZ'.

        Returns:
            tuple: (times, x, y, z) where times is a list of datetime objects and x, y, z are position arrays in RE.
        """
        cdas = CdasWs()
        status, result = self.__cdas_get_data(cdas, dataset, [var_name], start_time_str, end_time_str)
        if not result:
            raise ValueError(f"No data found for {dataset}")

        time_key = 'Epoch' if 'Epoch' in result.keys() else 'Epoch_state'
        t = result[time_key]
        pos = result[var_name]

        # Convert position from km to RE if necessary
        if numpy.any(pos[:, 0] > 1000):
            pos = pos / 6371  # km to RE

        return t, pos[:, 0], pos[:, 1], pos[:, 2]

    def __select_spacecraft(self, start_time_str, end_time_str, spacecrafts):
        """
        Select ARTEMIS B or C based on which has the larger average X position (RE) in GSE coordinates.

        Args:
            start_time_str (str): Start time in format 'YYYY-MM-DDTHH:MM:SSZ'.
            end_time_str (str): End time in format 'YYYY-MM-DDTHH:MM:SSZ'.

        Returns:
            str: Selected spacecraft ('ARTEMIS_P1' for B, 'ARTEMIS_P2' for C).
        """
        x_means = {}
        y_means = {}
        for name, (dataset, var_name, letter) in spacecrafts.items():
            try:
                _, x, y, _ = self.__get_position(dataset, var_name, start_time_str, end_time_str)
                x_means[name] = numpy.nanmean(x)
                y_means[name] = numpy.nanmean(y)
            except Exception as e:
                print(f"Failed to get position for {name}: {e}")
                x_means[name] = -numpy.inf
                y_means[name] = 0.0
        selected = min(x_means, key=x_means.get)
        mean_x = x_means[selected]
        mean_y = y_means[selected]
        # Calculate MLT (in hours)
        angle_rad = numpy.arctan2(mean_y, mean_x)
        mlt = (angle_rad * 12 / numpy.pi) + 12
        R = numpy.sqrt(mean_x**2 + mean_y**2)
        print(f"Selected spacecraft: {selected} (Mean X: {mean_x:.2f} RE, Mean Y: {mean_y:.2f} RE, MLT: {mlt:.2f})")
        if not (6 <= mlt <= 18):
            print(f"ERROR: Selected spacecraft {selected} is not in the solar wind (MLT={mlt:.2f} not in [6, 18])")
            sys.exit(1)
        return selected

    def __get_spacecraft_mlt(self, x, y):
        """Calculate MLT (0-24) from GSE X,Y position."""
        angle_rad = numpy.arctan2(y, x)
        mlt = (angle_rad * 12 / numpy.pi) + 12
        return mlt % 24

    def __evaluate_spacecraft_position(self, x, y):
        """
        Evaluate if spacecraft is in good position (dayside/flank, not in lunar wake).
        Returns True if MLT is in [6, 18] (good solar wind position).
        """
        mlt = self.__get_spacecraft_mlt(x, y)
        return 6 <= mlt <= 18

    def __merge_dual_spacecraft_data(self, data_p1, data_p2, x_p1, y_p1, x_p2, y_p2, time_p1, time_p2):
        """
        Merge data from two spacecraft using continuity preference and position quality.
        
        Strategy:
        - Prefer staying with current spacecraft (continuity)
        - Switch only if current spacecraft has bad data AND other has good data
        - Position preference: favor spacecraft in MLT [6,18]
        
        Returns:
            tuple: (merged_data, spacecraft_source) where spacecraft_source indicates which spacecraft was used at each point
        """
        n_times = len(time_p1)
        merged_data = numpy.full_like(data_p1, numpy.nan)
        spacecraft_source = numpy.zeros(n_times, dtype=int)  # 1 for P1, 2 for P2
        
        current_spacecraft = 1  # Start with P1
        
        for i in range(n_times):
            # Check data quality
            p1_valid = not numpy.isnan(data_p1[i])
            p2_valid = not numpy.isnan(data_p2[i])
            
            # Check position quality (MLT)
            p1_in_sw = self.__evaluate_spacecraft_position(x_p1[i], y_p1[i]) if not numpy.isnan(x_p1[i]) else False
            p2_in_sw = self.__evaluate_spacecraft_position(x_p2[i], y_p2[i]) if not numpy.isnan(x_p2[i]) else False
            
            # Decision logic with continuity preference
            if current_spacecraft == 1:
                # Currently on P1
                if p1_valid and p1_in_sw:
                    # P1 is still good, stay with it
                    merged_data[i] = data_p1[i]
                    spacecraft_source[i] = 1
                elif p2_valid and p2_in_sw:
                    # P1 failed, switch to P2 if good
                    merged_data[i] = data_p2[i]
                    spacecraft_source[i] = 2
                    current_spacecraft = 2
                elif p1_valid:
                    # P1 still has data, use it even if not in SW
                    merged_data[i] = data_p1[i]
                    spacecraft_source[i] = 1
                elif p2_valid:
                    # Fall back to P2
                    merged_data[i] = data_p2[i]
                    spacecraft_source[i] = 2
                    current_spacecraft = 2
            else:
                # Currently on P2
                if p2_valid and p2_in_sw:
                    # P2 is still good, stay with it
                    merged_data[i] = data_p2[i]
                    spacecraft_source[i] = 2
                elif p1_valid and p1_in_sw:
                    # P2 failed, switch to P1 if good
                    merged_data[i] = data_p1[i]
                    spacecraft_source[i] = 1
                    current_spacecraft = 1
                elif p2_valid:
                    # P2 still has data, use it even if not in SW
                    merged_data[i] = data_p2[i]
                    spacecraft_source[i] = 2
                elif p1_valid:
                    # Fall back to P1
                    merged_data[i] = data_p1[i]
                    spacecraft_source[i] = 1
                    current_spacecraft = 1
        
        return merged_data, spacecraft_source
    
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
        def calculate_propagation_delay(pos_x, pos_time, vel_x, vel_time, target_x, t0):
            vel_time_delta = numpy.array([(dt - t0).total_seconds() for dt in vel_time])
            pos_time_delta = numpy.array([(dt - t0).total_seconds() for dt in pos_time])
            x_at_vel_time = numpy.interp(vel_time_delta, pos_time_delta, pos_x)
            distance_km = (target_x - x_at_vel_time) * 6371.0
            propagation_delay = distance_km / vel_x
            return vel_time_delta + propagation_delay, vel_time_delta
        
        pos_x_p1 = data_p1['pos_xyz'][:, 0]
        pos_x_p2 = data_p2['pos_xyz'][:, 0]
        
        shifted_time_p1, vel_time_delta_p1 = calculate_propagation_delay(pos_x_p1, data_p1['pos_time'], data_p1['vel'][:, 0], data_p1['peem_time'], target_x, t0)
        shifted_time_p2, vel_time_delta_p2 = calculate_propagation_delay(pos_x_p2, data_p2['pos_time'], data_p2['vel'][:, 0], data_p2['peem_time'], target_x, t0)
        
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
        pos_time_delta_p1 = numpy.array([(dt - t0).total_seconds() for dt in data_p1['pos_time']])
        pos_time_delta_p2 = numpy.array([(dt - t0).total_seconds() for dt in data_p2['pos_time']])

        # Convert eV to Kelvin
        temp_p1_k = total_t_p1 * 11604.0
        temp_p2_k = total_t_p2 * 11604.0

        # Grid the instrument temperatures onto the common timeline
        te_p1_grid = interp_finite(common_times, peim_time_delta_p1, temp_p1_k)
        te_p2_grid = interp_finite(common_times, peim_time_delta_p2, temp_p2_k)

        # ---- SELF-CONTAINED SEQUENCING TIEBREAKER ----
        # Extract direct 3D distances from the Moon to use as an independent local tiebreaker
        r_p1_x = interp_finite(common_times, pos_time_delta_p1, data_p1['pos_xyz_sse'][:, 0])
        r_p1_y = interp_finite(common_times, pos_time_delta_p1, data_p1['pos_xyz_sse'][:, 1])
        r_p1_z = interp_finite(common_times, pos_time_delta_p1, data_p1['pos_xyz_sse'][:, 2])
        r_3d_p1 = numpy.sqrt(r_p1_x**2 + r_p1_y**2 + r_p1_z**2)

        r_p2_x = interp_finite(common_times, pos_time_delta_p2, data_p2['pos_xyz_sse'][:, 0])
        r_p2_y = interp_finite(common_times, pos_time_delta_p2, data_p2['pos_xyz_sse'][:, 1])
        r_p2_z = interp_finite(common_times, pos_time_delta_p2, data_p2['pos_xyz_sse'][:, 2])
        r_3d_p2 = numpy.sqrt(r_p2_x**2 + r_p2_y**2 + r_p2_z**2)

        # Fallback vectors for unallocated/NaN coordinates
        r_3d_p1[numpy.isnan(r_3d_p1)] = 0.0
        r_3d_p2[numpy.isnan(r_3d_p2)] = 0.0

        # Merge on-the-fly: Defer to whichever probe is further from the lunar perturbation center
        te_instrument_merged = numpy.where(r_3d_p1 >= r_3d_p2, te_p1_grid, te_p2_grid)
        
        # Cross-probe nan cleanups
        p1_nan = numpy.isnan(te_instrument_merged) & numpy.isfinite(te_p1_grid)
        te_instrument_merged[p1_nan] = te_p1_grid[p1_nan]
        
        p2_nan = numpy.isnan(te_instrument_merged) & numpy.isfinite(te_p2_grid)
        te_instrument_merged[p2_nan] = te_p2_grid[p2_nan]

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
            
        # Extract the OMNI timeline array (seconds relative to t0)
        # Note: If omni_time_delta wasn't calculated above, build it here:
        omni_time_delta = numpy.array([(dt - t0).total_seconds() for dt in fOMNI['Epoch']])

        # Ensure we have continuous, non-NaN arrays for the shift math
        vx_omni_clean = clean_omni_series(fOMNI['Vx'], 2000.0)
        bsn_x_clean = clean_omni_series(fOMNI['BSN_x'], 300.0)
        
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

        # ===== DENSITY SCALING =====
        print(f"\n=== DENSITY SCALING ===")
        def calc_density_scaling(themis_ne, peem_time_delta, omni_time_delta, oden):
            ne_interp = numpy.interp(omni_time_delta, peem_time_delta, themis_ne)
            valid = (oden > 0) & (oden < 999.0) & ~numpy.isnan(ne_interp)
            return numpy.nanmean(oden[valid]) / numpy.nanmean(ne_interp[valid]) if numpy.sum(valid) > 0 else 1.0
        
        peem_time_delta_p1 = numpy.array([(dt - t0).total_seconds() for dt in data_p1['peem_time']])
        peem_time_delta_p2 = numpy.array([(dt - t0).total_seconds() for dt in data_p2['peem_time']])
        scale_p1 = calc_density_scaling(data_p1['density'], peem_time_delta_p1, omni_time_delta, oden)
        scale_p2 = calc_density_scaling(data_p2['density'], peem_time_delta_p2, omni_time_delta, oden)
        data_p1['density'] *= scale_p1
        data_p2['density'] *= scale_p2
        
        # ===== INTERPOLATE CHANNELS TO TIMELINE =====
        print(f"\n=== INTERPOLATION TO COMMON GRID ===")
        fgm_time_delta_p1 = numpy.array([(dt - t0).total_seconds() for dt in data_p1['fgm_time']])
        fgm_time_delta_p2 = numpy.array([(dt - t0).total_seconds() for dt in data_p2['fgm_time']])
        fgm_time_p1_shifted = fgm_time_delta_p1 + shifted_time_p1[0] - vel_time_delta_p1[0]
        fgm_time_p2_shifted = fgm_time_delta_p2 + shifted_time_p2[0] - vel_time_delta_p2[0]
        
        # Dynamic tracking fields in GSM for final merge array
        bx_p1 = interp_finite(common_times, fgm_time_p1_shifted, data_p1['B'][:, 0])
        by_p1 = interp_finite(common_times, fgm_time_p1_shifted, data_p1['B'][:, 1])
        bz_p1 = interp_finite(common_times, fgm_time_p1_shifted, data_p1['B'][:, 2])
        vx_p1 = interp_finite(common_times, shifted_time_p1, data_p1['vel'][:, 0])
        vy_p1 = interp_finite(common_times, shifted_time_p1, data_p1['vel'][:, 1])
        vz_p1 = interp_finite(common_times, shifted_time_p1, data_p1['vel'][:, 2])
        ne_p1 = interp_finite(common_times, shifted_time_p1, data_p1['density'])
        #te_p1 = interp_finite(common_times, peim_time_delta_p1 + shifted_time_p1[0] - vel_time_delta_p1[0], temp_p1_new)
        
        bx_p2 = interp_finite(common_times, fgm_time_p2_shifted, data_p2['B'][:, 0])
        by_p2 = interp_finite(common_times, fgm_time_p2_shifted, data_p2['B'][:, 1])
        bz_p2 = interp_finite(common_times, fgm_time_p2_shifted, data_p2['B'][:, 2])
        vx_p2 = interp_finite(common_times, shifted_time_p2, data_p2['vel'][:, 0])
        vy_p2 = interp_finite(common_times, shifted_time_p2, data_p2['vel'][:, 1])
        vz_p2 = interp_finite(common_times, shifted_time_p2, data_p2['vel'][:, 2])
        ne_p2 = interp_finite(common_times, shifted_time_p2, data_p2['density'])
        #te_p2 = interp_finite(common_times, peim_time_delta_p2 + shifted_time_p2[0] - vel_time_delta_p2[0], temp_p2_new)

        # ===== INTERPOLATION TO COMMON GRID (Temperature Segment) =====
        te_p1 = te_p1_grid
        te_p2 = te_p2_grid
        
        pos_time_p1_shifted = pos_time_delta_p1 + shifted_time_p1[0] - vel_time_delta_p1[0]
        pos_time_p2_shifted = pos_time_delta_p2 + shifted_time_p2[0] - vel_time_delta_p2[0]
        
        # Raw orbital GSE coordinates (used as a fallback tracker if direct SSE fails)
        x_p1_gse = interp_finite(common_times, pos_time_p1_shifted, data_p1['pos_xyz_gse'][:, 0])
        x_p2_gse = interp_finite(common_times, pos_time_p2_shifted, data_p2['pos_xyz_gse'][:, 0])

        # Base GSM coordinates for final spatial position outputs
        x_p1_gsm = interp_finite(common_times, pos_time_p1_shifted, data_p1['pos_xyz'][:, 0])
        y_p1_gsm = interp_finite(common_times, pos_time_p1_shifted, data_p1['pos_xyz'][:, 1])
        z_p1_gsm = interp_finite(common_times, pos_time_p1_shifted, data_p1['pos_xyz'][:, 2])
        x_p2_gsm = interp_finite(common_times, pos_time_p2_shifted, data_p2['pos_xyz'][:, 0])
        y_p2_gsm = interp_finite(common_times, pos_time_p2_shifted, data_p2['pos_xyz'][:, 1])
        z_p2_gsm = interp_finite(common_times, pos_time_p2_shifted, data_p2['pos_xyz'][:, 2])

        # Interpolate quality flags to the common timeline ----
        p1_peem_qual_grid = interp_finite(common_times, shifted_time_p1, data_p1['peem_qual'])
        p2_peem_qual_grid = interp_finite(common_times, shifted_time_p2, data_p2['peem_qual'])
        # -------------------------------------------------------------------

        # Direct SSE grids from state tracks
        sse_x_p1 = interp_finite(common_times, pos_time_p1_shifted, data_p1['pos_xyz_sse'][:, 0])
        sse_y_p1 = interp_finite(common_times, pos_time_p1_shifted, data_p1['pos_xyz_sse'][:, 1])
        sse_z_p1 = interp_finite(common_times, pos_time_p1_shifted, data_p1['pos_xyz_sse'][:, 2])
        
        sse_x_p2 = interp_finite(common_times, pos_time_p2_shifted, data_p2['pos_xyz_sse'][:, 0])
        sse_y_p2 = interp_finite(common_times, pos_time_p2_shifted, data_p2['pos_xyz_sse'][:, 1])
        sse_z_p2 = interp_finite(common_times, pos_time_p2_shifted, data_p2['pos_xyz_sse'][:, 2])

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

        # 1. Dynamic lunar shadow cavity cylinder veto setup
        R_moon_RE = 1737.4 / 6371.0  # ~0.2727 RE
        #p1_in_geometric_wake = (sse_x_p1 < -1.0) #& (r_perp_sse_p1 <= R_moon_RE*0.5)
        #p2_in_geometric_wake = (sse_x_p2 < -1.0) #& (r_perp_sse_p2 <= R_moon_RE*0.5)
        p1_in_geometric_wake = (r_perp_sse_p1 <= 1.5)
        p2_in_geometric_wake = (r_perp_sse_p2 <= 1.5)

        # 2. Plasma & Shadow Validity Check
        p1_valid = numpy.isfinite(vx_p1) & numpy.isfinite(ne_p1) & (ne_p1 > 0.5) & (vx_p1 < -200.0) & (~p1_in_geometric_wake)
        p2_valid = numpy.isfinite(vx_p2) & numpy.isfinite(ne_p2) & (ne_p2 > 0.5) & (vx_p2 < -200.0) & (~p2_in_geometric_wake)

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

        # 6. Comprehensive Comprehensive Score Compilation
        # Positive Sunward exposure (sse_x) | Flank expansion penalty (r_perp) | Near-Moon Sheath Penalty (-) | Tier Bonus (+)
        #score_p1 = sse_x_p1 - (0.5 * r_perp_sse_p1) - p1_flank_sheath_penalty + p1_quality_bonus
        #score_p2 = sse_x_p2 - (0.5 * r_perp_sse_p2) - p2_flank_sheath_penalty + p2_quality_bonus

        score_p1 = r_perp_sse_p1 - p1_flank_sheath_penalty + p1_quality_bonus
        score_p2 = r_perp_sse_p2 - p2_flank_sheath_penalty + p2_quality_bonus

        # 7. Execution Matrix
        # Defer entirely to the physical score rankings, bypassing fragile velocity vector checks
        p1_preferred = (score_p1 >= score_p2)

        src_vx_filled = numpy.zeros(len(common_times), dtype=int)
        src_vx_filled[p1_preferred & p1_valid] = 1
        src_vx_filled[(~p1_preferred) & p2_valid] = 2
        src_vx_filled[(src_vx_filled == 0) & p1_valid] = 1
        src_vx_filled[(src_vx_filled == 0) & p2_valid] = 2

        # ARTEMIS BURST ERASER (15-Minute Minimum Dwell Time)
        min_artemis_burst_seconds = 900.0  
        edges = numpy.diff(numpy.concatenate(([0], src_vx_filled, [0])))
        burst_starts = numpy.where(edges != 0)[0]
        for i in range(len(burst_starts) - 1):
            s, e = burst_starts[i], burst_starts[i+1]
            if src_vx_filled[s] in [1, 2]:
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
        
        a_fit, b0_fit, b1_fit = 0.0, 1.0, 0.0
        ae_merged = interp_finite(common_times, omni_time_delta, ae)
        al_merged = interp_finite(common_times, omni_time_delta, al)
        au_merged = interp_finite(common_times, omni_time_delta, au)
        symh_merged = interp_finite(common_times, omni_time_delta, symh)
        
        # Reference planes positions remain in GSM format for downstream simulation compatibility
        xBS = numpy.full(len(common_times), float(target_x))
        yBS = merge_using_source(y_p1_gsm, y_p2_gsm, src_vx_filled)
        zBS = merge_using_source(z_p1_gsm, z_p2_gsm, src_vx_filled)

        # Build output rows
        rows = []
        for i in range(len(common_times)):
            rows.append([
                common_times[i] / 60.0, bx_merged[i], by_merged[i], bz_merged[i],
                vx_merged[i], vy_merged[i], vz_merged[i], ne_merged[i], 
                #te_omni_merged[i],        # Column 8: Clean Shifted OMNI Temperature
                te_instrument_merged[i],
                ae_merged[i], al_merged[i], au_merged[i], symh_merged[i], xBS[i], yBS[i], zBS[i],
                #te_instrument_merged[i]  # Column 16: Future Use Spacecraft Trace
                te_omni_merged[i]
            ])

        datanames = ['Time', 'Bx', 'By', 'Bz', 'Vx', 'Vy', 'Vz', 'n', 'Temperature', 'AE', 'AL', 'AU', 'SYMH', 'BowShockX', 'BowShockY', 'BowShockZ', 'Temperature_Instrument']
        times = [t0 + datetime.timedelta(seconds=float(sec)) for sec in common_times]
        
        metadata = {
            'spacecraft_source': src_vx_filled, 'spacecraft_usage_p1': float(n_p1), 'spacecraft_usage_p2': float(n_p2),
            'source_switch_sustain_seconds': 0.0, 'source_switch_hold_seconds': 0.0, 'source_switch_prebuffer_seconds': 900.0,
            'density_scaling_p1': float(scale_p1), 'density_scaling_p2': float(scale_p2),
            'temperature_fit_a': 0.0, 'temperature_fit_b0': 1.0, 'temperature_fit_b1': 0.0, 'propagation_target_x': float(target_x)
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

    def _interpolate_nans(self, arr):
        """
        Interpolate NaN values in an array using linear interpolation.

        Args:
            arr (numpy.ndarray): Input array with possible NaN values.

        Returns:
            numpy.ndarray: Array with NaN values interpolated.
        """
        arr = numpy.array(arr)
        nans = numpy.isnan(arr)
        if numpy.any(nans):
            arr[nans] = numpy.interp(numpy.flatnonzero(nans), numpy.flatnonzero(~nans), arr[~nans])
        return arr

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
    
    def _deltaSeconds(self, t1, startDate):
        """
        Returns the total number of seconds elapsed between t1 and startDate,
        including fractional seconds.

        Args:
            t1 (datetime): The end date and time.
            startDate (datetime): The start date and time.

        Returns:
            float: The total number of seconds elapsed.
        """
        diff = t1 - startDate
        return diff.total_seconds()
    
    def despike(self, data, threshold=5, window_size=11):
        """
        Despike a 1D array by replacing values that deviate from the median filter by more than threshold*std.
        
        Parameters:
            data (np.ndarray): Input 1D array (e.g., themis_ne).
            threshold (float): Number of standard deviations for spike detection.
            window_size (int): Window size for the median filter (should be odd).
        
        Returns:
            np.ndarray: Despiked array.
        """
        data = np.array(data)
        med = medfilt(data, kernel_size=window_size)
        diff = np.abs(data - med)
        std = np.nanstd(data)
        spikes = diff > (threshold * std)
        despiked = data.copy()
        despiked[spikes] = med[spikes]
        return despiked

    def main():
        import doctest
        doctest.testmod()

    if __name__ == '__main__':
        main()