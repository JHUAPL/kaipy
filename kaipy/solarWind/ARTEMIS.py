# Standard modules
import datetime
import sys
import numpy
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
        status, result = cdas.get_data(dataset, [var_name], start_time_str, end_time_str)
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
        Read dual-ARTEMIS solar wind data, merge using continuity-first strategy with propagation
        to common downstream point, and interpolate to 1-second grid.

        Strategy:
        - Fetch data from both ARTEMIS_P1 and ARTEMIS_P2
        - Calculate propagation delays to common target X position (30 RE)
        - Shift each spacecraft's time by its propagation delay
        - Merge on common shifted timeline using continuity-first preference
        - Calculate separate density scaling factors for each spacecraft
        - Track which spacecraft was used at each time point

        Args:
            t0 (datetime): Start time
            t1 (datetime): End time

        Returns:
            tuple: (startDate, dates, data, datanames, metadata)
        """
        target_x = 30.0  # RE - common downstream propagation point
        cdas = CdasWs()

        # Grab more data than necessary for propagation
        buffer = datetime.timedelta(minutes=20.)
        t0b = t0
        t1b = t1 + buffer

        t0r = t0b.strftime("%Y-%m-%dT%H:%M:%SZ")
        t1r = t1b.strftime("%Y-%m-%dT%H:%M:%SZ")

        # Spacecraft definitions
        spacecrafts = {
            'ARTEMIS_P1': ('THB_L2_MERGED', 'XYZ_GSE', 'b'),
            'ARTEMIS_P2': ('THC_L2_MERGED', 'XYZ_GSE', 'c')
        }

        # ===== FETCH DATA FOR BOTH SPACECRAFT =====
        print("\n=== FETCHING DUAL-SPACECRAFT DATA ===")
        data_p1 = {}
        data_p2 = {}
        
        for sc_name, (dataset, posvar, probe) in spacecrafts.items():
            print(f"Fetching {sc_name} (probe {probe})...")
            
            # Fetch magnetic field
            status, fgm = cdas.get_data(f'TH{probe.upper()}_L2_FGM', 
                                       [f'th{probe}_fgs_gsm', f'th{probe}_fgm_fgs_quality'], t0r, t1r)
            
            # Fetch plasma moments
            status, mom = cdas.get_data(f'TH{probe.upper()}_L2_MOM',
                [f'th{probe}_peem_velocity_gsm', f'th{probe}_peem_density', f'th{probe}_peim_t3_mag',
                 f'th{probe}_peem_data_quality', f'th{probe}_peim_data_quality'], t0r, t1r)
            
            # Fetch position
            status, pos = cdas.get_data(f'TH{probe.upper()}_L2_MERGED', ['XYZ_GSE'], t0r, t1r)
            
            # Store raw data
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
                'pos_time': pos['Epoch'][:],
                'pos_xyz': pos['XYZ_GSE'][:]
            }
            
            if sc_name == 'ARTEMIS_P1':
                data_p1 = data_dict
            else:
                data_p2 = data_dict

        # ===== QUALITY MASKING HELPER FUNCTION =====
        def apply_quality_masks(data_dict):
            """Apply quality masks to a spacecraft's data dictionary."""
            # Mask FGM (allow 0, 2)
            mask = (data_dict['fgm_qual'] != 0) & (data_dict['fgm_qual'] != 2)
            data_dict['B'][mask, :] = np.nan
            
            # Mask PEIM temperature (allow 0, 16)
            mask = (data_dict['peim_qual'] != 0) & (data_dict['peim_qual'] != 16)
            data_dict['temp'][mask] = np.nan
            data_dict['temp'][data_dict['temp'] < 0] = np.nan
            
            # Mask PEEM velocity and density (allow 0, 16)
            mask = (data_dict['peem_qual'] != 0) & (data_dict['peem_qual'] != 16)
            data_dict['vel'][mask, :] = np.nan
            data_dict['density'][mask] = np.nan
            
            # Velocity quality checks: NaN if perpendicular > parallel or velocity too oblique
            vx_abs = np.abs(data_dict['vel'][:, 0])
            vy_abs = np.abs(data_dict['vel'][:, 1])
            vz_abs = np.abs(data_dict['vel'][:, 2])
            v_mag = np.sqrt(data_dict['vel'][:, 0]**2 + data_dict['vel'][:, 1]**2 + data_dict['vel'][:, 2]**2)
            bad_vel = (vy_abs > vx_abs) | (vz_abs > vx_abs) | (data_dict['vel'][:, 0] <= 0) | (vx_abs < 0.75 * v_mag)
            data_dict['vel'][bad_vel, :] = np.nan
            data_dict['density'][bad_vel] = np.nan
            data_dict['temp'][bad_vel] = np.nan
            
            # Density minimum threshold
            bad_ne = data_dict['density'] < 1.0
            data_dict['vel'][bad_ne, :] = np.nan
            data_dict['density'][bad_ne] = np.nan
            data_dict['temp'][bad_ne] = np.nan
        
        # Apply quality masks to both spacecraft
        apply_quality_masks(data_p1)
        apply_quality_masks(data_p2)
        
        # Print quality flag diagnostics
        print(f"\n=== DATA QUALITY FLAG ANALYSIS ===")
        for sc_name, data_dict in [('ARTEMIS_P1', data_p1), ('ARTEMIS_P2', data_p2)]:
            print(f"\n{sc_name}:")
            fgm_vals, fgm_counts = numpy.unique(data_dict['fgm_qual'], return_counts=True)
            print(f"  FGM quality: {dict(zip(fgm_vals, fgm_counts))}")
            peem_vals, peem_counts = numpy.unique(data_dict['peem_qual'], return_counts=True)
            print(f"  PEEM quality: {dict(zip(peem_vals, peem_counts))}")
            peim_vals, peim_counts = numpy.unique(data_dict['peim_qual'], return_counts=True)
            print(f"  PEIM quality: {dict(zip(peim_vals, peim_counts))}")
        print(f"====================================\n")

        # ===== PROPAGATION TO COMMON DOWNSTREAM POINT =====
        print(f"\n=== PROPAGATION CALCULATION ===")
        print(f"Target propagation point: X = {target_x} RE")
        
        # Calculate propagation delays for both spacecraft
        def calculate_propagation_delay(pos_x, pos_time, vel_x, vel_time, target_x, t0):
            """
            Calculate time delay for data point to reach target_x by propagation.
            
            Assumes constant velocity propagation from current position to target.
            Returns shifted_time = original_time + delay_to_reach_target
            """
            # Interpolate position to velocity time grid
            vel_time_delta = numpy.array([(dt - t0).total_seconds() for dt in vel_time])
            pos_time_delta = numpy.array([(dt - t0).total_seconds() for dt in pos_time])
            
            # Interpolate X position to velocity times
            x_at_vel_time = numpy.interp(vel_time_delta, pos_time_delta, pos_x)
            
            # Distance to propagate (RE) and velocity (km/s)
            distance_km = (target_x - x_at_vel_time) * 6371.0  # Convert RE to km
            vel_x_km_s = vel_x
            
            # Time to reach target (seconds)
            propagation_delay = distance_km / vel_x_km_s
            
            # Shifted time (time when data would be observed at target_x)
            shifted_time = vel_time_delta + propagation_delay
            
            return shifted_time, vel_time_delta
        
        # Get X positions for both spacecraft
        pos_x_p1 = data_p1['pos_xyz'][:, 0]
        pos_x_p2 = data_p2['pos_xyz'][:, 0]
        
        # Calculate shifted times
        shifted_time_p1, vel_time_delta_p1 = calculate_propagation_delay(
            pos_x_p1, data_p1['peem_time'], data_p1['vel'][:, 0], 
            data_p1['peem_time'], target_x, t0)
        
        shifted_time_p2, vel_time_delta_p2 = calculate_propagation_delay(
            pos_x_p2, data_p2['peem_time'], data_p2['vel'][:, 0],
            data_p2['peem_time'], target_x, t0)
        
        print(f"P1: Position range {pos_x_p1[~numpy.isnan(pos_x_p1)].min():.1f} - {pos_x_p1[~numpy.isnan(pos_x_p1)].max():.1f} RE")
        print(f"P2: Position range {pos_x_p2[~numpy.isnan(pos_x_p2)].min():.1f} - {pos_x_p2[~numpy.isnan(pos_x_p2)].max():.1f} RE")
        
        # Create common time grid (union of both shifted times, sorted)
        all_shifted_times = numpy.sort(numpy.concatenate([shifted_time_p1, shifted_time_p2]))
        common_times = all_shifted_times[~numpy.isnan(all_shifted_times)]
        
        print(f"P1 shifted time range: {numpy.nanmin(shifted_time_p1):.1f} - {numpy.nanmax(shifted_time_p1):.1f} sec")
        print(f"P2 shifted time range: {numpy.nanmin(shifted_time_p2):.1f} - {numpy.nanmax(shifted_time_p2):.1f} sec")
        print(f"Common time grid: {len(common_times)} points\n")
        
        # ===== FETCH OMNI DATA AND SCALING REFERENCE =====
        status, fOMNI = cdas.get_data(
           'OMNI_HRO_1MIN',
            ['BX_GSE','BY_GSE','BZ_GSE',
            'Vx','Vy','Vz',
            'proton_density','T',
            'AE_INDEX','AL_INDEX','AU_INDEX','SYM_H',
            'BSN_x','BSN_y','BSN_z'],
            t0r,t1r)
            
        tOMNI= fOMNI['Epoch']       #datetime
        ae   = fOMNI['AE_INDEX']    #nT
        al   = fOMNI['AL_INDEX']    #nT
        au   = fOMNI['AU_INDEX']    #nT
        symh = fOMNI['SYM_H']       #nT
        ovx  = fOMNI['Vx']          #kms
        ovy  = fOMNI['Vy']          #kms
        ovz  = fOMNI['Vz']          #kms
        oxBow = fOMNI['BSN_x']      #RE
        oyBow = fOMNI['BSN_y']      #RE
        ozBow = fOMNI['BSN_z']      #RE
        oT   = fOMNI['T']
        oden = fOMNI['proton_density']

        omni_time_delta = numpy.array([(dt - t0).total_seconds() for dt in tOMNI])
        
        # ===== TEMPERATURE FITTING (using combined data from both spacecraft) =====
        print(f"=== TEMPERATURE FITTING ===")
        
        # Calculate total temperature from ion temperatures for both SC
        total_t_p1 = numpy.sqrt(numpy.sum(numpy.square(data_p1['temp']), axis=1)) if data_p1['temp'].ndim > 1 else numpy.abs(data_p1['temp'])
        total_t_p2 = numpy.sqrt(numpy.sum(numpy.square(data_p2['temp']), axis=1)) if data_p2['temp'].ndim > 1 else numpy.abs(data_p2['temp'])
        
        # Combine data from both spacecraft for fitting
        peim_time_delta_p1 = numpy.array([(dt - t0).total_seconds() for dt in data_p1['peim_time']])
        peim_time_delta_p2 = numpy.array([(dt - t0).total_seconds() for dt in data_p2['peim_time']])
        
        # Interpolate OMNI temperature
        omni_temp_ev = oT / 11604.0  # Kelvin to eV
        
        # Use P1 as primary for fitting (combine both if needed)
        themis_vel_x = data_p1['vel'][:, 0]
        
        # Get position for P1 at peim_time
        peim_time_delta_p1 = numpy.array([(dt - t0).total_seconds() for dt in data_p1['peim_time']])
        pos_time_delta_p1 = numpy.array([(dt - t0).total_seconds() for dt in data_p1['pos_time']])
        x_at_peim = numpy.interp(peim_time_delta_p1, pos_time_delta_p1, data_p1['pos_xyz'][:, 0])
        
        oxBow_interp = numpy.interp(peim_time_delta_p1, omni_time_delta, oxBow)
        xBs_km = oxBow_interp * 6371.0
        
        # Recalculate time delay for T fitting
        time_delay_t = xBs_km / themis_vel_x
        shifted_time_t = peim_time_delta_p1 - time_delay_t
        
        # Sort and interpolate
        sort_idx = numpy.argsort(shifted_time_t)
        total_t_p1_interp = numpy.interp(omni_time_delta, shifted_time_t[sort_idx], total_t_p1[sort_idx])
        
        # Mask and fit
        valid = ~numpy.isnan(total_t_p1_interp) & ~numpy.isnan(omni_temp_ev)
        if numpy.sum(valid) > 10:
            X = total_t_p1_interp[valid]
            Y = omni_temp_ev[valid]
            Wv = ovx[valid]
            A = numpy.vstack([Wv, X, Wv * X]).T
            params, _, _, _ = numpy.linalg.lstsq(A, Y, rcond=None)
            a_fit, b0_fit, b1_fit = params
            print(f"Temperature fit: a={a_fit:.4f}, b0={b0_fit:.4f}, b1={b1_fit:.3e}")
        else:
            print(f"Warning: Only {numpy.sum(valid)} valid temperature points, using default fit")
            a_fit, b0_fit, b1_fit = 0.0, 1.0, 0.0
        
        # Apply temperature transformation to both spacecraft
        temp_p1_new = a_fit * data_p1['vel'][:, 0]/400.0 + b0_fit * total_t_p1 + b1_fit * (data_p1['vel'][:, 0]/400.0) * total_t_p1
        temp_p1_new = temp_p1_new * 11604.0  # Convert eV back to Kelvin
        
        temp_p2_new = a_fit * data_p2['vel'][:, 0]/400.0 + b0_fit * total_t_p2 + b1_fit * (data_p2['vel'][:, 0]/400.0) * total_t_p2
        temp_p2_new = temp_p2_new * 11604.0  # Convert eV back to Kelvin
        
        # ===== DENSITY SCALING (independent for each spacecraft) =====
        print(f"\n=== DENSITY SCALING ===")
        
        # Calculate scaling factors
        def calc_density_scaling(themis_ne, peem_time_delta, omni_time_delta, oden):
            """Calculate scaling factor comparing THEMIS density to OMNI."""
            # Interpolate THEMIS to OMNI times
            ne_interp = numpy.interp(omni_time_delta, peem_time_delta, themis_ne)
            
            # Filter bad OMNI data
            valid = (oden > 0) & (oden < 999.0) & ~numpy.isnan(ne_interp)
            
            if numpy.sum(valid) > 0:
                scale = numpy.nanmean(oden[valid]) / numpy.nanmean(ne_interp[valid])
            else:
                scale = 1.0
            return scale
        
        peem_time_delta_p1 = numpy.array([(dt - t0).total_seconds() for dt in data_p1['peem_time']])
        peem_time_delta_p2 = numpy.array([(dt - t0).total_seconds() for dt in data_p2['peem_time']])
        
        scale_p1 = calc_density_scaling(data_p1['density'], peem_time_delta_p1, omni_time_delta, oden)
        scale_p2 = calc_density_scaling(data_p2['density'], peem_time_delta_p2, omni_time_delta, oden)
        
        print(f"P1 density scaling: {scale_p1:.4f}")
        print(f"P2 density scaling: {scale_p2:.4f}")
        
        # Apply scaling
        data_p1['density'] = data_p1['density'] * scale_p1
        data_p2['density'] = data_p2['density'] * scale_p2
        
        # ===== INTERPOLATE BOTH SPACECRAFT TO COMMON SHIFTED TIME GRID =====
        print(f"\n=== INTERPOLATION TO COMMON GRID ===")
        # Interpolate all variables to common shifted time grid
        fgm_time_delta_p1 = numpy.array([(dt - t0).total_seconds() for dt in data_p1['fgm_time']])
        fgm_time_delta_p2 = numpy.array([(dt - t0).total_seconds() for dt in data_p2['fgm_time']])
        
        # Get FGM times to use as reference for interpolation
        fgm_time_p1_shifted = fgm_time_delta_p1 + shifted_time_p1[0] - vel_time_delta_p1[0]  # Align FGM with shifted PEEM
        fgm_time_p2_shifted = fgm_time_delta_p2 + shifted_time_p2[0] - vel_time_delta_p2[0]
        
        # Interpolate B, V, N, T to common grid for both spacecraft
        bx_p1 = numpy.interp(common_times, fgm_time_p1_shifted, data_p1['B'][:, 0])
        by_p1 = numpy.interp(common_times, fgm_time_p1_shifted, data_p1['B'][:, 1])
        bz_p1 = numpy.interp(common_times, fgm_time_p1_shifted, data_p1['B'][:, 2])
        
        vx_p1 = numpy.interp(common_times, shifted_time_p1, data_p1['vel'][:, 0])
        vy_p1 = numpy.interp(common_times, shifted_time_p1, data_p1['vel'][:, 1])
        vz_p1 = numpy.interp(common_times, shifted_time_p1, data_p1['vel'][:, 2])
        
        ne_p1 = numpy.interp(common_times, shifted_time_p1, data_p1['density'])
        te_p1 = numpy.interp(common_times, peim_time_delta_p1 + shifted_time_p1[0] - vel_time_delta_p1[0], temp_p1_new)
        
        bx_p2 = numpy.interp(common_times, fgm_time_p2_shifted, data_p2['B'][:, 0])
        by_p2 = numpy.interp(common_times, fgm_time_p2_shifted, data_p2['B'][:, 1])
        bz_p2 = numpy.interp(common_times, fgm_time_p2_shifted, data_p2['B'][:, 2])
        
        vx_p2 = numpy.interp(common_times, shifted_time_p2, data_p2['vel'][:, 0])
        vy_p2 = numpy.interp(common_times, shifted_time_p2, data_p2['vel'][:, 1])
        vz_p2 = numpy.interp(common_times, shifted_time_p2, data_p2['vel'][:, 2])
        
        ne_p2 = numpy.interp(common_times, shifted_time_p2, data_p2['density'])
        te_p2 = numpy.interp(common_times, peim_time_delta_p2 + shifted_time_p2[0] - vel_time_delta_p2[0], temp_p2_new)
        
        # Interpolate position for both SC
        pos_time_delta_p1 = numpy.array([(dt - t0).total_seconds() for dt in data_p1['pos_time']])
        pos_time_delta_p2 = numpy.array([(dt - t0).total_seconds() for dt in data_p2['pos_time']])
        
        pos_time_p1_shifted = pos_time_delta_p1 + shifted_time_p1[0] - vel_time_delta_p1[0]
        pos_time_p2_shifted = pos_time_delta_p2 + shifted_time_p2[0] - vel_time_delta_p2[0]
        
        x_p1_grid = numpy.interp(common_times, pos_time_p1_shifted, data_p1['pos_xyz'][:, 0])
        y_p1_grid = numpy.interp(common_times, pos_time_p1_shifted, data_p1['pos_xyz'][:, 1])
        x_p2_grid = numpy.interp(common_times, pos_time_p2_shifted, data_p2['pos_xyz'][:, 0])
        y_p2_grid = numpy.interp(common_times, pos_time_p2_shifted, data_p2['pos_xyz'][:, 1])
        
        print(f"Interpolated {len(common_times)} points to common shifted time grid")
        
        # ===== MERGE USING CONTINUITY-FIRST LOGIC =====
        print(f"\n=== MERGING DUAL-SPACECRAFT DATA ===")
        
        bx_merged, _ = self.__merge_dual_spacecraft_data(bx_p1, bx_p2, x_p1_grid, y_p1_grid, x_p2_grid, y_p2_grid, common_times, common_times)
        by_merged, _ = self.__merge_dual_spacecraft_data(by_p1, by_p2, x_p1_grid, y_p1_grid, x_p2_grid, y_p2_grid, common_times, common_times)
        bz_merged, _ = self.__merge_dual_spacecraft_data(bz_p1, bz_p2, x_p1_grid, y_p1_grid, x_p2_grid, y_p2_grid, common_times, common_times)
        
        vx_merged, src_vx = self.__merge_dual_spacecraft_data(vx_p1, vx_p2, x_p1_grid, y_p1_grid, x_p2_grid, y_p2_grid, common_times, common_times)
        vy_merged, _ = self.__merge_dual_spacecraft_data(vy_p1, vy_p2, x_p1_grid, y_p1_grid, x_p2_grid, y_p2_grid, common_times, common_times)
        vz_merged, _ = self.__merge_dual_spacecraft_data(vz_p1, vz_p2, x_p1_grid, y_p1_grid, x_p2_grid, y_p2_grid, common_times, common_times)
        
        ne_merged, _ = self.__merge_dual_spacecraft_data(ne_p1, ne_p2, x_p1_grid, y_p1_grid, x_p2_grid, y_p2_grid, common_times, common_times)
        te_merged, _ = self.__merge_dual_spacecraft_data(te_p1, te_p2, x_p1_grid, y_p1_grid, x_p2_grid, y_p2_grid, common_times, common_times)
        
        # Count spacecraft usage
        n_p1 = numpy.sum(src_vx == 1)
        n_p2 = numpy.sum(src_vx == 2)
        print(f"P1 used in {n_p1} points ({100*n_p1/len(common_times):.1f}%)")
        print(f"P2 used in {n_p2} points ({100*n_p2/len(common_times):.1f}%)")
        
        # Interpolate OMNI data and activity indices to common times
        ae_merged = numpy.interp(common_times, omni_time_delta, ae)
        al_merged = numpy.interp(common_times, omni_time_delta, al)
        au_merged = numpy.interp(common_times, omni_time_delta, au)
        symh_merged = numpy.interp(common_times, omni_time_delta, symh)
        
        # Bowshock position from OMNI
        xBS = numpy.interp(common_times, omni_time_delta, oxBow)
        yBS = numpy.interp(common_times, omni_time_delta, oyBow)
        zBS = numpy.interp(common_times, omni_time_delta, ozBow)
        
        # ===== BUILD OUTPUT DATA ARRAY =====
        print(f"\n=== BUILDING OUTPUT ARRAY ===")
        
        rows = []
        for i in range(len(common_times)):
            time_min = common_times[i] / 60.0  # Convert to minutes
            data = [
                time_min,          # Time (minutes since start)
                bx_merged[i],      # Bx (GSE, nT)
                by_merged[i],      # By (GSE, nT)
                bz_merged[i],      # Bz (GSE, nT)
                vx_merged[i],      # Vx (GSE, km/s)
                vy_merged[i],      # Vy (GSE, km/s)
                vz_merged[i],      # Vz (GSE, km/s)
                ne_merged[i],      # Density (1/cm^3)
                te_merged[i],      # Temperature (K)
                ae_merged[i],      # AE (nT)
                al_merged[i],      # AL (nT)
                au_merged[i],      # AU (nT)
                symh_merged[i],    # SYM/H (nT)
                xBS[i],            # BowShockX (RE)
                yBS[i],            # BowShockY (RE)
                zBS[i]             # BowShockZ (RE)
            ]
            rows.append(data)

        datanames = ['Time', 'Bx', 'By', 'Bz', 'Vx', 'Vy', 'Vz', 'n', 'Temperature', 'AE', 'AL', 'AU', 'SYMH', 'BowShockX', 'BowShockY', 'BowShockZ']

        # Create time array from common_times for return
        times = []
        for sec_offset in common_times:
            times.append(t0 + datetime.timedelta(seconds=float(sec_offset)))
        
        # Prepare metadata about dual-spacecraft processing
        metadata = {
            'spacecraft_source': src_vx,
            'spacecraft_usage_p1': float(n_p1),
            'spacecraft_usage_p2': float(n_p2),
            'density_scaling_p1': float(scale_p1),
            'density_scaling_p2': float(scale_p2),
            'temperature_fit_a': float(a_fit),
            'temperature_fit_b0': float(b0_fit),
            'temperature_fit_b1': float(b1_fit),
            'propagation_target_x': float(target_x)
        }
        
        print(f"=== PROCESSING COMPLETE ===")
        print(f"Output: {len(rows)} time points covering {times[0]} to {times[-1]}")
        print()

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