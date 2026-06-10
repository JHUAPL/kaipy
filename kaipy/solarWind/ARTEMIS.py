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
        (startDate, dates, data, datanames) = self.__readData(t0,t1)
        (dataArray, hasBeenInterpolated) = self._removeBadData(data, datanames)
        if self.filter:
            (dataArray, hasBeenInterpolated) = self._coarseFilter(dataArray, hasBeenInterpolated)
        self._storeDataDict(dates, dataArray, hasBeenInterpolated)
        self.__appendMetaData(startDate, t0, t1)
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

    def __readData(self, t0,t1):
        """
        Read ARTEMIS solar wind data using pyspedas and CDAWeb, interpolate to 1-second grid, return a 2D array.

        Args:
        
            trange (list): Time range [start, end] in format ['YYYY-MM-DD', 'YYYY-MM-DD'].

        Returns:
            tuple: (startDate, dates, data, datanames)
                - startDate (datetime): Start date of the data.
                - dates (list): List of datetime objects.
                - data (list): 2D list containing the data.
                - datanames (list): List of variable names.
        """
        # Create 1-second time grid
        #dates, new_times = self.__create_1sec_grid(trange[0], trange[1])
        #startDate = dates[0]
        #start_time_str = trange[0] + 'T00:00:00Z'
        #end_time_str = trange[1] + 'T00:00:00Z'
        #t0w = datetime.datetime(int(yrs[0]),1,1,hour=int(hrs[0]),minute=int(mns[0])) + datetime.timedelta(int(doy[0])-1)
        #t1w = datetime.datetime(int(yrs[-1]),1,1,hour=int(hrs[-1]),minute=int(mns[-1])) + datetime.timedelta(int(doy[-1])-1)

        target_x = 30 # RE

        cdas = CdasWs()

        # Grab more data than necessary for propagation
        buffer = datetime.timedelta(minutes=20.)
        #t0b = t0 - buffer
        t0b = t0
        t1b = t1 + buffer

        t0r = t0b.strftime("%Y-%m-%dT%H:%M:%SZ")
        t1r = t1b.strftime("%Y-%m-%dT%H:%M:%SZ")

        # Select spacecraft
        spacecrafts = {
            'ARTEMIS_P1': ('THB_L2_MERGED', 'XYZ_GSE', 'b'),
            'ARTEMIS_P2': ('THC_L2_MERGED', 'XYZ_GSE', 'c')
        }
        if self.spacecraft is None:
            self.selected_spacecraft = self.__select_spacecraft(t0r, t1r, spacecrafts)
        else:
            self.selected_spacecraft = self.spacecraft

        # for pyspedas trange:
        trange = [
            t0.strftime("%Y-%m-%d/%H:%M:%S"),
            t1.strftime("%Y-%m-%d/%H:%M:%S")
        ]
        # Fetch THEMIS data for selected spacecraft
        probe = spacecrafts[self.selected_spacecraft][2]
        #probe = 'b'
        if probe is None:
            raise ValueError(f"THEMIS data not available for {self.selected_spacecraft}")
                
        status, fgm = cdas.get_data(f'TH{probe.upper()}_L2_FGM', [f'th{probe}_fgs_gsm',f'th{probe}_fgm_fgs_quality'], t0r, t1r)
        fgm_time = fgm[f'th{probe}_fgs_epoch'][:]
        fgm_qual = fgm[f'th{probe}_fgm_fgs_quality'][:]

        status, mom = cdas.get_data(
            f'TH{probe.upper()}_L2_MOM', 
            [f'th{probe}_peem_velocity_gsm', f'th{probe}_peem_density', f'th{probe}_peim_t3_mag', 
             f'th{probe}_peem_data_quality', f'th{probe}_peim_data_quality'],
               t0r, t1r)
        
        peem_time = mom[f'th{probe}_peem_epoch'][:]
        peim_time = mom[f'th{probe}_peim_epoch'][:]
        peem_qual = mom[f'th{probe}_peem_data_quality'][:]
        peim_qual = mom[f'th{probe}_peim_data_quality'][:]

        # Diagnostic: Print unique quality flag values with counts
        print(f"\n=== DATA QUALITY FLAG ANALYSIS ===")
        fgm_vals, fgm_counts = numpy.unique(fgm_qual, return_counts=True)
        print(f"FGM quality flag counts:")
        for val, count in zip(fgm_vals, fgm_counts):
            print(f"  Value {int(val):6d}: {count:7d} occurrences ({100*count/len(fgm_qual):5.2f}%)")
        
        peem_vals, peem_counts = numpy.unique(peem_qual, return_counts=True)
        print(f"PEEM quality flag counts:")
        for val, count in zip(peem_vals, peem_counts):
            print(f"  Value {int(val):6d}: {count:7d} occurrences ({100*count/len(peem_qual):5.2f}%)")
        
        peim_vals, peim_counts = numpy.unique(peim_qual, return_counts=True)
        print(f"PEIM quality flag counts:")
        for val, count in zip(peim_vals, peim_counts):
            print(f"  Value {int(val):6d}: {count:7d} occurrences ({100*count/len(peim_qual):5.2f}%)")
        print(f"====================================\n")

        # Load variables
        themis_bfield = f'th{probe}_fgs_gsm'  # Magnetic field in GSM coordinates
        themis_ionT = f'th{probe}_peim_t3_mag'  # Ion temperature in Kelvin
        themis_elec = f'th{probe}_peem_density'  # Electron density
        themis_ivel = f'th{probe}_peem_velocity_gsm'  # Velocity in GSM coordinates

        ThemisB = fgm[themis_bfield]
        Themis_Ne = mom[themis_elec]
        Themis_Vel = mom[themis_ivel]
        Thms_temp = mom[themis_ionT]

        # Mask bad data (allow FGM quality flags 0 and 2)
        mask = (fgm_qual != 0) & (fgm_qual != 2)
        ThemisB[mask, :] = np.nan

        mask = (peim_qual != 0) & (peim_qual != 16)
        Thms_temp[mask] = np.nan
        Thms_temp[Thms_temp < 0] = np.nan

        mask = (peem_qual != 0) & (peem_qual != 16)
        Themis_Vel[mask, 0] = np.nan
        Themis_Vel[mask, 1] = np.nan
        Themis_Vel[mask, 2] = np.nan
        Themis_Ne[mask] = np.nan

        # Additional check: NaN data where |Vy| or |Vz| > |Vx| (unphysical velocity profile)
        vx_abs = np.abs(Themis_Vel[:, 0])
        vy_abs = np.abs(Themis_Vel[:, 1])
        vz_abs = np.abs(Themis_Vel[:, 2])
        v_mag = np.sqrt(Themis_Vel[:, 0]**2 + Themis_Vel[:, 1]**2 + Themis_Vel[:, 2]**2)
        
        # Check if perpendicular components are too large or Vx is too small
        bad_vel = (vy_abs > vx_abs) | (vz_abs > vx_abs) | (Themis_Vel[:, 0] > 0) | (vx_abs < 0.75 * v_mag)
        # Also NaN if Vx < 75% of total speed (too oblique)
        
        Themis_Vel[bad_vel, :] = np.nan
        Themis_Ne[bad_vel] = np.nan
        Thms_temp[bad_vel] = np.nan
        bad_ne = Themis_Ne < 1.0
        Themis_Vel[bad_ne, :] = np.nan
        Thms_temp[bad_ne] = np.nan
        Themis_Ne[bad_ne] = np.nan

        def extract_scalar(v):
            if v is None:
                return np.nan
            if isinstance(v, (list, np.ndarray)):
                if len(v) == 0:
                    return np.nan
                return float(v[0])
            return float(v)
        #tmp = np.array([extract_scalar(v) for v in Themis_Vel[:,0]], dtype=float)
        tmp2 = self.despike(Themis_Vel[:,0], window_size=19)

        status,fOMNI = cdas.get_data(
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

        # The .total_seconds() method converts a timedelta object to a float
        fgm_time_delta = numpy.array([(dt - t0).total_seconds() for dt in fgm_time])
        peem_time_delta = numpy.array([(dt - t0).total_seconds() for dt in peem_time])
        peim_time_delta = numpy.array([(dt - t0).total_seconds() for dt in peim_time])
        omni_time_delta = numpy.array([(dt - t0).total_seconds() for dt in tOMNI])

        # Interpolate THEMIS data to 1-second grid
        interp_to_time = fgm_time_delta if fgm_time_delta.size > peem_time_delta.size else peem_time_delta

        bx = numpy.interp(interp_to_time, fgm_time_delta, ThemisB[:, 0])
        by = numpy.interp(interp_to_time, fgm_time_delta, ThemisB[:, 1])
        bz = numpy.interp(interp_to_time, fgm_time_delta, ThemisB[:, 2])
        vx = numpy.interp(interp_to_time, peem_time_delta, Themis_Vel[:, 0])
        #vx = numpy.interp(interp_to_time, peem_time_delta, tmp2)
        vy = numpy.interp(interp_to_time, peem_time_delta, Themis_Vel[:, 1])
        vz = numpy.interp(interp_to_time, peem_time_delta, Themis_Vel[:, 2])
        n = numpy.interp(interp_to_time, peem_time_delta, Themis_Ne)

        # Calculate time delay for each THEMIS measurement
        # xBs: position in RE, themis_vel_x: velocity in km/s
        # peim_time_delta: original THEMIS time in seconds since t0

        # Convert xBs from RE to km
        xBs_km = oxBow * 6371  # Earth's radius in km

        # Use THEMIS velocity in X (km/s)
        themis_vel_x = Themis_Vel[:, 0]  # shape matches peem_time_delta

        # Interpolate oxBow to peim_time_delta if needed
        oxBow_interp = numpy.interp(peim_time_delta, omni_time_delta, oxBow)
        xBs_km = oxBow_interp * 6371

        # Now xBs_km, themis_vel_x, peim_time_delta are all same length
        time_delay = xBs_km / themis_vel_x
        shifted_time = peim_time_delta - time_delay

        # Calculate total temperature from THEMIS ion temperature
        Total_T = numpy.sqrt(numpy.sum(numpy.square(numpy.array(Thms_temp)), axis=1))

        # Sort shifted_time and Total_T together
        sort_idx = numpy.argsort(shifted_time)

        # Interpolate OMNI temperature to 1-second grid
        omni_times = omni_time_delta

        # Interpolate Total_T to omni_times using sorted shifted_time
        Total_T_intp = numpy.interp(omni_times, shifted_time[sort_idx], Total_T[sort_idx])

        # Convert OMNI temperature to eV
        Omni_temp_ev = oT / 11604  # Kelvin to eV

        # Mask out NaN locations in either array
        valid = ~numpy.isnan(Total_T_intp) & ~numpy.isnan(Omni_temp_ev)
        X = Total_T_intp[valid]
        Y = Omni_temp_ev[valid]
        Wv = ovx[valid]
        W = Wv / 400.0  # Normalized velocity

        # Build design matrix
        A = numpy.vstack([Wv, X, Wv * X]).T

        # Fit
        params, _, _, _ = numpy.linalg.lstsq(A, Y, rcond=None)
        a_fit, b0_fit, b1_fit = params

        print(f"Temperature Fitting: a_fit = {a_fit:.4f}, b0_fit = {b0_fit:.4f}, b1_fit = {b1_fit:.3e}")
        '''
        # Fit the model: Y = a + b*X
        A = numpy.vstack([numpy.ones_like(X), X, W * X]).T
        params, _, _, _ = numpy.linalg.lstsq(A, Y, rcond=None)
        a_fit, b0_fit, b1_fit = params
        print(f"Fitted constants (interpolated): a = {a_fit}, b0 = {b0_fit}, b1 = {b1_fit}")
        
        # Optionally, calculate fitted values
        Y_fit = a_fit + b_fit * X

        omni_temp = oT
        omni_temp_filled = omni_temp.copy()
        nan_indices = numpy.isnan(omni_temp)
        if numpy.any(nan_indices):
            omni_temp_filled[nan_indices] = numpy.interp(
                omni_times[nan_indices], omni_times[~nan_indices], omni_temp[~nan_indices]
            )

        Total_T_intp = numpy.interp(omni_times, peim_time_delta, Total_T)

        # Convert to eV
        Omni_temp_ev = omni_temp_filled / 11604  # Kelvin to eV

        # Interpolate NaN values in Total_T and Omni_temp_ev
        Tout_interp = self._interpolate_nans(Total_T)
        Omni_temp_ev_interp = self._interpolate_nans(Omni_temp_ev)

        # Fit the model: Omni_temp_ev = a + b0*Tout + b1*W*Tout (W=1)
        W = 1
        W = velocity / 400.0  # Normalized velocity
        X_fit = numpy.vstack([numpy.ones_like(Tout_interp), Tout_interp, W * Tout_interp]).T
        Y_interp = Omni_temp_ev_interp
        params, _, _, _ = numpy.linalg.lstsq(X_fit, Y_interp, rcond=None)
        a_fit, b0_fit, b1_fit = params
        print(f"Fitted constants (interpolated): a = {a_fit}, b0 = {b0_fit}, b1 = {b1_fit}")
        '''
        # Calculate new THEMIS ion temperature
        #Themis_ion_temp_new = (Omni_temp_ev - a_fit) / (b0_fit + b1_fit * W)
        
        Themis_ion_temp_new = a_fit * themis_vel_x/400.0 + b0_fit * Total_T + b1_fit * (themis_vel_x/400.0) * Total_T
        Themis_ion_temp_new = Themis_ion_temp_new * 11604  # Convert eV back to Kelvin

        Themis_ion_temp_new = numpy.interp(interp_to_time, peim_time_delta, Themis_ion_temp_new)

        for i in range(len(oden)):
            if oden[i] in self.bad_data or oden[i] > 999.0:
                oden[i] = numpy.nan
        a_oden = numpy.nanmean(oden)
        a_tden = numpy.nanmean(n)
        scaling = a_oden / a_tden
        print(f"Scaling factor for density: {scaling:.3f}")
        n = n * scaling
        # Fetch bowshock position data
        #dataset, var_name, _ = spacecrafts[self.selected_spacecraft]
        try:
            status, l2 = cdas.get_data(f'TH{probe.upper()}_L2_MERGED', ['XYZ_GSE'], t0r, t1r)
            xBs = l2['XYZ_GSE'][:,0]
            yBs = l2['XYZ_GSE'][:,1]
            zBs = l2['XYZ_GSE'][:,2]
            l2_time = l2['Epoch'][:]
            l2_time_delta = numpy.array([(dt - t0).total_seconds() for dt in l2_time])

            xBS = numpy.interp(interp_to_time, l2_time_delta, xBs)
            yBS = numpy.interp(interp_to_time, l2_time_delta, yBs)
            zBS = numpy.interp(interp_to_time, l2_time_delta, zBs)
        except Exception as e:
            print(f"Failed to get position data for {self.selected_spacecraft}: {e}")
            xBS = numpy.zeros_like(interp_to_time)
            yBS = numpy.zeros_like(interp_to_time)
            zBS = numpy.zeros_like(interp_to_time)

        # Fetch activity indices
        try:
            #act_times, ae, al, au, symh = self.__get_activity_indices(start_time_str, end_time_str)
            #act_times_unix = numpy.array([t.timestamp() for t in act_times])
            ae = numpy.interp(interp_to_time, omni_time_delta, ae)
            al = numpy.interp(interp_to_time, omni_time_delta, al)
            au = numpy.interp(interp_to_time, omni_time_delta, au)
            symh = numpy.interp(interp_to_time, omni_time_delta, symh)
        except Exception as e:
            print(f"Failed to get activity indices from OMNI: {e}")
            ae = numpy.zeros_like(interp_to_time)
            al = numpy.zeros_like(interp_to_time)
            au = numpy.zeros_like(interp_to_time)
            symh = numpy.zeros_like(interp_to_time)

        # Initialize data array
        rows = []
        for i in range(len(fgm_time)):
            nMin = self._deltaSeconds(fgm_time[i], t0)
            data = [
                nMin,  # Time (minutes since start)
                bx[i],  # Bx (GSM, nT)
                by[i],  # By (GSM, nT)
                bz[i],  # Bz (GSM, nT)
                vx[i],  # Vx (GSM, km/s)
                vy[i],  # Vy (GSM, km/s)
                vz[i],  # Vz (GSM, km/s)
                n[i],  # Density (1/cm^3)
                Themis_ion_temp_new[i],  # Temperature (K)
                ae[i],  # AE (nT)
                al[i],  # AL (nT)
                au[i],  # AU (nT)
                symh[i],  # SYM/H (nT)
                xBS[i],  # BowShockX (GSM, RE)
                yBS[i],  # BowShockY (GSM, RE)
                zBS[i]   # BowShockZ (GSM, RE)
            ]
            rows.append(data)

        datanames = ['Time', 'Bx', 'By', 'Bz', 'Vx', 'Vy', 'Vz', 'n', 'Temperature', 'AE', 'AL', 'AU', 'SYMH', 'BowShockX', 'BowShockY', 'BowShockZ']

        return (t0, fgm_time, rows, datanames)

    def __appendMetaData(self, startDate, t0, t1):
        """
        Add standard metadata to the data dictionary.

        Args:
            startDate (datetime): The start date of the data.
            t0 (datetime): The start time of the data range.
            t1 (datetime): The end time of the data range.

        Returns:
            None
        """
        metadata = {
            'Model': 'ARTEMIS',
            'Source': f'THEMIS ({self.selected_spacecraft}), OMNI (T, AE, AL, AU, SYM_H), {self.selected_spacecraft} (position), t0={t0.strftime("%Y-%m-%d")}, t1={t1.strftime("%Y-%m-%d")} 1-second interpolation',
            'Date processed': datetime.datetime.now(),
            'Start date': startDate
        }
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