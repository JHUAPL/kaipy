# Standard modules
import datetime
import numpy
from scipy.interpolate import interp1d
from pyspedas import themis
from pyspedas.projects import omni
from pytplot import get_data
from cdasws import CdasWs
from kaipy.solarWind.SolarWind import SolarWind
from kaipy.kdefs import *

class ARTEMIS(SolarWind):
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

    def __select_spacecraft(self, start_time_str, end_time_str):
        """
        Select ARTEMIS B or C based on which has the larger average X position (RE) in GSE coordinates.

        Args:
            start_time_str (str): Start time in format 'YYYY-MM-DDTHH:MM:SSZ'.
            end_time_str (str): End time in format 'YYYY-MM-DDTHH:MM:SSZ'.

        Returns:
            str: Selected spacecraft ('ARTEMIS_P1' for B, 'ARTEMIS_P2' for C).
        """
        spacecrafts = {
            'ARTEMIS_P1': ('THB_L2_MERGED', 'XYZ_GSE'),
            'ARTEMIS_P2': ('THC_L2_MERGED', 'XYZ_GSE')
        }
        x_means = {}
        for name, (dataset, var_name) in spacecrafts.items():
            try:
                _, x, _, _ = self.__get_position(dataset, var_name, start_time_str, end_time_str)
                x_means[name] = numpy.nanmean(x)
            except Exception as e:
                print(f"Failed to get position for {name}: {e}")
                x_means[name] = -numpy.inf  # Ensure failure doesn't select this spacecraft
        selected = max(x_means, key=x_means.get)
        print(f"Selected spacecraft: {selected} (Mean X: {x_means[selected]:.2f} RE)")
        return selected

    def __get_activity_indices(self, start_time_str, end_time_str):
        """
        Retrieve OMNI activity indices (AE, AL, AU, SYM_H) from CDAWeb.

        Args:
            start_time_str (str): Start time in format 'YYYY-MM-DDTHH:MM:SSZ'.
            end_time_str (str): End time in format 'YYYY-MM-DDTHH:MM:SSZ'.

        Returns:
            tuple: (times, ae, al, au, symh) where times is a list of datetime objects and others are index arrays.
        """
        cdas = CdasWs()
        status, result = cdas.get_data(
            'OMNI_HRO_1MIN',
            ['AE_INDEX', 'AL_INDEX', 'AU_INDEX', 'SYM_H'],
            start_time_str,
            end_time_str
        )
        if not result:
            raise ValueError("No OMNI activity index data found")

        t = result['Epoch']
        ae = result['AE_INDEX']
        al = result['AL_INDEX']
        au = result['AU_INDEX']
        symh = result['SYM_H']

        return t, ae, al, au, symh

    def __create_1sec_grid(self, start_time, end_time):
        """
        Create a 1-second time grid between start_time and end_time.

        Args:
            start_time (str): Start time in format 'YYYY-MM-DD'.
            end_time (str): End time in format 'YYYY-MM-DD'.

        Returns:
            tuple: (dates, times_unix)
                - dates (list): List of datetime objects at 1-second intervals.
                - times_unix (numpy.ndarray): Unix timestamps at 1-second intervals.
        """
        start_dt = datetime.datetime.strptime(start_time, '%Y-%m-%d')
        end_dt = datetime.datetime.strptime(end_time, '%Y-%m-%d')
        delta = end_dt - start_dt
        seconds = int(delta.total_seconds()) + 1
        times_unix = numpy.arange(
            start_dt.timestamp(),
            end_dt.timestamp() + 1,
            1.0
        )
        dates = [datetime.datetime.fromtimestamp(t, datetime.timezone.utc) for t in times_unix]
        return dates, times_unix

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
            self.selected_spacecraft = self.__select_spacecraft(t0r, t1r)
        else:
            self.selected_spacecraft = self.spacecraft

        # for pyspedas trange:
        trange = [
            t0.strftime("%Y-%m-%d/%H:%M:%S"),
            t1.strftime("%Y-%m-%d/%H:%M:%S")
        ]
        # Fetch THEMIS data for selected spacecraft
        probe = spacecrafts[self.selected_spacecraft][2]
        if probe is None:
            raise ValueError(f"THEMIS data not available for {self.selected_spacecraft}")
                
        status, fgm = cdas.get_data(f'TH{probe.upper()}_L2_FGM', [f'th{probe}_fgs_gsm'], t0r, t1r)
        fgm_time = fgm[f'th{probe}_fgs_epoch'][:]

        status, mom = cdas.get_data(f'TH{probe.upper()}_L2_MOM', [f'th{probe}_peem_velocity_gsm', f'th{probe}_peem_density', f'th{probe}_peim_t3_mag'], t0r, t1r)
        
        peem_time = mom[f'th{probe}_peem_epoch'][:]
        peim_time = mom[f'th{probe}_peim_epoch'][:]

        # Load variables
        themis_bfield = f'th{probe}_fgs_gsm'  # Magnetic field in GSM coordinates
        themis_ionT = f'th{probe}_peim_t3_mag'  # Ion temperature in Kelvin
        themis_elec = f'th{probe}_peem_density'  # Electron density
        themis_ivel = f'th{probe}_peem_velocity_gsm'  # Velocity in GSM coordinates

        ThemisB = fgm[themis_bfield]
        Themis_Ne = mom[themis_elec]
        Themis_Vel = mom[themis_ivel]
        Thms_temp = mom[themis_ionT]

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
        vy = numpy.interp(interp_to_time, peem_time_delta, Themis_Vel[:, 1])
        vz = numpy.interp(interp_to_time, peem_time_delta, Themis_Vel[:, 2])
        n = numpy.interp(interp_to_time, peem_time_delta, Themis_Ne)

        # Calculate total temperature from THEMIS ion temperature
        Total_T = numpy.sqrt(numpy.sum(numpy.square(numpy.array(Thms_temp)), axis=1))
        Total_T = numpy.interp(interp_to_time, peim_time_delta, Total_T)

        # Interpolate OMNI temperature to 1-second grid
        omni_times = omni_time_delta
        omni_temp = oT
        omni_temp_filled = omni_temp.copy()
        nan_indices = numpy.isnan(omni_temp)
        if numpy.any(nan_indices):
            omni_temp_filled[nan_indices] = numpy.interp(
                omni_times[nan_indices], omni_times[~nan_indices], omni_temp[~nan_indices]
            )
        Omni_T_int = numpy.interp(interp_to_time, omni_times, omni_temp_filled)

        # Convert to eV
        Omni_temp_ev = Omni_T_int / 11600  # Kelvin to eV

        # Interpolate NaN values in Total_T and Omni_temp_ev
        Tout_interp = self._interpolate_nans(Total_T)
        Omni_temp_ev_interp = self._interpolate_nans(Omni_temp_ev)

        # Fit the model: Omni_temp_ev = a + b0*Tout + b1*W*Tout (W=1)
        W = 1
        X_fit = numpy.vstack([numpy.ones_like(Tout_interp), Tout_interp, W * Tout_interp]).T
        Y_interp = Omni_temp_ev_interp
        params, _, _, _ = numpy.linalg.lstsq(X_fit, Y_interp, rcond=None)
        a_fit, b0_fit, b1_fit = params
        print(f"Fitted constants (interpolated): a = {a_fit}, b0 = {b0_fit}, b1 = {b1_fit}")

        # Calculate new THEMIS ion temperature
        Themis_ion_temp_new = (Omni_temp_ev_interp - a_fit) / (b0_fit + b1_fit * W)
        Themis_ion_temp_new = Themis_ion_temp_new * 11600  # Convert eV back to Kelvin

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
                Themis_ion_temp_new[i] / 1e3,  # Temperature (kK)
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
            trange (list): Time range [start, end].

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

    def _removeBadData(self, data, datanames=['Time', 'Bx', 'By', 'Bz', 'Vx', 'Vy', 'Vz', 'n', 'Temp', 'AE', 'AL', 'AU', 'SYMH', 'BowShockX', 'BowShockY', 'BowShockZ'], hasBeenInterpolated=None):
        """
        Linearly interpolate over bad data (defined by self.bad_data).

        Args:
            data (list): 2D list containing the data.
            datanames (list): List of variable names.
            hasBeenInterpolated (numpy.ndarray, optional): Boolean array tracking interpolated points.

        Returns:
            tuple: (numpy.ndarray of interpolated data, numpy.ndarray of interpolation flags)
        """
        nvar = len(data[0])
        if hasBeenInterpolated is None:
            hasBeenInterpolated = numpy.empty((len(data), nvar-1), dtype=bool)
            hasBeenInterpolated.fill(False)

        for varIdx in range(1, nvar):
            lastValidIndex = -1
            for curIndex, row in enumerate(data):
                if row[varIdx] in self.bad_data or numpy.isnan(row[varIdx]) or numpy.ma.is_masked(row[varIdx]):
                    hasBeenInterpolated[curIndex, varIdx-1] = True
                    if (lastValidIndex == -1) and (curIndex == len(data)-1):
                        print(f"No good elements, setting all values to 0 for variable: {datanames[varIdx]}")
                        data[curIndex][varIdx] = 0.0
                    elif curIndex == len(data)-1:
                        data[curIndex][varIdx] = data[lastValidIndex][varIdx]
                    else:
                        continue
                if (lastValidIndex + 1) == curIndex:
                    data[curIndex][varIdx] = float(row[varIdx])
                else:
                    if lastValidIndex == -1:
                        lastValidIndex = 0
                        data[lastValidIndex][varIdx] = data[curIndex][varIdx]
                    interpolated = numpy.interp(
                        range(lastValidIndex, curIndex),
                        [lastValidIndex, curIndex],
                        [float(data[lastValidIndex][varIdx]), float(data[curIndex][varIdx])]
                    )
                    for j, val in enumerate(interpolated):
                        data[lastValidIndex + j][varIdx] = val
                lastValidIndex = curIndex

        return (numpy.array(data, float), hasBeenInterpolated)

    def _coarseFilter(self, dataArray, hasBeenInterpolated):
        """
        Use coarse noise filtering to remove outliers beyond self.sigma standard deviations.

        Args:
            dataArray (numpy.ndarray): 2D array of solar wind data.
            hasBeenInterpolated (numpy.ndarray): Boolean array tracking interpolated points.

        Returns:
            tuple: (numpy.ndarray of filtered data, numpy.ndarray of interpolation flags)
        """
        stds = []
        means = []
        nvar = len(dataArray[0])
        for varIdx in range(1, nvar):
            stds.append(numpy.nanstd(dataArray[:, varIdx]))
            means.append(numpy.nanmean(dataArray[:, varIdx]))
            lastValidIndex = -1
            for curIndex, row in enumerate(dataArray):
                if abs(means[varIdx-1] - row[varIdx]) > self.sigma * stds[varIdx-1]:
                    hasBeenInterpolated[curIndex, varIdx-1] = True
                    if curIndex == len(dataArray)-1:
                        dataArray[curIndex][varIdx] = dataArray[lastValidIndex][varIdx]
                    else:
                        continue
                if (lastValidIndex + 1) != curIndex:
                    if lastValidIndex == -1:
                        lastValidIndex = 0
                        dataArray[lastValidIndex][varIdx] = dataArray[curIndex][varIdx]
                    interpolated = numpy.interp(
                        range(lastValidIndex, curIndex),
                        [lastValidIndex, curIndex],
                        [float(dataArray[lastValidIndex][varIdx]), float(dataArray[curIndex][varIdx])]
                    )
                    for j, val in enumerate(interpolated):
                        dataArray[lastValidIndex + j][varIdx] = val
                lastValidIndex = curIndex

        return (dataArray, hasBeenInterpolated)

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


    def _deltaMinutes(self, t1, startDate):
        """
        Returns the number of minutes elapsed between t1 and startDate.

        Args:
            t1 (datetime): The end date and time.
            startDate (datetime): The start date and time.

        Returns:
            float: The number of minutes elapsed.
        """
        diff = t1 - startDate
        return (diff.days * 24.0 * 60.0 + diff.seconds / 60.0)
    
    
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

    def main():
        import doctest
        doctest.testmod()

    if __name__ == '__main__':
        main()