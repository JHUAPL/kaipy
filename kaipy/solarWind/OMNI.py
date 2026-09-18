# Custom
import kaipy.transform
from kaipy.solarWind.SolarWind import SolarWind
from kaipy.kdefs import *

# 3rd party
import numpy
from cdasws import CdasWs
from pyspedas import get_data
from urllib.request import urlopen
try:
    # Try the newer import path first (for recent pyspedas versions)
    from pyspedas.projects import kyoto
except ImportError:
    # Fall back to the older import path
    from pyspedas import kyoto

# Standard
import datetime
import os
import re

class OMNI(SolarWind):
    """
    Processes OMNI Solar Wind data from CDAweb [http://cdaweb.gsfc.nasa.gov/].
    Data stored as a kaipy.solarWind.SolarWind object in GSE coordinates.

    Parameters:
        filename (str): The path to the OMNI Solar Wind data.
        doFilter (bool): Flag indicating whether to apply coarse filtering to remove outliers. Default is set to False.
        sigmaVal (float): The number of standard deviations to use for the coarse filtering. Default is to remove data points 3 standard deviation from the mean if doFilter is True.

    Attributes:
        filter (bool): Flag indicating whether filtering is enabled.
        sigma (float): The number of standard deviations used for filtering.
        bad_data (list): List of values considered as bad data.
        data (TimeSeries): TimeSeries object to store the solar wind data.

    Methods:
        __init__(self, filename=None, doFilter=False, sigmaVal=3.0): Initializes the OMNI object.
        __read(self, filename): Reads the solar wind data and stores the results in self.data as TimeSeries objects.
        __readData(self, fh): Reads the variables from the file and returns a 2D array containing the data.
        __appendMetaData(self, date, filename): Adds standard metadata to the data dictionary.
        _removeBadData(self, data, datanames=['Time','Bx','By','Bz','Vx','Vy','Vz','n','Temp','AE','AL','AU','SYMH','BowShockX','BowShockY','BowShockZ'], hasBeenInterpolated=None): Linearly interpolates over bad data in the data array.
        _coarseFilter(self, dataArray, hasBeenInterpolated): Uses coarse noise filtering to remove outliers from the data array.
    """

    def __init__(self, filename=None, doFilter=False, sigmaVal=3.0):
        """
        Initialize the OMNI class.

        Args:
            filename (str, optional): The name of the file to read data from. Defaults to None.
            doFilter (bool, optional): Flag indicating whether to apply filtering. Defaults to False.
            sigmaVal (float, optional): The value of sigma for filtering. Defaults to 3.0.
        """
        SolarWind.__init__(self)

        self.filter = doFilter
        self.sigma = sigmaVal

        self.bad_data = [-999.900,
                         99999.9,  # V
                         9999.99,  # B
                         999.990,  # density
                         1.00000E+07,  # Temperature
                         9999999.0,  # Temperature
                         99999  # Activity indices
                         ]

        self.__read(filename)

    def __read(self, filename):
        """
        Read the solar wind file and store the results in the self.data TimeSeries object.

        Args:
            filename (str): The path to the OMNI Solar Wind file.

        Returns:
            None
        """
        (startDate, dates, data, datanames) = self.__readData(filename)
        (dataArray, hasBeenInterpolated) = self._removeBadData(data,datanames)
        if self.filter:
            (dataArray, hasBeenInterpolated) = self._coarseFilter(dataArray, hasBeenInterpolated)
        self._storeDataDict(dates, dataArray, hasBeenInterpolated)
        self.__appendMetaData(startDate, filename)
        self._appendDerivedQuantities()

        
    def __readData(self, fh):
        """
        Read the solar wind file and store the results in the self.data TimeSeries object.

        Args:
            fh (file handle): The file handle of the OMNI Solar Wind file.

        Returns:
            tuple: A tuple containing the start date, dates, data, and datanames.
            - start date (str): The start date of the data.
            - dates (list): A list of dates.
            - data (list): A 2D list containing the data.
            - datanames (list): A list of variable names.
        """
        #pulling variables from file
        time=fh['Epoch']
        bx=fh['BX_GSE']
        by=fh['BY_GSE']
        bz=fh['BZ_GSE']
        vx=fh['Vx']
        vy=fh['Vy']
        vz=fh['Vz']
        n=fh['proton_density']
        T=fh['T']
        ae=fh['AE_INDEX']
        al=fh['AL_INDEX']
        au=fh['AU_INDEX']
        symh=fh['SYM_H']
        xBow = fh['BSN_x']       #RE
        yBow = fh['BSN_y']       #RE
        zBow = fh['BSN_z']       #RE

        dates = []
        rows = []
        for i in range(len(time)):
          
            startTime = time[0]
            #calculating minutes from the start time
            nMin = self._deltaMinutes(time[i],startTime)

            data = [nMin,bx[i],by[i],bz[i],vx[i],vy[i],vz[i],n[i],T[i],ae[i],al[i],au[i],symh[i],xBow[i],yBow[i],zBow[i]]

            dates.append( time[i] )
            rows.append( data )

        datanames = ['Time','Bx','By','Bz','Vx','Vy','Vz','n','Temperature','AE','AL','AU','SYMH','BowShockX','BowShockY','BowShockZ']

        return (startTime, dates, rows, datanames)

    def __appendMetaData(self, date, filename):
        """
        Add standard metadata to the data dictionary.

        Args:
            date (str): The start date of the data.
            filename (str): The path to the OMNI Solar Wind file.

        Returns:
            None
        """
        metadata = {'Model': 'OMNI',
                    'Source': filename,
                    'Date processed': datetime.datetime.now(),
                    'Start date': date
                    }
        
        self.data.append(key='meta',
                         name='Metadata for OMNI Solar Wind file',
                         units='n/a',
                         data=metadata)

    def _removeBadData(self, data, datanames=['Time','Bx','By','Bz','Vx','Vy','Vz','n','Temp','AE','AL','AU','SYMH','BowShockX','BowShockY','BowShockZ'], hasBeenInterpolated = None):
        """
        Linearly interpolate over bad data (defined by self.bad_data
        list) for each variable in dataStrs.
        
        Args:
            data (list): A 2D list containing the data.
        
        Returns:
            numpy.ndarray: Interpolated floating-point numpy array.
            numpy.ndarray: 2D array that identifies if bad values were removed/interpolated.

        Note:
            This is remarkably similar to __coarseFilter!
            Refactoring to keep it DRY wouldn't be a bad idea. . .
        """
        #assert( len(data[0]) == 13 )
        nvar = len(data[0])
        if (hasBeenInterpolated is None):
            hasBeenInterpolated = numpy.empty((len(data), nvar-1))
            hasBeenInterpolated.fill(False)

        for varIdx in range(1,nvar):

            lastValidIndex = -1
            for curIndex,row in enumerate(data):
                if numpy.isclose(numpy.float32(row[varIdx]), numpy.float32(self.bad_data)).any() or numpy.isnan(row[varIdx]) or numpy.ma.is_masked(row[varIdx]):
                    # This item has bad data.
                    hasBeenInterpolated[curIndex, varIdx-1] = True
                    if (lastValidIndex == -1) & (curIndex == len(data)-1):
                        # Data does not have at least one valid element!
                        # Setting all values to 0 so that file can still be made
                        print("No good elements, setting all values to 0 for variable: ", datanames[varIdx])
                        data[curIndex][varIdx] = 0.
                        #raise Exception("First & Last datapoint(s) in OMNI "+
                        #                  "solar wind file are invalid.  Not sure "+
                        #                  "how to interpolate across bad data.")
                    elif (curIndex == len(data)-1):
                        # Clamp last bad data to previous known good data.
                        data[curIndex][varIdx] = data[lastValidIndex][varIdx]
                    else:
                        # Note the bad data & skip this element for now.
                        # We will linearly interpolate between valid data
                        continue

                # At this point, curIndex has good data.
                if (lastValidIndex+1) == curIndex:
                    # Set current element containing good data.
                    data[curIndex][varIdx] = float( row[varIdx] )
                else:
                    # If first index is invalid, clamp to first good value.
                    if lastValidIndex == -1:
                        lastValidIndex = 0
                        data[lastValidIndex][varIdx] = data[curIndex][varIdx]

                    # Linearly interpolate over bad data.
                    interpolated = numpy.interp(range(lastValidIndex, curIndex), # x-coords of interpolated values
                                                [lastValidIndex, curIndex],  # x-coords of data.
                                                [float(data[lastValidIndex][varIdx]), float(data[curIndex][varIdx])]) # y-coords of data.
                    # Store the results.
                    for j,val in enumerate(interpolated):
                        data[lastValidIndex+j][varIdx] = val
                lastValidIndex = curIndex

        return (numpy.array(data, float), hasBeenInterpolated)

    def _coarseFilter(self, dataArray, hasBeenInterpolated):
        """
        Use coarse noise filtering to remove values outside the number
        deviations (set by self.sigma) from mean of all values in the plotted time
        interval.

        Args:
            dataArray (numpy.ndarray): 2D numpy array. Each row is a list containing [nMinutes, Bx, By, Bz, Vx, Vy, Vz, rho, temp, ae, al, au, symh].
            hasBeenInterpolated (numpy.ndarray): 2D boolean array. Each row is a list of boolean values denoting whether dataArray[:,1:9] was derived/interpolated from the raw data (i.e., bad points removed).

        Returns:
            numpy.ndarray: Same structure as input array with bad elements removed.
            numpy.ndarray: Same as input array with interpolated values stored.

        Note:
            This is remarkably similar to _removeBadData!
            Refactoring to keep it DRY wouldn't be a bad idea...
        """
        
        stds = []
        means = []
        nvar = len(dataArray[0])
        for varIdx in range(1,nvar):
            stds.append( numpy.nanstd(dataArray[:,varIdx]) )
            means.append( numpy.nanmean(dataArray[:,varIdx]) )
            
            # Linearly interpolate over data that exceeds # of standard
            # deviations from the mean set by self.sigma (default = 3)
            lastValidIndex = -1
            for curIndex,row in enumerate(dataArray):
                # Are we outside set # of deviations from mean?
                if abs(means[varIdx-1] - row[varIdx]) > self.sigma*stds[varIdx-1]:
                    hasBeenInterpolated[curIndex, varIdx-1] = True
                    if (curIndex == len(dataArray)-1):
                        # Clamp last bad data to previous known good data.
                        dataArray[curIndex][varIdx] = dataArray[lastValidIndex][varIdx]
                    else:
                        # Note the bad data & skip this element for now.
                        # We will linearly interpolate between valid data
                        continue

                if (lastValidIndex+1) != curIndex:
                    # If first index is invalid, clamp to first good value.
                    if lastValidIndex == -1:
                        lastValidIndex = 0
                        dataArray[lastValidIndex][varIdx] = dataArray[curIndex][varIdx]

                    # Linearly interpolate over bad data.
                    interpolated = numpy.interp(range(lastValidIndex, curIndex), # x-coords of interpolated values
                                                [lastValidIndex, curIndex],  # x-coords of data.
                                                [float(dataArray[lastValidIndex][varIdx]), float(dataArray[curIndex][varIdx])]) # y-coords of data.
                    # Store the results.
                    for j,val in enumerate(interpolated):
                        dataArray[lastValidIndex+j][varIdx] = val
                lastValidIndex = curIndex

        return (dataArray, hasBeenInterpolated)

    def _storeDataDict(self, dates, dataArray, hasBeenInterpolated):
        """
        Populate self.data TimeSeries object via the 2D dataArray read from file.

        Args:
            dates (list): A list of dates.
            dataArray (numpy.ndarray): 2D numpy array containing the solar wind data.

        Returns:
            None
        """
        self._gse2gsm(dates, dataArray)

        self.data.append('time_min', 'Time (Minutes since start)', 'min', dataArray[:,0])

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
            t1 (datetime.datetime): The end date and time.
            startDate (datetime.datetime): The start date and time.

        Returns:
            float: The number of minutes elapsed.
        """
        diff = t1 - startDate

        return (diff.days*24.0*60.0 + diff.seconds/60.0)

    def _gse2gsm(self, dates, dataArray):
        """
        Transform magnetic field B and velocity V from GSE to GSM
        coordinates. Store the results by overwriting the contents of the dataArray.

        Args:
            dates (list): A list of dates.
            dataArray (numpy.ndarray): 2D numpy array containing the solar wind data.

        Returns:
            None
        """
        for i,data in enumerate(dataArray):
            d = dates[i]

            # Update magnetic field
            b_gsm = kaipy.transform.GSEtoGSM(data[1], data[2], data[3], d)        
            data[1] = b_gsm[0]
            data[2] = b_gsm[1]
            data[3] = b_gsm[2]

            # Update Velocity
            v_gsm = kaipy.transform.GSEtoGSM(data[4], data[5], data[6], d)
            data[4] = v_gsm[0]
            data[5] = v_gsm[1]
            data[6] = v_gsm[2]

            # Update Bowshock Location
            bs_gsm = kaipy.transform.GSEtoGSM(data[13], data[14], data[15], d)
            data[13] = bs_gsm[0]
            data[14] = bs_gsm[1]
            data[15] = bs_gsm[2]

    def _readDst(self,startTime,endTime):
        """
        Reads the 'dst.dat' file and extracts the DST values within the specified time range.

        Args:
        startTime (datetime): The start time of the desired time range.
        endTime (datetime): The end time of the desired time range.

        Returns:
        tuple: A tuple containing two lists - 'dsttime' and 'dst'. 'dsttime' contains the datetime objects within the specified time range, and 'dst' contains the corresponding DST values.
        """
        dstfile = open("dst.dat",'r')
        text = dstfile.readlines()
        for i,j in enumerate(text):
            if j[0] == '2':
                iskip = i
                break
        dstfile.close()

        dat = numpy.genfromtxt("dst.dat",skip_header=iskip, autostrip=True,dtype=None,encoding='utf-8')
        dsttime = []
        dst = []
        fmt='%Y-%m-%dT%H:%M:%S.000'
        for i in dat:
            timestr = i[0]+"T"+i[1]
            currenttime = datetime.datetime.strptime(timestr,fmt)
            if currenttime >= startTime and currenttime <= endTime:
                dsttime.append(currenttime)
                dst.append(i[3])

        return (dsttime, dst)

    def _getDst(self,startTime,endTime):
        """
        Obtains DST values within the specified time range via pyspedas

        Args:
        startTime (datetime): The start time of the desired time range.
        endTime (datetime): The end time of the desired time range.

        Returns:
        tuple: A tuple containing two lists - 'dsttime' and 'dst'. 'dsttime' contains the datetime objects within the specified time range, and 'dst' contains the corresponding DST values.
        """
        # round start String down
        startStr = startTime.strftime('%Y-%m-%d')
        aware_start = startTime.replace(tzinfo=datetime.timezone.utc)
        # round end string up
        endStr   = (endTime + datetime.timedelta(days=1)).strftime('%Y-%m-%d')
        aware_end = endTime.replace(tzinfo=datetime.timezone.utc)

        dst_vars = kyoto.dst(trange=[startStr,endStr])
        dat = get_data('kyoto_dst')

        dsttime = []
        dst = []
        for i in range(len(dat[0])):
            currenttime = datetime.datetime.fromtimestamp(dat[0][i],datetime.timezone.utc)
            currenttime = currenttime.astimezone(datetime.timezone.utc)
            if currenttime >= aware_start and currenttime <= aware_end:
                dt = datetime.datetime(currenttime.year,currenttime.month,currenttime.day,currenttime.hour,currenttime.minute,currenttime.second)
                dsttime.append(dt)
                dst.append(dat[1][i])
        return (dsttime, dst)


class OMNIW(OMNI):
    """
    OMNIW Solar Wind file from CDAweb [http://cdaweb.gsfc.nasa.gov/].
    Data stored in GSE coordinates.

    Args:
        fWIND (str): Path to the WIND file.
        doFilter (bool): Flag indicating whether to apply filtering to the data.
        sigmaVal (float): Sigma value for the filtering.
        windowsize (int): Size of the window for data interpolation.

    Attributes:
        filter (bool): Flag indicating whether filtering is applied.
        sigma (float): Sigma value for the filtering.
        windowsize (int): Size of the window for data interpolation.
        bad_data (list): List of values considered as bad data.
        good_quality (list): List of values considered as good quality.
        data (TimeSeries): TimeSeries object to store the solar wind data.

    Methods:
        __init__(self, fWIND=None, doFilter=False, sigmaVal=3.0, windowsize=5): Constructor method.
        __read(self, fWIND): Read the solar wind file and store results in self.data TimeSeries object.
        __readWData(self, fWIND): Read the WIND data from file.
        __readOData(self, t0r, t1r): Read the OMNI data from CDAWeb.
        __appendMetaData(self, date, filename): Add standard metadata to the data dictionary.
        __combineData(self, Wdates, WdataArray, WhasBeenInterpolated, Odates, OdataArray, OhasBeenInterpolated): Combine the WIND and OMNI data.

    """

    # Canonical field name -> regex tried against each OMNIWeb custom-subset .fmt item's
    # free-text label (case-insensitive, order-independent). A user's custom subset request
    # can list columns in any order and include extra items OMNIW doesn't need (e.g. "Flow
    # speed") -- every label is checked against every pattern, so position never matters and
    # unrecognized items are simply ignored rather than rejected.
    _WIND_FIELD_PATTERNS = {
        'year': r'^year\b',
        'doy': r'^day\b',
        'hour': r'^hour\b',
        'minute': r'^min(ute)?\b',
        'bx': r'^bx\b',
        'by': r'^by\b',
        'bz': r'^bz\b',
        'vx': r'^vx\b',
        'vy': r'^vy\b',
        'vz': r'^vz\b',
        'n': r'^(proton\s+density|density)\b',
        'temperature': r'^temp(erature)?\b',
        'x_target': r'^x\s*\(?\s*(target|bsn)\b',
        'y_target': r'^y\s*\(?\s*(target|bsn)\b',
        'z_target': r'^z\s*\(?\s*(target|bsn)\b',
    }
    # Human-readable description of each field OMNIW actually needs -- used only to build a
    # clear "you're missing X" error naming what to add to the OMNIWeb custom-subset request.
    _WIND_FIELD_DESCRIPTIONS = {
        'year': 'Year',
        'doy': 'Day (day of year)',
        'hour': 'Hour',
        'minute': 'Minute',
        'bx': 'BX, nT (GSE)',
        'by': 'BY, nT (GSE)',
        'bz': 'BZ, nT (GSE)',
        'vx': 'Vx Velocity, km/s (GSE)',
        'vy': 'Vy Velocity, km/s (GSE)',
        'vz': 'Vz Velocity, km/s (GSE)',
        'n': 'Proton Density, n/cc',
        'temperature': 'Temperature, K',
        'x_target': 'X (target/BSN), Re',
        'y_target': 'Y (target/BSN), Re',
        'z_target': 'Z (target/BSN), Re',
    }
    # Bx is frame-invariant under the shared-X-axis GSE<->GSM rotation; By/Bz/Vy/Vz are not --
    # OMNIW's whole pipeline (see class docstring) assumes GSE, so these need checking.
    _WIND_REQUIRES_GSE = ('by', 'bz', 'vy', 'vz')

    @staticmethod
    def __resolve_wind_file_pair(fWIND):
        """
        Given either half of an OMNIWeb custom-subset file pair (the '.lst' data file or its
        companion '.fmt' format file), return (lst_path, fmt_path) -- erroring clearly if the
        other half can't be found alongside it (OMNIWeb always produces both with matching
        basenames).
        """
        base, ext = os.path.splitext(fWIND)
        ext_lower = ext.lower()
        if ext_lower == '.lst':
            lst_path, fmt_path = fWIND, base + '.fmt'
        elif ext_lower == '.fmt':
            fmt_path, lst_path = fWIND, base + '.lst'
        else:
            raise ValueError(
                f"-fn must point to an OMNIWeb custom-subset '.lst' (data) or '.fmt' (format) "
                f"file -- got {fWIND!r}, which has neither extension."
            )
        if not os.path.isfile(lst_path):
            raise FileNotFoundError(
                f"WIND data file not found: {lst_path!r} (resolved from -fn={fWIND!r})"
            )
        if not os.path.isfile(fmt_path):
            raise FileNotFoundError(
                f"WIND format file not found: {fmt_path!r} (resolved from -fn={fWIND!r}) -- "
                f"OMNIWeb custom-subset requests always produce a '.lst'/'.fmt' pair with "
                f"matching basenames; re-download both files together."
            )
        return lst_path, fmt_path

    @classmethod
    def __parse_wind_fmt_file(cls, fmt_path):
        """
        Parse an OMNIWeb custom-subset '.fmt' file into an ordered list of
        {'index', 'label', 'format', 'width', 'canonical'} dicts, one per data column in the
        file's own column order ('index' is the 1-based position used to slice the matching
        '.lst' file). 'canonical' is the recognized field name (_WIND_FIELD_PATTERNS) or None
        for an item the user included that OMNIW doesn't need (e.g. 'Flow speed') -- extra
        items are fine and simply carried through unused. Column order is NOT assumed to match
        any particular layout: every label is matched against every pattern regardless of its
        position, so a custom subset can list required fields in any order.

        Raises ValueError listing every missing required field at once if any of
        _WIND_FIELD_DESCRIPTIONS isn't present, or if a By/Bz/Vy/Vz item is explicitly GSM
        (OMNIW requires GSE).
        """
        item_re = re.compile(r'^\s*(\d+)\s+(.+?)\s+([IF]\d+(?:\.\d+)?)\s*$')
        items = []
        with open(fmt_path) as f:
            for line in f:
                m = item_re.match(line)
                if not m:
                    continue
                index, label, fmt_code = m.groups()
                width = int(re.match(r'^[IF](\d+)', fmt_code).group(1))
                canonical = None
                for name, pattern in cls._WIND_FIELD_PATTERNS.items():
                    if re.search(pattern, label, re.IGNORECASE):
                        canonical = name
                        break
                items.append({
                    'index': int(index), 'label': label, 'format': fmt_code,
                    'width': width, 'canonical': canonical,
                })

        found = {item['canonical'] for item in items if item['canonical'] is not None}
        missing = [name for name in cls._WIND_FIELD_DESCRIPTIONS if name not in found]
        if missing:
            missing_desc = '\n'.join(f"  - {cls._WIND_FIELD_DESCRIPTIONS[name]}" for name in missing)
            found_desc = '\n'.join(f"  {it['index']}: {it['label']} ({it['format']})" for it in items)
            raise ValueError(
                f"WIND format file {fmt_path!r} is missing required column(s):\n{missing_desc}\n\n"
                f"Regenerate the OMNIWeb custom-subset request to also include the above (or "
                f"double check they weren't requested under a different label). Columns "
                f"actually found in this file:\n{found_desc}"
            )

        for name in cls._WIND_REQUIRES_GSE:
            label = next(it['label'] for it in items if it['canonical'] == name)
            if re.search(r'\bgsm\b', label, re.IGNORECASE) and not re.search(r'\bgse\b', label, re.IGNORECASE):
                raise ValueError(
                    f"WIND format file {fmt_path!r}: column {label!r} is in GSM coordinates, "
                    f"but OMNIW requires GSE for By/Bz/Vy/Vz. Regenerate the OMNIWeb "
                    f"custom-subset request using the GSE component instead."
                )

        return items

    @staticmethod
    def __read_wind_lst_file(lst_path, fmt_items):
        """
        Parse a '.lst' file using the fixed-width column layout derived from its '.fmt' file
        (fmt_items, from __parse_wind_fmt_file). OMNIWeb custom-subset files pack each column
        to its exact declared Fortran field width with no guaranteed delimiter between adjacent
        columns (a value filling its full width abuts the next field with zero separating
        space), so this slices by character position rather than splitting on whitespace.
        Returns {canonical_name: 1D float array}, one entry per recognized column -- columns
        present in the file but not needed by OMNIW are parsed but simply left out of the
        result.
        """
        widths = [item['width'] for item in fmt_items]
        starts = numpy.cumsum([0] + widths[:-1])
        ends = numpy.cumsum(widths)

        rows = []
        with open(lst_path) as f:
            for line in f:
                if not line.strip():
                    continue
                rows.append([float(line[s:e]) for s, e in zip(starts, ends)])
        data_array = numpy.array(rows)

        return {
            item['canonical']: data_array[:, item['index'] - 1]
            for item in fmt_items if item['canonical'] is not None
        }

    def __init__(self, fWIND=None, t0=None, t1=None, doFilter=False, sigmaVal=3.0, windowsize=5):
        """
        Initialize the OMNI class.

        Args:
            fWIND (str): Path to an OMNIWeb custom-subset file -- either the '.lst' (data) or
                '.fmt' (format) file of the pair; whichever one is given, its companion is
                located automatically alongside it (same basename, same directory). The .fmt
                file is parsed to determine which column is which and to confirm every field
                OMNIW needs is present, regardless of the order columns were requested in or
                whether extra optional columns were also included. Default is None (fetch the
                equivalent data automatically from SPDF's high-res OMNI WIND-specific product
                instead of reading a local file).
            doFilter (bool): Flag indicating whether to apply filtering. Default is False.
            sigmaVal (float): Sigma value for filtering. Default is 3.0.
            windowsize (int): Size of the window for filtering. Should be odd and centered on index. Default is 5.
        """
        SolarWind.__init__(self)

        self.filter = doFilter
        self.sigma = sigmaVal
        self.windowsize = windowsize
        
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
        self.good_quality = [4098,14338]
        
        self.__read(t0,t1,fWIND=fWIND)

    def __read(self, t0,t1,fWIND=None):
        """
        Read the solar wind file and store the results in the self.data TimeSeries object.

        Args:
            fWIND (str): Path to the solar wind data file.

        Returns:
            tuple: A tuple containing the start date, end date, WIND dates, and WIND data.

        Raises:
            Exception: If the WIND and OMNI data have different variables or different times.
        """
        (startDate, endDate, Wdates, Wdata) = self.__readWData(t0,t1,fWIND=fWIND)
        (Odates, Odata) = self.__readOData(startDate,endDate)
        (WdataArray, WhasBeenInterpolated) = self._removeBadData(Wdata)
        (OdataArray, OhasBeenInterpolated) = self._removeBadData(Odata)
        (dates,dataArray, hasBeenInterpolated, dataOrigin) = self.__combineData(Wdates,WdataArray,WhasBeenInterpolated,Odates,OdataArray,OhasBeenInterpolated,t0,t1)
        (dataArray, hasBeenInterpolated) = self._removeBadData(dataArray,hasBeenInterpolated)
        if self.filter:
            (dataArray, hasBeenInterpolated) = self._coarseFilter(dataArray, hasBeenInterpolated)
        self._storeDataDict(dates, dataArray, hasBeenInterpolated)
        self.__appendMetaData(startDate, fWIND)
        self._appendDerivedQuantities()

        
    def __readWData(self, t0,t1,fWIND=None):
        """
        Returns a 2D array (of strings) containing data from the file.
        """

        cdas = CdasWs()

        if fWIND is not None:
            print('Retrieving solar wind data from WIND file')
            lst_path, fmt_path = self.__resolve_wind_file_pair(fWIND)
            fmt_items = self.__parse_wind_fmt_file(fmt_path)
            cols = self.__read_wind_lst_file(lst_path, fmt_items)
            ntimes = len(cols['year'])

            yrs = cols['year']
            doy = cols['doy']
            hrs = cols['hour']
            mns = cols['minute']
            bx  = cols['bx']            #nT
            by  = cols['by']            #nT
            bz  = cols['bz']            #nT
            vx  = cols['vx']            #km/s
            vy  = cols['vy']            #km/s
            vz  = cols['vz']            #km/s
            n   = cols['n']             #n/cc
            T   = cols['temperature']   #K
            xBow   = cols['x_target']   #RE
            yBow   = cols['y_target']   #RE
            zBow   = cols['z_target']   #RE

        else:
            print('Retrieving OMNI propagated WIND data from OMNIWeb')
            yrs,doy,hrs,mns,bx,by,bz,vx,vy,vz,n,T,xBow,yBow,zBow =self.__getOMNIWIND(t0,t1)
            ntimes = len(yrs)

        t0w = datetime.datetime(int(yrs[0]),1,1,hour=int(hrs[0]),minute=int(mns[0])) + datetime.timedelta(int(doy[0])-1)
        t1w = datetime.datetime(int(yrs[-1]),1,1,hour=int(hrs[-1]),minute=int(mns[-1])) + datetime.timedelta(int(doy[-1])-1)
        t0r = t0w.strftime("%Y-%m-%dT%H:%M:%SZ")
        t1r = t1w.strftime("%Y-%m-%dT%H:%M:%SZ")
        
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
        
        #oxBow = oxBow*1e5/Re_cgs #km -> cm -> Re
        #oyBow = oyBow*1e5/Re_cgs #km -> cm -> Re
        #ozBow = ozBow*1e5/Re_cgs #km -> cm -> Re

        dates = []
        rows  = []
        
        for i in range(ntimes):
            currentTime = datetime.datetime(int(yrs[i]),1,1,hour=int(hrs[i]),minute=int(mns[i])) + datetime.timedelta(int(doy[i])-1)
            #calculating minutes from the start time
            nMin = self._deltaMinutes(currentTime,t0)

            if (xBow[i] in self.bad_data) or (yBow[i] in self.bad_data) or (zBow[i] in self.bad_data):
                data = [nMin,bx[i],by[i],bz[i],vx[i],vy[i],vz[i],n[i],T[i],ae[i],al[i],au[i],symh[i],oxBow[i],oyBow[i],ozBow[i]]
            else:
                data = [nMin,bx[i],by[i],bz[i],vx[i],vy[i],vz[i],n[i],T[i],ae[i],al[i],au[i],symh[i],xBow[i],yBow[i],zBow[i]]

            dates.append( currentTime )
            rows.append( data )

        return (t0r, t1r, dates, rows)

    def __readOData(self, t0r,t1r):
        """
        Returns a 2D array (of strings) containing data from the file.
        
        Args:
            t0r (str): Start date in the format "%Y-%m-%dT%H:%M:%SZ".
            t1r (str): End date in the format "%Y-%m-%dT%H:%M:%SZ".
        
        Returns:
            tuple: A tuple containing the dates and rows of data.
        """
        
        cdas = CdasWs()
        
        #obtain 1 minute resolution observations from OMNI dataset
        print('Retrieving OMNI solar wind data from CDAWeb')
        status,fh = cdas.get_data(
           'OMNI_HRO_1MIN',
            ['BX_GSE','BY_GSE','BZ_GSE',
            'Vx','Vy','Vz',
            'proton_density','T',
            'AE_INDEX','AL_INDEX','AU_INDEX','SYM_H',
            'BSN_x','BSN_y','BSN_z'],
            t0r,t1r)
        
        #pulling variables from cdaweb        
        time=fh['Epoch']
        bx=fh['BX_GSE']
        by=fh['BY_GSE']
        bz=fh['BZ_GSE']
        vx=fh['Vx']
        vy=fh['Vy']
        vz=fh['Vz']
        n=fh['proton_density']
        T=fh['T']
        ae=fh['AE_INDEX']
        al=fh['AL_INDEX']
        au=fh['AU_INDEX']
        symh=fh['SYM_H']
        xBow = fh['BSN_x']       #RE
        yBow = fh['BSN_y']       #RE
        zBow = fh['BSN_z']       #RE

        #xBow = xBow*1e5/Re_cgs #km -> cm -> Re
        #yBow = yBow*1e5/Re_cgs #km -> cm -> Re
        #zBow = zBow*1e5/Re_cgs #km -> cm -> Re

        dates = []
        rows = []
        startTime = time[0]
        self.startTime = startTime
        for i in range(len(time)):
          
            #calculating minutes from the start time
            nMin = self._deltaMinutes(time[i],startTime)

            data = [nMin,bx[i],by[i],bz[i],vx[i],vy[i],vz[i],n[i],T[i],ae[i],al[i],au[i],symh[i],xBow[i],yBow[i],zBow[i]]

            dates.append( time[i] )
            rows.append( data )
        

        return (dates, rows)
        
    def __appendMetaData(self, date, filename):
        """
        Add standard metadata to the data dictionary.

        Args:
            date (str): Date of data processing.
            filename (str): Name of the source file.

        Returns:
            None

        """
        metadata = {'Model': 'OMNIW',
                    'Source': filename,
                    'Date processed': datetime.datetime.now(),
                    'Start date': self.startTime,
                    }
        
        self.data.append(key='meta',
                         name='Metadata for WIND Solar Wind file',
                         units='n/a',
                         data=metadata)
        
    def __getOMNIWIND(self, t0, t1):
        """
        Get the OMNI propagated WIND solar wind data for the specified time range.

        Args:
            t0 (datetime): Start time.
            t1 (datetime): End time.

        Returns:
            tuple: A tuple containing the years, days of year, hours, minutes, and solar wind data.
        """
        # URL to read from
        url = f'https://spdf.gsfc.nasa.gov/pub/data/omni/high_res_omni/sc_specific/wind_min_b{t0.year}.txt'
        # Check if the file exists and is accessible
        try:
            with urlopen(url) as response:
                pass
        except:
            raise RuntimeError(f"OMNI WIND data for {t0.year} is missing or inaccessible.")

        # Field widths from the Fortran format
        field_widths = [
            4, 4, 3, 3, 4, 4, 4, 7,       # I4, I4, 2I3, 2I4, F4.1, I7
            6, 6, 6,                     # 3F6.2
            8, 8, 8, 8, 8, 8,            # 6F8.2
            7, 6, 8, 8,                  # I7, F6.2, 2F8.2
            4,                           # I4
            8, 8, 8, 8,                  # 4F8.1
            7, 9,                        # F7.2, F9.0
            8, 8, 8,                     # 3F8.2
            8, 8, 8, 8,                  # 4F8.2
            7, 7                        # 2I7
        ]
        columns_info = [
            ("year",               "I4",     "Year: 1995 ... 2010"),
            ("doy",                "I4",     "Day of year: 1 ... 365/366"),
            ("hour",               "I3",     "Hour: 0 ... 23"),
            ("minute",             "I3",     "Minute: 0 ... 59 (start of average)"),
            ("npts_imf_avg",       "I4",     "# of points in IMF averages"),
            ("pct_interp",         "I4",     "Percent interpolated (see footnote A)"),
            ("cpmv_flag",          "F4.1",   "CP/MV Flag (see footnote A)"),
            ("timeshift",          "I7",     "Timeshift, seconds"),
            ("phasen_x",           "F6.2",   "Phase front normal X (GSE unit vector, X > 0)"),
            ("phasen_y",           "F6.2",   "Phase front normal Y (GSE unit vector)"),
            ("phasen_z",           "F6.2",   "Phase front normal Z (GSE unit vector)"),
            ("b_scalar",           "F8.2",   "Scalar B (nT)"),
            ("bx_gse",             "F8.2",   "Bx (nT) in GSE"),
            ("by_gse",             "F8.2",   "By (nT) in GSE"),
            ("bz_gse",             "F8.2",   "Bz (nT) in GSE"),
            ("by_gsm",             "F8.2",   "By (nT) in GSM"),
            ("bz_gsm",             "F8.2",   "Bz (nT) in GSM"),
            ("rms_timeshift",      "I7",     "RMS of timeshift (sec)"),
            ("rms_phasen",         "F6.2",   "RMS of phase front normal (unitless)"),
            ("rms_b_scalar",       "F8.2",   "RMS of scalar B (nT)"),
            ("rms_b_vector",       "F8.2",   "RMS of magnetic field vector (nT)"),
            ("npts_plasma_avg",    "I4",     "# of points in plasma averages"),
            ("v_flow",             "F8.1",   "Flow speed (km/s)"),
            ("vx",                 "F8.1",   "Vx (km/s) in GSE"),
            ("vy",                 "F8.1",   "Vy (km/s) in GSE"),
            ("vz",                 "F8.1",   "Vz (km/s) in GSE"),
            ("density",            "F7.2",   "Proton density (n/cc)"),
            ("temperature",        "F9.0",   "Proton temperature (K)"),
            ("sc_x",               "F8.2",   "Spacecraft X (GSE, Re)"),
            ("sc_y",               "F8.2",   "Spacecraft Y (GSE, Re)"),
            ("sc_z",               "F8.2",   "Spacecraft Z (GSE, Re)"),
            ("target_x",           "F8.2",   "Target X (GSE, Re)"),
            ("target_y",           "F8.2",   "Target Y (GSE, Re)"),
            ("target_z",           "F8.2",   "Target Z (GSE, Re)"),
            ("rms_target",         "F8.2",   "RMS of target location (Re)"),
            ("dbot1",              "I7",     "DBOT1 (sec, see footnote C)"),
            ("dbot2",              "I7",     "DBOT2 (sec, see footnote C)")
        ]

        # Get cumulative start and end positions for slicing
        starts = np.cumsum([0] + field_widths[:-1])
        ends = np.cumsum(field_widths)

        # Helper function to slice line into float values
        def parse_line(line):
            return [float(line[start:end]) for start, end in zip(starts, ends)]

        # Read and parse the data
        with urlopen(url) as response:
            data = [
                parse_line(line.decode("utf-8"))
                for line in response
                if not line.startswith(b"#") and len(line.strip()) >= sum(field_widths)
            ]

        # Convert list of lists to NumPy array
        data_array = np.array(data)
        # Convert array to dictionary with column names
        data_dict = {name: data_array[:, i] for i, (name, _, _) in enumerate(columns_info)}
        column_docs = {name: comment for name, _, comment in columns_info}

         # Extract time components
        years = data_dict["year"].astype(int)
        doys  = data_dict["doy"].astype(int)
        hours = data_dict["hour"].astype(int)
        mins  = data_dict["minute"].astype(int)

        # Convert to datetime objects (vectorized)
        datetimes = np.array([
            datetime.datetime(year, 1, 1) + datetime.timedelta(days=int(doy - 1),hours=int(hr), minutes=int(mn))
            for year, doy, hr, mn in zip(years, doys, hours, mins)
        ])

        # Boolean mask
        mask = (datetimes >= t0) & (datetimes <= t1)

        return (data_dict['year'][mask],data_dict['doy'][mask],data_dict['hour'][mask],data_dict['minute'][mask],
                data_dict['bx_gse'][mask],data_dict['by_gse'][mask],data_dict['bz_gse'][mask],
                data_dict['vx'][mask],data_dict['vy'][mask],data_dict['vz'][mask],data_dict['density'][mask],data_dict['temperature'][mask],
                data_dict['target_x'][mask],data_dict['target_y'][mask],data_dict['target_z'][mask])
       
    def __combineData(self,Wdates,WdataArray,WhasBeenInterpolated,Odates,OdataArray,OhasBeenInterpolated,t0,t1):
        """
        This method combines the W data with the O data.
        Starting with the OMNI data, if there is a window of consecutive missing data
        of size windowsize, then use the W data to fill in the missing values (if the W data is good).
        
        Returns:
            tuple: A tuple containing the combined dates, dataArray, hasBeenInterpolated, and dataOrigin.
        """
        
        nvarW = len(WdataArray[0])
        nvarO = len(OdataArray[0])
        ntimesW = len(WdataArray[:,0])
        ntimesO = len(OdataArray[:,0])
        windowsize = self.windowsize
        
        if (nvarW != nvarO): raise Exception("Error: W and O have different vars")
        if (ntimesW != ntimesO): raise Exception("Error: W and O have different times")
        dates = Wdates
        hasBeenInterpolated = OhasBeenInterpolated
        dataArray = OdataArray
        dataOrigin = numpy.empty(numpy.shape(hasBeenInterpolated)) #0 is interpolated. 1 is OMNI, 2 is WIND
        
        halfwindow = int((windowsize-1)/2)
        for varIdx in range(1,nvarO):
            for curIndex,row in enumerate(WdataArray):
                if OhasBeenInterpolated[curIndex,varIdx-1]:
                    # Replace only if the whole window is missing data
                    if (OhasBeenInterpolated[curIndex-halfwindow:curIndex+halfwindow,varIdx-1].all() or OhasBeenInterpolated[curIndex:min(curIndex+windowsize,ntimesO),varIdx-1].all() or OhasBeenInterpolated[max(0,curIndex-windowsize+1):curIndex+1,varIdx-1].all()):
                        #Check if W is interpolated
                        if not WhasBeenInterpolated[curIndex,varIdx-1]:
                            dataArray[curIndex,varIdx] = row[varIdx]
                            dataArray[curIndex,-3:] = row[-3:]
                            # Use W if W was not interpolated
                            dataOrigin[curIndex,varIdx-1] = 2
                            dataOrigin[curIndex,-3:] = 2
                            hasBeenInterpolated[curIndex,varIdx-1] = False
                            hasBeenInterpolated[curIndex,-3:] = False
                        else:
                            # use the already interpolated value if W was bad
                            dataOrigin[curIndex,varIdx-1] = 0
                            # let's set it to a bad value so it reinterpolates
                            dataArray[curIndex,varIdx] = -1e31
                    else:
                        # use original OMNI if no interp
                        dataOrigin[curIndex,varIdx-1] = 0
                        # let's set it to a bad value so it reinterpolates
                        dataArray[curIndex,varIdx] = -1e31
                else:
                    # use original OMNI if no interp
                    dataOrigin[curIndex,varIdx-1] = 1

        # Make sure dates is a NumPy array
        dates = np.array(dates)
        
        # Create a boolean mask
        mask = (dates > t0) & (dates < t1)

        # Apply mask to all arrays
        dates_filtered = dates[mask]
        dataArray_filtered = dataArray[mask,...]
        hasBeenInterpolated_filtered = hasBeenInterpolated[mask,...]
        dataOrigin_filtered = dataOrigin[mask,...]

        return (dates_filtered,dataArray_filtered, hasBeenInterpolated_filtered, dataOrigin_filtered)
         
def main():
    import doctest
    doctest.testmod()

if __name__ == '__main__':
    main()


class OMNIA(OMNIW):
    """
    OMNIA Solar Wind file from CDAweb [http://cdaweb.gsfc.nasa.gov/].
    Data stored in GSE coordinates.

    Args:
        fACE (str): Path to the ACE file.
        doFilter (bool): Flag indicating whether to apply filtering to the data.
        sigmaVal (float): Sigma value for the filtering.
        windowsize (int): Size of the window for data interpolation.

    Attributes:
        filter (bool): Flag indicating whether filtering is applied.
        sigma (float): Sigma value for the filtering.
        windowsize (int): Size of the window for data interpolation.
        bad_data (list): List of values considered as bad data.
        good_quality (list): List of values considered as good quality.
        data (TimeSeries): TimeSeries object to store the solar wind data.

    Methods:
        __init__(self, fACE=None, doFilter=False, sigmaVal=3.0, windowsize=5): Constructor method.
        __read(self, fACE): Read the solar wind file and store results in self.data TimeSeries object.
        __readAData(self, fACE): Read the ACE data from file.
        __readOData(self, t0r, t1r): Read the OMNI data from CDAWeb.
        __appendMetaData(self, date, filename): Add standard metadata to the data dictionary.
        __combineData(self, Adates, AdataArray, AhasBeenInterpolated, Odates, OdataArray, OhasBeenInterpolated): Combine the ACE and OMNI data.

    """

    def __init__(self, fACE=None, t0=None, t1=None, doFilter=False, sigmaVal=3.0, windowsize=5):
        """
        Initialize the OMNI class.

        Args:
            fACE (str): Path to the solar wind data file. Default is None.
            doFilter (bool): Flag indicating whether to apply filtering. Default is False.
            sigmaVal (float): Sigma value for filtering. Default is 3.0.
            windowsize (int): Size of the window for filtering. Should be odd and centered on index. Default is 5.
        """
        SolarWind.__init__(self)

        self.filter = doFilter
        self.sigma = sigmaVal
        self.windowsize = windowsize
        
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
        self.good_quality = [4098,14338]
        
        self.__read(t0,t1,fACE=fACE)

    def __read(self, t0,t1,fACE=None):
        """
        Read the solar wind file and store the results in the self.data TimeSeries object.

        Args:
            fACE (str): Path to the solar wind data file.

        Returns:
            tuple: A tuple containing the start date, end date, ACE dates, and ACE data.

        Raises:
            Exception: If the ACE and OMNI data have different variables or different times.
        """
        (startDate, endDate, Adates, Adata) = self.__readAData(t0,t1,fACE=fACE)
        (Odates, Odata) = self.__readOData(startDate,endDate)
        (AdataArray, AhasBeenInterpolated) = self._removeBadData(Adata)
        (OdataArray, OhasBeenInterpolated) = self._removeBadData(Odata)
        (dates,dataArray, hasBeenInterpolated, dataOrigin) = self.__combineData(Adates,AdataArray,AhasBeenInterpolated,Odates,OdataArray,OhasBeenInterpolated,t0,t1)
        (dataArray, hasBeenInterpolated) = self._removeBadData(dataArray,hasBeenInterpolated)
        if self.filter:
            (dataArray, hasBeenInterpolated) = self._coarseFilter(dataArray, hasBeenInterpolated)
        self._storeDataDict(dates, dataArray, hasBeenInterpolated)
        self.__appendMetaData(startDate, fACE)
        self._appendDerivedQuantities()

        
    def __readAData(self, t0,t1,fACE=None):
        """
        Returns a 2D array (of strings) containing data from the file.
        
        TODO: Read the fmt and figure out which column is which. This would make things easier
        and more user-friendly. However, for now, we'll just assume the file is exactly 
        these quantities in this order.
        """
        
        cdas = CdasWs()

        if fACE is not None:
            print('Retrieving solar wind data from ACE file')
            filedata = numpy.genfromtxt(fACE)
            ntimes = numpy.shape(filedata)[0]
            
            yrs = filedata[:,0]
            doy = filedata[:,1]
            hrs = filedata[:,2]
            mns = filedata[:,3]
            bx  = filedata[:,4] #nT
            by  = filedata[:,5] #nT
            bz  = filedata[:,6] #nT
            vx  = filedata[:,7] #km/s
            vy  = filedata[:,8] #km/s
            vz  = filedata[:,9] #km/s
            n   = filedata[:,10] #n/cc
            T   = filedata[:,11] #K
            xBow   = filedata[:,12] #RE
            yBow   = filedata[:,13] #RE
            zBow   = filedata[:,14] #RE
            
        else:
            print('Retrieving OMNI propagated ACE data from OMNIWeb')
            yrs,doy,hrs,mns,bx,by,bz,vx,vy,vz,n,T,xBow,yBow,zBow =self.__getOMNIACE(t0,t1)
            ntimes = len(yrs)

        t0w = datetime.datetime(int(yrs[0]),1,1,hour=int(hrs[0]),minute=int(mns[0])) + datetime.timedelta(int(doy[0])-1)
        t1w = datetime.datetime(int(yrs[-1]),1,1,hour=int(hrs[-1]),minute=int(mns[-1])) + datetime.timedelta(int(doy[-1])-1)
        t0r = t0w.strftime("%Y-%m-%dT%H:%M:%SZ")
        t1r = t1w.strftime("%Y-%m-%dT%H:%M:%SZ")
        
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
        
        #oxBow = oxBow*1e5/Re_cgs #km -> cm -> Re
        #oyBow = oyBow*1e5/Re_cgs #km -> cm -> Re
        #ozBow = ozBow*1e5/Re_cgs #km -> cm -> Re

        dates = []
        rows  = []
        
        for i in range(ntimes):
            currentTime = datetime.datetime(int(yrs[i]),1,1,hour=int(hrs[i]),minute=int(mns[i])) + datetime.timedelta(int(doy[i])-1)
            #calculating minutes from the start time
            nMin = self._deltaMinutes(currentTime,t0)

            if (xBow[i] in self.bad_data) or (yBow[i] in self.bad_data) or (zBow[i] in self.bad_data):
                data = [nMin,bx[i],by[i],bz[i],vx[i],vy[i],vz[i],n[i],T[i],ae[i],al[i],au[i],symh[i],oxBow[i],oyBow[i],ozBow[i]]
            else:
                data = [nMin,bx[i],by[i],bz[i],vx[i],vy[i],vz[i],n[i],T[i],ae[i],al[i],au[i],symh[i],xBow[i],yBow[i],zBow[i]]

            dates.append( currentTime )
            rows.append( data )

        return (t0r, t1r, dates, rows)
    
    def __readOData(self, t0r,t1r):
        """
        Returns a 2D array (of strings) containing data from the file.
        
        Args:
            t0r (str): Start date in the format "%Y-%m-%dT%H:%M:%SZ".
            t1r (str): End date in the format "%Y-%m-%dT%H:%M:%SZ".
        
        Returns:
            tuple: A tuple containing the dates and rows of data.
        """
        
        cdas = CdasWs()
        
        #obtain 1 minute resolution observations from OMNI dataset
        print('Retrieving OMNI solar wind data from CDAWeb')
        status,fh = cdas.get_data(
           'OMNI_HRO_1MIN',
            ['BX_GSE','BY_GSE','BZ_GSE',
            'Vx','Vy','Vz',
            'proton_density','T',
            'AE_INDEX','AL_INDEX','AU_INDEX','SYM_H',
            'BSN_x','BSN_y','BSN_z'],
            t0r,t1r)
        
        #pulling variables from cdaweb        
        time=fh['Epoch']
        bx=fh['BX_GSE']
        by=fh['BY_GSE']
        bz=fh['BZ_GSE']
        vx=fh['Vx']
        vy=fh['Vy']
        vz=fh['Vz']
        n=fh['proton_density']
        T=fh['T']
        ae=fh['AE_INDEX']
        al=fh['AL_INDEX']
        au=fh['AU_INDEX']
        symh=fh['SYM_H']
        xBow = fh['BSN_x']       #RE
        yBow = fh['BSN_y']       #RE
        zBow = fh['BSN_z']       #RE

        #xBow = xBow*1e5/Re_cgs #km -> cm -> Re
        #yBow = yBow*1e5/Re_cgs #km -> cm -> Re
        #zBow = zBow*1e5/Re_cgs #km -> cm -> Re

        dates = []
        rows = []
        startTime = time[0]
        self.startTime = startTime
        for i in range(len(time)):
          
            #calculating minutes from the start time
            nMin = self._deltaMinutes(time[i],startTime)

            data = [nMin,bx[i],by[i],bz[i],vx[i],vy[i],vz[i],n[i],T[i],ae[i],al[i],au[i],symh[i],xBow[i],yBow[i],zBow[i]]

            dates.append( time[i] )
            rows.append( data )
        

        return (dates, rows)
        
    def __appendMetaData(self, date, filename):
        """
        Add standard metadata to the data dictionary.

        Args:
            date (str): Date of data processing.
            filename (str): Name of the source file.

        Returns:
            None

        """
        metadata = {'Model': 'OMNIA',
                    'Source': filename,
                    'Date processed': datetime.datetime.now(),
                    'Start date': self.startTime,
                    }
        
        self.data.append(key='meta',
                         name='Metadata for ACE Solar Wind file',
                         units='n/a',
                         data=metadata)
        
    def __getOMNIACE(self, t0, t1):
        """
        Get the OMNI propagated ACE solar wind data for the specified time range.

        Args:
            t0 (datetime): Start time.
            t1 (datetime): End time.

        Returns:
            tuple: A tuple containing the years, days of year, hours, minutes, and solar wind data.
        """
        # URL to read from
        url = f'https://spdf.gsfc.nasa.gov/pub/data/omni/high_res_omni/sc_specific/ace_min_b{t0.year}.txt'
        # Check if the file exists and is accessible
        try:
            with urlopen(url) as response:
                pass
        except:
            raise RuntimeError(f"OMNI ACE data for {t0.year} is missing or inaccessible.")

        # Field widths from the Fortran format
        field_widths = [
            4, 4, 3, 3, 4, 4, 4, 7,       # I4, I4, 2I3, 2I4, F4.1, I7
            6, 6, 6,                     # 3F6.2
            8, 8, 8, 8, 8, 8,            # 6F8.2
            7, 6, 8, 8,                  # I7, F6.2, 2F8.2
            4,                           # I4
            8, 8, 8, 8,                  # 4F8.1
            7, 9,                        # F7.2, F9.0
            8, 8, 8,                     # 3F8.2
            8, 8, 8, 8,                  # 4F8.2
            7, 7                        # 2I7
        ]
        columns_info = [
            ("year",               "I4",     "Year: 1995 ... 2010"),
            ("doy",                "I4",     "Day of year: 1 ... 365/366"),
            ("hour",               "I3",     "Hour: 0 ... 23"),
            ("minute",             "I3",     "Minute: 0 ... 59 (start of average)"),
            ("npts_imf_avg",       "I4",     "# of points in IMF averages"),
            ("pct_interp",         "I4",     "Percent interpolated (see footnote A)"),
            ("cpmv_flag",          "F4.1",   "CP/MV Flag (see footnote A)"),
            ("timeshift",          "I7",     "Timeshift, seconds"),
            ("phasen_x",           "F6.2",   "Phase front normal X (GSE unit vector, X > 0)"),
            ("phasen_y",           "F6.2",   "Phase front normal Y (GSE unit vector)"),
            ("phasen_z",           "F6.2",   "Phase front normal Z (GSE unit vector)"),
            ("b_scalar",           "F8.2",   "Scalar B (nT)"),
            ("bx_gse",             "F8.2",   "Bx (nT) in GSE"),
            ("by_gse",             "F8.2",   "By (nT) in GSE"),
            ("bz_gse",             "F8.2",   "Bz (nT) in GSE"),
            ("by_gsm",             "F8.2",   "By (nT) in GSM"),
            ("bz_gsm",             "F8.2",   "Bz (nT) in GSM"),
            ("rms_timeshift",      "I7",     "RMS of timeshift (sec)"),
            ("rms_phasen",         "F6.2",   "RMS of phase front normal (unitless)"),
            ("rms_b_scalar",       "F8.2",   "RMS of scalar B (nT)"),
            ("rms_b_vector",       "F8.2",   "RMS of magnetic field vector (nT)"),
            ("npts_plasma_avg",    "I4",     "# of points in plasma averages"),
            ("v_flow",             "F8.1",   "Flow speed (km/s)"),
            ("vx",                 "F8.1",   "Vx (km/s) in GSE"),
            ("vy",                 "F8.1",   "Vy (km/s) in GSE"),
            ("vz",                 "F8.1",   "Vz (km/s) in GSE"),
            ("density",            "F7.2",   "Proton density (n/cc)"),
            ("temperature",        "F9.0",   "Proton temperature (K)"),
            ("sc_x",               "F8.2",   "Spacecraft X (GSE, Re)"),
            ("sc_y",               "F8.2",   "Spacecraft Y (GSE, Re)"),
            ("sc_z",               "F8.2",   "Spacecraft Z (GSE, Re)"),
            ("target_x",           "F8.2",   "Target X (GSE, Re)"),
            ("target_y",           "F8.2",   "Target Y (GSE, Re)"),
            ("target_z",           "F8.2",   "Target Z (GSE, Re)"),
            ("rms_target",         "F8.2",   "RMS of target location (Re)"),
            ("dbot1",              "I7",     "DBOT1 (sec, see footnote C)"),
            ("dbot2",              "I7",     "DBOT2 (sec, see footnote C)")
        ]

        # Get cumulative start and end positions for slicing
        starts = np.cumsum([0] + field_widths[:-1])
        ends = np.cumsum(field_widths)

        # Helper function to slice line into float values
        def parse_line(line):
            return [float(line[start:end]) for start, end in zip(starts, ends)]

        # Read and parse the data
        with urlopen(url) as response:
            data = [
                parse_line(line.decode("utf-8"))
                for line in response
                if not line.startswith(b"#") and len(line.strip()) >= sum(field_widths)
            ]

        # Convert list of lists to NumPy array
        data_array = np.array(data)
        # Convert array to dictionary with column names
        data_dict = {name: data_array[:, i] for i, (name, _, _) in enumerate(columns_info)}
        column_docs = {name: comment for name, _, comment in columns_info}

         # Extract time components
        years = data_dict["year"].astype(int)
        doys  = data_dict["doy"].astype(int)
        hours = data_dict["hour"].astype(int)
        mins  = data_dict["minute"].astype(int)

        # Convert to datetime objects (vectorized)
        datetimes = np.array([
            datetime.datetime(year, 1, 1) + datetime.timedelta(days=int(doy - 1),hours=int(hr), minutes=int(mn))
            for year, doy, hr, mn in zip(years, doys, hours, mins)
        ])

        # Boolean mask
        mask = (datetimes >= t0) & (datetimes <= t1)

        return (data_dict['year'][mask],data_dict['doy'][mask],data_dict['hour'][mask],data_dict['minute'][mask],
                data_dict['bx_gse'][mask],data_dict['by_gse'][mask],data_dict['bz_gse'][mask],
                data_dict['vx'][mask],data_dict['vy'][mask],data_dict['vz'][mask],data_dict['density'][mask],data_dict['temperature'][mask],
                data_dict['target_x'][mask],data_dict['target_y'][mask],data_dict['target_z'][mask])
       
    def __combineData(self,Adates,AdataArray,AhasBeenInterpolated,Odates,OdataArray,OhasBeenInterpolated,t0,t1):
        """
        This method combines the A data with the O data.
        Starting with the OMNI data, if there is a window of consecutive missing data
        of size windowsize, then use the A data to fill in the missing values (if the A data is good).
        
        Returns:
            tuple: A tuple containing the combined dates, dataArray, hasBeenInterpolated, and dataOrigin.
        """
        
        nvarA = len(AdataArray[0])
        nvarO = len(OdataArray[0])
        ntimesA = len(AdataArray[:,0])
        ntimesO = len(OdataArray[:,0])
        windowsize = self.windowsize
        
        if (nvarA != nvarO): raise Exception("Error: A and O have different vars")
        if (ntimesA != ntimesO): raise Exception("Error: A and O have different times")
        dates = Adates
        hasBeenInterpolated = OhasBeenInterpolated
        dataArray = OdataArray
        dataOrigin = numpy.empty(numpy.shape(hasBeenInterpolated)) #0 is interpolated. 1 is OMNI, 2 is ACE
        
        halfwindow = int((windowsize-1)/2)
        for varIdx in range(1,nvarO):
            for curIndex,row in enumerate(AdataArray):
                if OhasBeenInterpolated[curIndex,varIdx-1]:
                    # Replace only if the whole window is missing data
                    if (OhasBeenInterpolated[curIndex-halfwindow:curIndex+halfwindow,varIdx-1].all() or OhasBeenInterpolated[curIndex:min(curIndex+windowsize,ntimesO),varIdx-1].all() or OhasBeenInterpolated[max(0,curIndex-windowsize+1):curIndex+1,varIdx-1].all()):
                        #Check if A is interpolated
                        if not AhasBeenInterpolated[curIndex,varIdx-1]:
                            dataArray[curIndex,varIdx] = row[varIdx]
                            dataArray[curIndex,-3:] = row[-3:]
                            # Use A if A was not interpolated
                            dataOrigin[curIndex,varIdx-1] = 2
                            dataOrigin[curIndex,-3:] = 2
                            hasBeenInterpolated[curIndex,varIdx-1] = False
                            hasBeenInterpolated[curIndex,-3:] = False
                        else:
                            # use the already interpolated value if A was bad
                            dataOrigin[curIndex,varIdx-1] = 0
                            # let's set it to a bad value so it reinterpolates
                            dataArray[curIndex,varIdx] = -1e31
                    else:
                        # use original OMNI if no interp
                        dataOrigin[curIndex,varIdx-1] = 0
                        # let's set it to a bad value so it reinterpolates
                        dataArray[curIndex,varIdx] = -1e31
                else:
                    # use original OMNI if no interp
                    dataOrigin[curIndex,varIdx-1] = 1

        # Make sure dates is a NumPy array
        dates = np.array(dates)
        
        # Create a boolean mask
        mask = (dates > t0) & (dates < t1)

        # Apply mask to all arrays
        dates_filtered = dates[mask]
        dataArray_filtered = dataArray[mask,...]
        hasBeenInterpolated_filtered = hasBeenInterpolated[mask,...]
        dataOrigin_filtered = dataOrigin[mask,...]

        return (dates_filtered,dataArray_filtered, hasBeenInterpolated_filtered, dataOrigin_filtered)

def main():
    import doctest
    doctest.testmod()

if __name__ == '__main__':
    main()