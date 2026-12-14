#!/usr/bin/env python
import os
import sys
import glob
import re

import numpy
import datetime
from astropy.time import Time
import h5py
import netCDF4

datadir = sys.argv[1]
fOut = os.path.join(datadir, "msphere.tgcm.h5")  # Single output file

varList = ["Z", "TN", "VN", "UN", "O2", "O1", "NO", "OMEGA"]

tgcmsechs = numpy.sort(glob.glob(os.path.join(datadir, '*sech*.nc')))[:]

# Load resolution data
temp = netCDF4.Dataset(tgcmsechs[0])
nlon = numpy.shape(temp['lon'][:])[0]
nlat = numpy.shape(temp['lat'][:])[0]
nlev = numpy.shape(temp['lev'][:])[0]
temp.close()

print('TGCM Resolution: ', nlon, nlat, nlev)

# Open a single HDF5 file for all steps
with h5py.File(fOut, 'w') as oH5:
    # Write root variables only once
    tgcmData0 = netCDF4.Dataset(tgcmsechs[0])
    rootVars = ['lon', 'lat', 'lev', 'p0']
    for Q in rootVars:
        oH5.create_dataset(Q, data=tgcmData0.variables[Q])
    tgcmData0.close()

    step_counter = 0
    for sech in tgcmsechs:
        print('Processing file', sech)
        tgcmData = netCDF4.Dataset(sech)
        years = tgcmData.variables['year'][:]      # shape (ntimes,)
        mtimes = tgcmData.variables['mtime'][:]    # shape (ntimes, 3): [day_of_year, hour, minute]
        ntimes = tgcmData.variables['time'].shape[0]
        for i in range(ntimes):
            # Construct datetime using year and mtime
            d = datetime.datetime(int(years[i]), 1, 1, tzinfo=datetime.timezone.utc)
            d += datetime.timedelta(
                days=float(mtimes[i][0] - 1),
                seconds=float(mtimes[i][1] * 3600.0 + mtimes[i][2] * 60.0)
            )
            timestring = d.strftime('%Y-%m-%dT%H-%M-%SZ')
            gStr = "Step#%d" % (step_counter)
            mjd = Time(d).mjd
            timeout = (float(tgcmData.variables['time'][i])) * 60.

            oH5.create_group(gStr)
            oH5[gStr].attrs.create("MJD", mjd)
            oH5[gStr].attrs.create("time", timeout)
            for k in varList:
                oH5[gStr].create_dataset(k, data=tgcmData.variables[k][i])
            print("Copied %s to %s" % (timestring, gStr))
            step_counter += 1
        tgcmData.close()