import xarray as xr
import numpy as np
import glob
import os
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import matplotlib.dates as mdates

runPath = ['/glade/campaign/hao/itmodel/phamkh/tgcm_2013SSW_weimer_v0.25_z7_fxsd/',
           '/glade/campaign/hao/itmodel/phamkh/tgcm_2013SSW_weimer_v0.25_z7_climatology/']
figNames = ['TEC_zonal_fxsd', 'TEC_zonal_climatology']
#runPath = '/glade/campaign/hao/itmodel/phamkh/tgcm_2013SSW_weimer_v0.25_z7_climatology/'
#figName = 'TEC_zonal_climatology'
dirname = './' # output dir
cmap = 'rainbow'

def process_file(fname):
    ds = xr.open_dataset(fname)

    # Now, perform the mean using the cleaned dataset
    zm = ds['TEC'].mean(dim='lon') * 1e-12  # (time, lat)
    t = ds['time']

    ds.close()
    return fname, zm, t

time_all = {}
zonal_all = {}

for i in range(len(runPath)):

    figName = figNames[i] + '_' + cmap

    fileList = glob.glob(os.path.join(runPath[i]) + '*_sech_*nc')
    fileList.sort()


    results = []
    with ProcessPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(process_file, fname) for fname in fileList]
        for f in tqdm(as_completed(futures), total=len(futures), desc="Processing files"):
            results.append(f.result())

    # Sort results by filename order
    results.sort(key=lambda x: fileList.index(x[0]))
    _, zonal_means, times = zip(*results)

    # Concatenate along time
    zonal_mean_full = xr.concat(zonal_means, dim='time')
    time_full = xr.concat(times, dim='time')

    # Plot
    plt.figure(figsize=(10, 6))
    plt.pcolormesh(time_full, zonal_mean_full['lat'], zonal_mean_full.T, shading='auto', cmap='rainbow', vmin=0.0, vmax=50)

    plt.xlabel('Time')
    plt.ylabel('Latitude')
    plt.title('Zonal Mean TEC (Latitude vs Time) \n'+figName)
    plt.colorbar(label='TEC')

    # Format x-axis for dates
    ax = plt.gca()

    # Set MAJOR ticks and labels for days 1, 5, 10, 15, 20, 25, 30
    ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 5, 10, 15, 20, 25, 30]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))

    # Set MINOR ticks for every day
    ax.xaxis.set_minor_locator(mdates.DayLocator())

    plt.xticks(rotation=45)  # Rotate labels for readability

    plt.tight_layout()

    savefigName = os.path.join(dirname,figName+'.png')
    #print('Saving figure to:', savefigName)

    plt.savefig(savefigName,dpi=300,bbox_inches='tight')
    plt.close()
    time_all[i] = {'zonal': zonal_mean_full, 'time':time_full, 'figName':figName[i]}
