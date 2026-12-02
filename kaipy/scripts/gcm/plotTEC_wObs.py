from netCDF4 import Dataset
import pylab as p
import numpy as np
import datetime
import glob
import os
import re
import h5py
from multiprocessing import Pool
from psutil import cpu_count
import matplotlib.pyplot as plt
import matplotlib as mpl
import cartopy
import cartopy.feature as cfeature
import cartopy.crs as ccrs
from cartopy.feature.nightshade import Nightshade
from matplotlib.ticker import FuncFormatter
from matplotlib.patches import Circle
from tqdm import tqdm
import concurrent.futures
from urllib.parse import urlsplit
from concurrent.futures import ThreadPoolExecutor, as_completed, ProcessPoolExecutor
from tqdm import tqdm
import madrigalWeb.madrigalWeb as mw

######### Try to generalize from here downwards
runPath = '/glade/u/home/phamkh/scratch_de/mike_lundquist/'
runName = 'geospace'
runTitle  = 'Nov2024'

# Can specify t0 and t1 as strings in the format 'YYYY-MM-DD-HH-MM-SS'
# If None, will use the first and last time in the simulation data
# Example: t0 = '2023-10-01-00-00-00', t1 = '2023-10-31-23-59-59'
t0 = None
t1 = None

obs_dir = "madrigal_tec_data"

ncpus = 32

fnvar = 'TEC'
fnout = 'tgcm_TEC_obs_log'

doLog = True
obs_dir = os.path.join(runPath, obs_dir)

# --- Parse date & time strings
regex  = r'^(\d{4})-' # YYYY year
regex += r'(0?[1-9]|1[012])-' # MM month
regex += r'(0?[1-9]|[12]\d|3[01])-' # DD day 
regex += r'(0?\d|1\d|2[0-4])-' # HH hours
regex += r'([0-5]?\d?|60)-'# MM minutes
regex += r'([0-5]?\d?|60)$' # SS seconds

if t0 is not None:
    g = re.match(regex, t0).groups()
    assert( len(g) == 6 ) # Year, Month, Day, Hour, Minute, Second
    t0 = datetime.datetime( int(g[0]), int(g[1]), int(g[2]), int(g[3]), int(g[4]), int(g[5]) )

if t1 is not None:
    g = re.match(regex, t1).groups()
    assert( len(g) == 6 ) # Year, Month, Day, Hour, Minute, Second
    t1 = datetime.datetime( int(g[0]), int(g[1]), int(g[2]), int(g[3]), int(g[4]), int(g[5]) )


fileList = glob.glob(os.path.join(runPath,runName) + '*sech*nc')
fileList.sort()
fileList = fileList[0:]
print('RunPath: ',runPath,' runName: ',runName,' fileList: ',fileList)

def getSimData(t0,t1, fileList, quiet=True):
    simTec = []
    simTime = []
    for fn in fileList:
        with Dataset(fn,'r') as nc:
            years = nc.variables['year'][:]
            times = nc.variables['mtime'][:]

            d0 = datetime.datetime(years[0],1,1,tzinfo=datetime.timezone.utc)
            d0 += datetime.timedelta( float(times[0][0] - 1.), #month & day of year
                                    float(times[0][1]*60.0*60.0) + # hour of day
                                    float(times[0][2]*60.0) # minute of day
                                    )
            d1 = datetime.datetime(years[-1],1,1,tzinfo=datetime.timezone.utc)
            d1 += datetime.timedelta( float(times[-1][0] - 1.), #month & day of year
                                    float(times[-1][1]*60.0*60.0) + # hour of day
                                    float(times[-1][2]*60.0) # minute of day
                                    )
            
            print(d0,d1)
            # stop if starting date is larger than t1
            if (t1 is not None) and (d0 > t1):
                print("BREAK1")
                break
            # skip if ending date is smaller than t0
            if (t0 is not None) and (d1 < t0):
                print("CONTINUE1")
                continue

            if fn == fileList[0]:
                lev = nc.variables['lev'][:]
                nLev = len(lev)
                
                lon = nc.variables['lon'][:]
                lat = nc.variables['lat'][:]

                nLon = len(lon)
                nLat = len(lat)

            TEC = nc.variables['TEC'][:]*1e-12  # shape: [time, lat, lon]
            if not quiet:
                print("Shape of TEC:", np.shape(simTec))
            nTime = len(years)
            if not quiet:
                print("Number of time steps:", nTime)         

            for i in range(nTime):
                d = datetime.datetime(years[i],1,1,tzinfo=datetime.timezone.utc)
                d += datetime.timedelta( float(times[i][0] - 1.), #month & day of year
                                        float(times[i][1]*60.0*60.0) + # hour of day
                                        float(times[i][2]*60.0) # minute of day
                                        )
                if (t0 is not None) and (d < t0):
                    continue
                if (t1 is not None) and (d > t1):
                    break
                simTime.append(d)
                simTec.append(TEC[i,:,:])

    if not quiet: 
        print("Simulation time range:", simTime[0], "to", simTime[-1])

    return (simTime, nLon, nLat, nLev, lon, lat, lev, simTec)

def getObsData(dt0, dt1, search_dir):
    downloadObsData(dt0, dt1, search_dir, quiet=True)

    # Extract last two digits of year and two-digit month
    yy = f"{dt0.year % 100:02d}"
    mm = f"{dt0.month:02d}"
    yy1 = f"{dt1.year % 100:02d}"
    mm1 = f"{dt1.month:02d}"

    pattern = f"gps{yy}{mm}*.hdf5"
    fn_list = glob.glob(f"{search_dir}/{pattern}")

    if yy1 != yy or mm1 != mm:
        pattern1 = f"gps{yy1}{mm1}*.hdf5"
        fn_list1 = glob.glob(f"{search_dir}/{pattern1}")
        fn_list.extend(fn_list1)

    #print(f"Found {len(fn_list)} files for {dt0.year}-{dt0.month:02d}:")
    #print("Searching for files matching pattern:", pattern, "in directory:", search_dir)
    fn_list.sort()

    # Initialize lists to store data
    tec = []
    gdlat = []
    glon = []
    ts = []
    for f,fn in enumerate(fn_list):
        #print(f,fn)
        #fn_full = os.path.join(os.getcwd(),fn)
        #print(fn_full)
        fn_full = os.path.join(search_dir,fn)
        try:
            with h5py.File(fn_full,'r') as gpsfile:
                ttec = gpsfile['Data']['Array Layout']['2D Parameters']['tec'][:] #lat, lon, time
                tgdlat = gpsfile['Data']['Array Layout']['gdlat'][:] # lat
                tglon = gpsfile['Data']['Array Layout']['glon'][:] # lon
                tts = gpsfile['Data']['Array Layout']['timestamps'][:] #time, unix time
                #print(f'keys: {gpsfile['Data']['Array Layout'].keys()}')
                if f == 0:
                    tec = ttec
                    gdlat = tgdlat
                    glon = tglon
                    ts = tts
                else:
                    # Append data to the respective lists
                    tec = np.concatenate((tec,ttec),axis=2)
                    if np.all(gdlat != tgdlat):
                        print("GDLAT not the same")
                    if np.all(glon != tglon):
                        print("GLON not the same")
                    ts = np.concatenate((ts,tts))
                pass
        except OSError as e:
            print(f"Failed to open {fn_full}: {e}")
            continue

    # Convert to a datetime object
    tslen = len(ts)
    tsdate = []
    for i in range(tslen):
        tsdate.append(datetime.datetime.fromtimestamp(ts[i],tz=datetime.timezone.utc))  #dateitme.datetime.utcfromtimestamp
        #tsdate.append(datetime.datetime.fromtimestamp(ts[i]))

    return (tsdate,glon,gdlat,tec)

def downloadObsData(t0,t1, output_dir,quiet=True):
    os.makedirs(output_dir, exist_ok=True)
    # Define the URL for the Madrigal database
    madrigal_url = 'http://cedar.openmadrigal.org/'

    # Initialize the Madrigal object
    mad = mw.MadrigalData(madrigal_url)

    # Retrieve the list of instruments
    instruments = mad.getAllInstruments()

    # TEC IS 8000
    # Defense Meteorological Satellite Program (Keith) IS 8100
    # uncomment below to get list of instruments
    # Print the list of instruments and their codes
    if not quiet:
        for instrument in instruments:
            print(f"Code: {instrument.code}, Name: {instrument.name}")
            if "DMS" in instrument.name:
                print(f"HERE HERE: {instrument.code}, Name: {instrument.name}")

    user_fullname = os.environ.get("MADRIGAL_USER_FULLNAME")
    user_email = os.environ.get("MADRIGAL_USER_EMAIL")
    user_affiliation = os.environ.get("MADRIGAL_USER_AFFILIATION")
    if not (user_fullname and user_email and user_affiliation):
        raise SystemExit("Error: set MADRIGAL_USER_FULLNAME, MADRIGAL_USER_EMAIL and "
                         "MADRIGAL_USER_AFFILIATION environment variables to download Madrigal data.")

    #start_date = datetime(2014,1,1,0,0,0)
    #end_date = datetime(2024,12,31,0,0,0)
    print("Start date:", t0, "End date:", t1)
    start_date = t0
    end_date = t1
    instrument_code = 8000

    # Perform the data search
    experiment_list = mad.getExperiments(
        instrument_code, 
        start_date.year, start_date.month, start_date.day, start_date.hour, start_date.minute, start_date.second,
        end_date.year, end_date.month, end_date.day, end_date.hour, end_date.minute, end_date.second
    )


    # Build task list in parallel with progress
    download_tasks = []
    with ThreadPoolExecutor() as executor:  # Increase if needed
        futures = {executor.submit(build_download_task, mad, exp, output_dir): exp for exp in experiment_list}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Building download task list"):
            result = future.result()
            if result:
                download_tasks.append(result)

    with ThreadPoolExecutor() as executor:
        futures = [executor.submit(download_file, mad, task, user_fullname, user_email, user_affiliation) for task in download_tasks]
        for f in tqdm(as_completed(futures), total=len(futures), desc="Downloading files"):
            if f.result() != None:
                print(f.result())

# User info (ensure you define these beforehand)
# user_fullname, user_email, user_affiliation

# Step 1: Parallel function to find the first category 1 file from each experiment
def build_download_task(mad, exp, output_dir):
    try:
        fileList = mad.getExperimentFiles(exp.id)
        for f in fileList:
            basename = os.path.basename(f.name)
            if basename.startswith("gps") and basename.endswith(".hdf5"):
                remote = f.name
                local = os.path.join(output_dir, basename)
                #print(local)
                return (remote, local)
    except Exception as e:
        return None  # optionally log error

# Step 2: Download files in parallel with progress
def download_file(mad, task, user_fullname, user_email, user_affiliation):
    remote, local = task

    # ✅ Skip if file already exists
    if os.path.exists(local):
        print(f"⚠ Skipped (exists): {os.path.basename(local)}")
        return
    
    try:
        mad.downloadFile(remote, local, user_fullname, user_email, user_affiliation, "hdf5")
        #return f"✔ Downloaded: {os.path.basename(local)}"
        return
    except Exception as e:
        return f"✘ Failed: {os.path.basename(remote)} | Error: {e}"

def PlotStuff(i,time,simlon,simlat,simdat,runTitle,
obslon,obslat,obsdat,dirname):

    p.clf()

    # Create a figure with two subplots
    fig, axes = plt.subplots(nrows=2, ncols=1, subplot_kw={'projection': ccrs.PlateCarree()}, figsize=(12, 8))

    ax1 = axes[0]

    if doLog:
        im1 = ax1.pcolormesh(obslon, obslat, np.log10(obsdat), transform=ccrs.PlateCarree(), cmap='jet',vmin=0,vmax=2)
    else:
        im1 = ax1.pcolormesh(obslon, obslat, obsdat, transform=ccrs.PlateCarree(), cmap='jet',vmin=0,vmax=50)

    ax1.coastlines(resolution = '110m',color='black')
    ax1.add_feature(cfeature.OCEAN, zorder=0, edgecolor='white')
    ax1.add_feature(Nightshade(time, alpha=0.2))
    ax1.set_title('Observed',fontsize=14,loc='left')

    gl = ax1.gridlines(draw_labels=True, linewidth=1, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    gl.bottom_labels = True
    gl.xlabel_style = {'size': 18, 'color': 'black'}
    gl.ylabel_style = {'size': 18, 'color': 'black'}

    # Plot TEC1 using pcolormesh
    ax2 = axes[1]
    if doLog:
        im2 = ax2.pcolormesh(simlon, simlat, np.log10(simdat), transform=ccrs.PlateCarree(), cmap='jet',vmin=0,vmax=2)
    else:
        im2 = ax2.pcolormesh(simlon, simlat, simdat, transform=ccrs.PlateCarree(), cmap='jet',vmin=0,vmax=50)
    ax2.coastlines(resolution = '110m',color='black')
    ax2.add_feature(cfeature.OCEAN, zorder=0, edgecolor='white')# Add gridlines and labels
    ax2.add_feature(Nightshade(time, alpha=0.2))
    ax2.set_title('Simulated',fontsize=14,loc='left')

    gl = ax2.gridlines(draw_labels=True, linewidth=1, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    gl.bottom_labels = True
    gl.xlabel_style = {'size': 18, 'color': 'black'}
    gl.ylabel_style = {'size': 18, 'color': 'black'}

    # Add a single colorbar for both plots
    cbar = fig.colorbar(im2, ax=axes, orientation='vertical', shrink=0.7)
    if doLog:
        cbar.set_label('Log10(TEC)')
    else:
        cbar.set_label('TECU')

    # Add a title to the entire figure
    title = 'TGCM ' + runTitle + '\n%4d-%02d-%02d  %02d:%02d:%02d' %(time.year, time.month, time.day, time.hour, time.minute, time.second)
    fig.suptitle(title, fontsize=16, multialignment='center', y=0.95)

    # Adjust layout
    #plt.tight_layout(rect=[0, 0, 1, 0.95])

    savefigName = os.path.join(dirname,'frame_'+fnout+'_%04d'%(i)+'.png')
    #print('Saving figure to:', savefigName)

    p.savefig(savefigName,dpi=300,bbox_inches='tight')
    p.close()

def latitude_formatter(latitude):
    # Format latitude as a string with degree symbol
    return f"{latitude:.0f}°"

def getIdxAtTime(obstime,tt):
    # 1) index of the closest value (min with a key)
    idx, nearest = min(enumerate(obstime),
                        key=lambda kv: abs(kv[1] - tt))
    
    # 2) within ±1 minute?
    within_one_min = abs(nearest - tt) <= datetime.timedelta(seconds=30)
    
    if not(within_one_min):
        return None
    else:
        return idx

def get_dt(arr):
    """Return the median timestep (in seconds) of a datetime array."""
    # Convert to numpy timedelta64 in seconds
    diffs = np.diff(arr).astype('timedelta64[s]').astype(float)
    return np.median(diffs)

# --- Get simulation data
simTime, nLon, nLat, nLev, lon, lat, lev, simTec = getSimData(t0, t1, fileList, quiet=False)

# If t0 or t1 is None, set them to the first and last time in simTime
if (t0 is None):
    t0 = simTime[0]
if (t1 is None):
    t1 = simTime[-1]

# --- Get observation data
obsdate,obslon,obslat,obsdat = getObsData(t0, t1, obs_dir)

# Figure out time cadence for plotting
dt_sim = get_dt(simTime)
dt_obs = get_dt(obsdate)

time_pairs = []
if dt_sim < dt_obs:
    print(f"simTime has finer resolution: {dt_sim} s vs {dt_obs} s")
    for i in range(len(obsdate)):
        idx = getIdxAtTime(simTime,obsdate[i])
        if idx is None:
            continue
        time_pairs.append([i,idx])
    time_pairs = np.array(time_pairs)
elif dt_sim > dt_obs:
    print(f"obsdate has finer resolution: {dt_obs} s vs {dt_sim} s")
    for idx in range(len(simTime)):
        i = getIdxAtTime(obsdate,simTime[idx])
        if i is None:
            continue
        time_pairs.append([i,idx])
    time_pairs = np.array(time_pairs)
else:
    print(f"Both have the same resolution: {dt_sim} s")
    

#dirname = os.path.join('/glade/derecho/scratch/phamkh/','figs',fnvar)
dirname = os.path.join(runPath,'figs',fnvar)
if not os.path.exists(dirname):
    os.makedirs( dirname )

#print("SHAPES:",np.shape(simTime),np.shape(simTec[0]),np.shape(obsdat))
#args = [(i,time,lon,lat,simTec[i],runTitle,obsdate,obslon,obslat,obsdat,dirname,dt_out,dt_offset) for i,time in enumerate(simTime[:])]
args = [(i,simTime[idx[1]],lon,lat,simTec[idx[1]],runTitle,obslon,obslat,obsdat[:,:,idx[0]],dirname) for i,idx in enumerate(time_pairs)]

#for i,time in enumerate(timeRange[index0:index1]):

print('This system has ',cpu_count(logical= False),' cpus.')
ncpus = min(int(ncpus),cpu_count(logical=False)*2)
print('We will use ',ncpus,' cpus for parallelization')

# Create the plots in a memory buffer.
mpl.use('Agg')

# Set global plot font options.
mpl.rc('mathtext', fontset='stixsans', default='regular')
mpl.rc('font', size=24)

print('Doing multithreading on', ncpus, 'threads')
with ProcessPoolExecutor(max_workers=ncpus) as executor:
    futures = [executor.submit(PlotStuff, *args_tuple) for args_tuple in args]
    for f in tqdm(as_completed(futures), total=len(futures)):
        # This will immediately raise the exception and exit the loop
        f.result()

exit()
