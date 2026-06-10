from netCDF4 import Dataset
import pylab as p
import numpy as n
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

#runPath = '/glade/scratch/phamkh/preconditioning/LITd-p7_-5Bz_24h_160F_kzz250/'
#runName = 'LITd-p7_-5Bz_24h_160F_kzz250'
runPath = '/glade/scratch/phamkh/preconditioning/soft_precipitation/LITd-p32_mar26_2003_80F_no_tsoft/'
runName = 'LITd-p32_mar26_2003_80F_no_tsoft'
runTag = 'LITd_p32_no_soft'
#runPath = '/glade/p/hao/msphere/phamkh/LITd-p32_mar26_2003_80F_all_soft/'
#runName = 'LITd-p32_mar26_2003_80F_all_soft'
#runTag = 'LITd_p32_all_soft'
runPath = '/glade/scratch/phamkh/test_gamera/StPatty_2015_gtr/'
runPath = '/glade/scratch/phamkh/test_gamera/StPatty_2013_gt_fedder/'
runName = 'test'
runTag = 'test'
t0 = '2013-03-17-05-01-00'
t1 = '2013-03-17-06-01-00'

runPath = '/glade/p/hao/msphere/phamkh/Aug05_gtr_rcmono/'
runName = 'test'
runTag = 'Aug2005_gtr_rcmono'
#runPath = '/glade/p/hao/msphere/phamkh/Aug05_gt/'
#runName = 'test'
#runTag = 'Aug2005_gt'
runPath = '/glade/u/home/phamkh/scratch_de/Mar23_2023_gQtQrQ_cf3_m1.0/'
runName = ''
runTag = 'Mar23_2023_gQtOrQ_cf3'
t0 = '2005-08-24-00-00-00'
t1 = '2005-08-25-00-00-00'
#t0 = '2005-08-24-12-00-00'
#t1 = '2005-08-24-12-10-00'
t0 = '2023-03-23-00-00-00'
t1 = '2023-03-23-20-00-00'

runPath = '/glade/u/home/phamkh/scratch_de/May10_2024_gOtOrQ_r1.35_k1/'
runName = 'May10_2024_gOtOrQ_r1.35_k1'
runPath = '/glade/u/home/phamkh/scratch_de/May10_2024_gQtQrQ_r1.35_k4/'
runName = 'May10_2024_gQtQrQ_r1.35_k4'
runPath = '/glade/u/home/phamkh/scratch_de/May10_2024_gQtQrQ_r1.35_k11_z9/'
runName = 'May10_2024_gQtQrQ_r1.35_k11_z9'
runPath = '/glade/u/home/phamkh/scratch_de/May10_2024_gQtQrQ_r1.35_k12_z9/'
runName = 'May10_2024_gQtQrQ_r1.35_k12_z9'
runPath = '/glade/u/home/phamkh/scratch_de/May10_2024_gQtQrQ_r1.35_k19_z9/'
runName = 'May10_2024_gQtQrQ_r1.35_k19_z9'
runPath = '/glade/u/home/phamkh/scratch_de/May10_2024_nw_gQtQrQ_r1.35_k2_z9/'
runName = 'May10_2024_nw_gQtQrQ_r1.35_k2_z9'
runTag = runName

t0 = '2024-05-10-00-00-00'
t1 = '2024-05-12-00-00-00'
#t0 = '2024-05-11-00-40-00'
#t1 = '2024-05-11-00-44-00'

SOUTH = False

#runPath = '/glade/p/hao/msphere/phamkh/Aug2011_gtr_rcmono/'
#runName = 'test'
#runTag = 'Aug2011_gtr_rcmono'
#t0 = '2011-08-05-20-00-00'
#t1 = '2011-08-06-13-00-00'
#SOUTH = False

#t1 = '2011-08-05-20-00-00'

#t0 = '2003-03-27-06-00-00'
#t1 = None
#t1 = '2003-03-21-10-00-00'
#t1 = '2003-03-27-06-02-00'

domag = False
do_delta = False
ncpus = 72

fnvar = 'QJOULE'
fnout = 'tgcm_JH_L-1'
fnvar = 'TN'
fnout = 'tgcmTN_L0'
fnvar = 'DEN'
fnout = 'tgcm_DEN'
fnvar = 'NMF2'
fnout = 'tgcm_NMF2'
fnvar = 'ON2'
fnout = 'tgcm_ON2_L0'
fnvar = 'HMF2'
fnout = 'tgcm_HMF2'
fnvar = 'TN'
fnout = 'tgcmTN_L-2_GOLD'
fnvar = 'TEC'
fnout = 'tgcm_TEC_obs'
fnvar1 = 'HMF2'
fnout = 'tgcm_hmf2_obs'

GOLD = False
proj_alt = 800. #km
pressure_level = 1
const_alt = True

# --- Parse date & time strings
regex  = r'^(\d{4})-' # YYYY year
regex += r'(0?[1-9]|1[012])-' # MM month
regex += r'(0?[1-9]|[12]\d|3[01])-' # DD day 
regex += r'(0?\d|1\d|2[0-4])-' # HH hours
regex += r'([0-5]?\d?|60)-'# MM minutes
regex += r'([0-5]?\d?|60)$' # SS seconds

g = re.match(regex, t0).groups()
assert( len(g) == 6 ) # Year, Month, Day, Hour, Minute, Second
t0 = datetime.datetime( int(g[0]), int(g[1]), int(g[2]), int(g[3]), int(g[4]), int(g[5]) )

if t1:
    g = re.match(regex, t1).groups()
    assert( len(g) == 6 ) # Year, Month, Day, Hour, Minute, Second
    t1 = datetime.datetime( int(g[0]), int(g[1]), int(g[2]), int(g[3]), int(g[4]), int(g[5]) )


fileList = glob.glob(os.path.join(runPath,runName) + '*_sech_*nc')
fileList.sort()
fileList = fileList[0:]
print('RunPath: ',runPath,' runName: ',runName,' fileList: ',fileList)

'''
# we probably don't need this section
regex = (r'^([\S\-]+)' + r'_sech_tie_\d{4}\-\d{2}\-\d{2}T\d{2}')
r = re.match(regex,os.path.basename(fileList[0]))
if (len(r.groups()) < 1) or (r.groups()[0] != runName):
    raise(Exception, 'Could not determine run name. Are you looking at the correct directory?')
##
'''

progbar = False
timeRange = []
longitudes = []
latitudes = []
nmf2 = []
hmf2 = []
fof2 = []
bx = []
by = []
bz = []
bmag = []

z    = []
Z    = []
T_N  = []
O_2  = []
O_1  = []
N_2  = []
ON_2 = []
U_N  = []
V_N  = []
W_N  = []
sON_2= []
#un  = []
#vn  = []
TEC = []
VAR1 = []
VAR2 = []
VAR3 = []
JH = []
DEN=[]
NEE = []

a1 = -2

def extract_var(dataset,fnvar,i0,i1,k):
    if (fnvar == 'ON2'):
        O_1 = dataset.variables['O1'][i0:i1,k,:,:]
        O_2 = dataset.variables['O2'][i0:i1,k,:,:]
        N_2 = 1 - O_1 - O_2
        varout = O_1/N_2
    elif (len(n.shape(dataset.variables[fnvar][:])) == 3):
        #tec = dataset.variables['TEC'][i,:,:]
        #TEC.append(tec)
        varout = dataset.variables[fnvar][i0:i1,:,:]
    else:
        if (const_alt):
            varout = dataset.variables[fnvar][i0:i1,:,:,:]
        else:
            varout = dataset.variables[fnvar][i0:i1,k,:,:]
    return varout

for f in fileList:
    print( f)
    print( 'Reading file: ',f)
    dataset = Dataset(f)
    years = dataset.variables['year'][:]
    times = dataset.variables['mtime'][:]
    lev = dataset.variables['lev'][:]
    longitudes = dataset.variables['lon'][:]*n.pi/180. # convert to radians
    latitudes = dataset.variables['lat'][:]*n.pi/180. # convert to radians

    nLev = len(lev)
    nLon = len(longitudes)
    nLat = len(latitudes)

    # Target longitude
    target_longitude = 145 # Melbourne Australia

    # Calculate the absolute differences
    differences = n.abs(n.array(longitudes) - n.radians(target_longitude))

    # Find the index of the nearest point
    nearest_index = n.argmin(differences)

    # Get the nearest longitude
    nearest_longitude = longitudes[nearest_index]

    i0 = None
    i1 = None
    for i in range(0,len(years)):
        d = datetime.datetime(years[i],1,1)
        d += datetime.timedelta( float(times[i][0] - 1.), #month & day of year
                                 float(times[i][1]*60.0*60.0) + # hour of day
                                 float(times[i][2]*60.0) # minute of day
                                 )
        if (d >= t0):
            print('Read time: ',t0,t1,d)
            if t1:
                if d>t1:
                    break
            print( str(d))
            timeRange.append( d )
            for k in range(len(lev)):
                #print(lev[k],pressure_level)
                if lev[k] >= pressure_level:
                    ilev = k
                    break
            
            i0 = i0 if i0 is not None else i  # Set start index only once
            i1 = i + 1  # Continuously update end index

    if i0 is not None:
        data0 = dataset.variables['Z'][i0:i1,:,:,:]
        z.extend( data0 )

        #varout = dataset.variables['HMF2'][i0:i1,:,:,:]
        varout = extract_var(dataset,fnvar1,i0,i1,k)
        VAR1.extend(n.array(varout))

print("Squeezing Arrays",n.shape(VAR1),n.shape(VAR2))
#z = n.squeeze(z)
#VAR1 = n.squeeze(VAR1)
#VAR2 = n.squeeze(VAR2)
#VAR3 = n.squeeze(VAR3)

#print( n.amin(W_N),n.amax(W_N),n.amin(U_N),n.amax(U_N))

if (domag):
    magPath = '/glade/p/hao/msphere/phamkh/TIEGCM_MAG/'
    magName = 'TIEGCM-MAG'
    fileList = glob.glob(os.path.join(magPath,magName) + '_s*nc')
    fileList.sort()
    for f in fileList:
        dataset = Dataset(f)
        myears = dataset.variables['year'][:]
        mtimes = dataset.variables['mtime'][:]
        for i in range(len(years)):
            md = datetime.datetime(myears[i],1,1)
            md += datetime.timedelta( mtimes[i][0] - 1, #month & day of year
                                 mtimes[i][1]*60.0*60.0 + # hour of day
                                 mtimes[i][2]*60.0 # minute of day
                                 )
            #timeRange.append( md )
            if (md >= t0):
                if t1:
                    if md>t1:
                        break
                data1 = dataset.variables['BX'][i,:,:]
                bx.append( data1 )
                data1 = dataset.variables['BY'][i,:,:]
                by.append( data1 )
                data1 = dataset.variables['BZ'][i,:,:]
                bz.append( data1 )
                data1 = dataset.variables['BMAG'][i,:,:]
                bmag.append( data1 )


                
index0 = 0
if t0:
    for i,t in enumerate(timeRange):
        if t0 >= t:
            index0 = i
            #print t

index1 = len(timeRange)+1
if t1:
    for i,t in enumerate(timeRange):
        if t1 >= t:
            index1 = i
            
print( 'Extracting TGCM NMF2 for time series over %d time steps.' % (index1-index0) )


#nmfOpts={'min':0.,'max':1e6,'colormap':'inferno','numContours':501}
#hmfOpts={'min':-100.,'max':100.,'colormap':'seismic','numContours':501}
#fofOpts ={'min':0.5,'max':1.5,'colormap':'viridis','numContours':501}
#val1Opts={'min':300.,'max':400,'colormap':'inferno','numContours':501} #Z
#val2Opts={'min':500.,'max':1500,'colormap':'inferno','numContours':501} #TN
#val3Opts={'min':0.,'max':0.1,'colormap':'viridis','numContours':501} #JH
#val4Opts={'min':0.,'max':1.,'colormap':'viridis','numContours':501} #O_1
#val5Opts={'min':0.,'max':12,'colormap':'viridis','numContours':501} #O_2 ## TEC
#val6Opts={'min':0.,'max':5,'colormap':'viridis','numContours':501} #NMF2 ## NE

hemisphere = 'north'
if SOUTH:
    hemisphere = 'south'
#dirname = os.path.join(runPath,'figs',hemisphere)
dirname = os.path.join(runPath,'figs',fnvar1)
if not os.path.exists(dirname):
    os.makedirs( dirname )

def getDMSP_data():
    dmsp_dir = '/glade/u/home/phamkh/Downloads/F18-ascii/'
    files = glob.glob(os.path.join(dmsp_dir,"*f18"))
    # ASCII file breakdown
    format1='(i9,f8.1,6i2,5f7.1,3i8,2e15.7,3f11.2,2i8 )'

    # Variable list:
    varList = [
        'year',
        'time of day',
        'qf ion temperature', #2 affects 21
        'qf Vx', # 3 affects 13
        'qf O+ frac', # 4 affects 18
        'qf H+ frac', # 5 affects 19
        'qf He+ frac', # 6 affects 20
        'qf IDM Vy and Vz', # 7 affects 14 and 15
        'altitude', # km
        'latitude', # geographic latitude
        'longitude', # east degrees
        'maglat',
        'MLT',
        'Vx', # m/s, direction of spacecraft is +
        'Vy', # m/s, direction sunward is +
        'Vz', # m/s, positive is upward
        'density1', # ions/cc
        'density2',
        'O+ frac',
        'H+ frac',
        'He+ frac',
        'ion temperature',
        'electron temperature'
    ]

    quality_flag =    """
        1 (good) – We have high confidence in the reliability of this data value
        2 (fair) – We are moderately confident in the reliability of this data value, but there might be
        some systematic errors the user may want to look for on a case by case basis
        3 (caution) – We are cautious about using this data value, there are likely some systematic
        errors here, but the user should examine these and may be able to overcome any problems
        4 (bad) – We have no confidence in this data value and it should not be used under any
        circumstances
        """
    # Iterate over each file and process with np.genfromtxt
    data_list = []
    for file in files:
        data = n.genfromtxt(file)  # Adjust the delimiter if necessary
        data_list.append(data)
    final_data = n.vstack(data_list)

    yearnum = final_data[:,0]
    nTime = len(yearnum)
    year = n.zeros([nTime])
    doy = n.zeros([nTime])
    for t in range(nTime):
        timestr = str(yearnum[t])
        year[t] = timestr[0:4]
        doy[t]  = timestr[4:]

    dmsp_dates = []

    # Loop through each index i to create datetime_array
    for i in range(len(year)):
        # Create a date object
        date = datetime.datetime(int(year[i]),1,1) + datetime.timedelta(days=int(doy[i]) - 1)
        
        # Here you would add the time of day (assuming you have that for each index)
        time_of_day = datetime.timedelta(seconds=final_data[i,1])
        final_datetime = date + time_of_day

        # Append to datetime_array
        dmsp_dates.append(final_datetime)
        
    # Convert datetime_array to a NumPy array
    dmsp_dates = n.array(dmsp_dates)

    # Step 1: Get the indices that would sort datetime_array
    sorted_indices = n.argsort(dmsp_dates)

    # Step 2: Sort final_data using the sorted indices
    sorted_final_data = final_data[sorted_indices]

    # If you want to also sort the datetime_array
    sorted_dmsp_dates = dmsp_dates[sorted_indices]

    # Assuming final_data is already loaded with shape (nTime, num_columns)
    # Parse 'year' and 'doy' from the combined date integer
    yearnum = final_data[:, 0].astype(int)  # Ensure it's treated as integer
    nTime = len(yearnum)

    # Initialize arrays for year and DOY
    year = n.zeros(nTime, dtype=int)
    doy = n.zeros(nTime, dtype=int)

    # Split year and DOY from the yearnum values
    for t in range(nTime):
        timestr = str(yearnum[t])
        year[t] = int(timestr[:4])      # First 4 characters are the year
        doy[t] = int(timestr[4:])       # Remaining characters are the day of year (DOY)

    # Convert data to datetime format
    dmsp_dates = []
    for i in range(nTime):
        base_date = datetime.datetime(year[i], 1, 1) + datetime.timedelta(days=int(doy[i]) - 1)
        time_of_day = datetime.timedelta(seconds=final_data[i, 1])  # Time of day in seconds
        final_datetime = base_date + time_of_day
        dmsp_dates.append(final_datetime)

    # Convert dmsp_dates to a numpy array and sort it
    dmsp_dates = n.array(dmsp_dates)
    sorted_indices = n.argsort(dmsp_dates)
    sorted_dmsp_dates = dmsp_dates[sorted_indices]
    sorted_final_data = final_data[sorted_indices]

    # Define columns and their corresponding quality flags
    quality_flag_map = {
        21: 2,  # 'ion temperature' affected by 'qf ion temperature'
        13: 3,  # 'Vx' affected by 'qf Vx'
        18: 4,  # 'O+ frac' affected by 'qf O+ frac'
        19: 5,  # 'H+ frac' affected by 'qf H+ frac'
        20: 6,  # 'He+ frac' affected by 'qf He+ frac'
        14: 7,  # 'Vy' affected by 'qf IDM Vy and Vz'
        15: 7   # 'Vz' affected by 'qf IDM Vy and Vz'
    }

    # Apply quality flag filtering: Set to NaN where quality is greater than 2
    filtered_data = n.copy(sorted_final_data)
    for col, qf_col in quality_flag_map.items():
        quality_mask = sorted_final_data[:, qf_col] <= 2  # Only keep rows with quality flag 1 or 2
        filtered_data[~quality_mask, col] = n.nan  # Set values with bad quality to NaN

    # Interpolate to one-minute intervals
    start_date = sorted_dmsp_dates[0]
    end_date = sorted_dmsp_dates[-1]
    one_minute_intervals = n.arange(start_date, end_date, datetime.timedelta(minutes=1)).astype(datetime.datetime)

    # Allocate space for interpolated data
    interpolated_data = n.empty((len(one_minute_intervals), filtered_data.shape[1]))
    interpolated_data[:] = n.nan  # Initialize with NaNs

    # Perform linear interpolation for each column individually
    for col in range(filtered_data.shape[1]):
        valid_mask = ~n.isnan(filtered_data[:, col])
        if n.sum(valid_mask) > 1:  # Need at least two valid points to interpolate
            interpolated_data[:, col] = n.interp(
                n.array([(t - start_date).total_seconds() for t in one_minute_intervals]),
                n.array([(t - start_date).total_seconds() for t in sorted_dmsp_dates[valid_mask]]),
                filtered_data[valid_mask, col]
            )

    return one_minute_intervals,interpolated_data

def convert_longitude(degrees):
    # Convert degrees to radians
    radians = n.radians(degrees)
    # Wrap radians to [-pi, pi]
    radians_wrapped = ((radians + n.pi) % (2 * n.pi)) - n.pi
    return radians_wrapped

def PlotStuff(i,time,nLon,nLat,nLev,longitudes,latitudes,lev,ilon,z1,VAR1,VAR2,VAR3,NEE,runPath,runTag,proj_alt,const_alt,do_delta,
obstime,obslon,obslat,obsvar):
    low_lat = 0. #equator
    # = n.zeros([nLat,nLon])
    simlon = n.degrees(longitudes)
    simlat = n.degrees(latitudes)

    # Print the formatted string using the attributes of the datetime object
    print('%4d-%02d-%02d %02d:%02d:%02d' % (time.year, time.month, time.day, time.hour, time.minute, time.second))

    # Define local time labels (6, 12, 18, and 24 hours)
    local_times = ['06:00', '12:00', '18:00', '24:00']
    local_time_positions = [90, 0, -90, -180]  # Corresponding longitudes

    #print('Sizes: ', n.shape(vals1),n.shape(lon),n.shape(col))
    p.clf()
    # Create a figure with two subplots
    fig, axes = plt.subplots(nrows=2, ncols=2, subplot_kw={'projection': ccrs.PlateCarree()}, figsize=(12, 8))
    #fig, axes = plt.subplots(nrows=2, ncols=1, subplot_kw={'projection': ccrs.Orthographic(0,90)}, figsize=(12, 8))

    ax1 = axes[0,0]
    ax2 = axes[0,1]
    ax3 = axes[1,0]
    ax4 = axes[1,1]

    ax4.remove()  # Remove the existing ax4 with the PlateCarree projection
    ax4 = fig.add_subplot(2, 2, 4)  # Re-create ax4 as a regular subplot

    # Plot TEC1 using pcolormesh

    # Set extent to focus on the area from the North Pole to the equator
    ##ax1.set_extent([-180, 180, 0, 90], ccrs.PlateCarree())

    print("MIN: ",n.amin(VAR1))
    #im1 = ax1.pcolormesh(simlon, simlat, VAR1, transform=ccrs.PlateCarree(), cmap='viridis_r',vmin=-2500,vmax=0)
    im1 = ax1.pcolormesh(simlon, simlat, n.log10(abs(VAR1)), transform=ccrs.PlateCarree(), cmap='viridis',vmin=-1,vmax=2.8)
    ax1.coastlines(resolution = '110m',color='black')
    ax1.add_feature(cfeature.OCEAN, zorder=0, edgecolor='white')# Add gridlines and labels
    #ax1.add_feature(cfeature.LAND)
    #ax1.add_feature(cfeature.COASTLINE)
    ax1.add_feature(Nightshade(time, alpha=0.2))
    #ax1.set_title('Observed',fontsize=14,loc='left')
    cbar = plt.colorbar(im1, ax=ax1, orientation='horizontal', fraction=0.046, pad=0.14)
    cbar.set_label('Log10 O+ Loss (cm-3s-1)',fontsize=10)
    cbar.ax.tick_params(labelsize=8)  # Set font size for colorbar ticks

    ##    # Add local time labels
    ##for lt, pos in zip(local_times, local_time_positions):
    ##    ax1.text(pos, 90, lt, transform=ccrs.PlateCarree(),
    ##            horizontalalignment='center', verticalalignment='center', fontsize=12, fontweight='bold')

    # Set circular boundary
    ##set_circular_boundary(ax1, radius=1.0)

    gl = ax1.gridlines(draw_labels=True, linewidth=1, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    gl.bottom_labels = True
    gl.xlabel_style = {'size': 18, 'color': 'black'}
    gl.ylabel_style = {'size': 18, 'color': 'black'}

    print("MAX: ", n.amax(VAR2))
    # Plot TEC1 using pcolormesh
    #im2 = ax2.pcolormesh(simlon, simlat, VAR2, transform=ccrs.PlateCarree(), cmap='viridis',vmin=0,vmax=2500)
    im2 = ax2.pcolormesh(simlon, simlat, n.log10(abs(VAR2)), transform=ccrs.PlateCarree(), cmap='viridis',vmin=-1,vmax=2.8)
    ax2.coastlines(resolution = '110m',color='black')
    ax2.add_feature(cfeature.OCEAN, zorder=0, edgecolor='white')# Add gridlines and labels
    ax2.add_feature(Nightshade(time, alpha=0.2))
    #ax2.set_title('Simulated',fontsize=14,loc='left')
    cbar = plt.colorbar(im2, ax=ax2, orientation='horizontal', fraction=0.046, pad=0.14)
    cbar.set_label('Log10 O+ Prod (cm-3s-1)', fontsize=10)
    cbar.ax.tick_params(labelsize=8)  # Set font size for colorbar ticks

    gl = ax2.gridlines(draw_labels=True, linewidth=1, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    gl.bottom_labels = True
    gl.xlabel_style = {'size': 18, 'color': 'black'}
    gl.ylabel_style = {'size': 18, 'color': 'black'}

    # Plot TEC1 using pcolormesh
    im3 = ax3.pcolormesh(simlon, simlat, VAR3, transform=ccrs.PlateCarree(), cmap='inferno',vmin=100,vmax=1200)
    ax3.coastlines(resolution = '110m',color='black')
    ax3.add_feature(cfeature.OCEAN, zorder=0, edgecolor='white')# Add gridlines and labels
    ax3.add_feature(Nightshade(time, alpha=0.2))
    #ax3.set_title('Simulated',fontsize=14,loc='left')
    cbar = plt.colorbar(im3, ax=ax3, orientation='horizontal', fraction=0.046, pad=0.14)
    cbar.set_label('HMF2 (km)',fontsize=10)
    cbar.ax.tick_params(labelsize=8)  # Set font size for colorbar ticks

    gl = ax3.gridlines(draw_labels=True, linewidth=1, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    gl.bottom_labels = True
    gl.xlabel_style = {'size': 18, 'color': 'black'}
    gl.ylabel_style = {'size': 18, 'color': 'black'}

    # Plot TEC1 using pcolormesh
    simlat2D = n.empty(n.shape(NEE))
    for ii in range(nLat):
        simlat2D[:,ii] = n.degrees(latitudes[ii])
    print("SHAPES: ",n.shape(simlat2D),n.shape(z1[:,:,ilon]),n.shape(NEE))
    print(f"MAX/MIN: {n.amax(NEE)} {n.amin(NEE)}")
    #im4 = ax4.pcolormesh(simlat2D, z1[:,:,ilon], NEE, transform=ccrs.PlateCarree(), cmap='cividis')#,vmin=100,vmax=1200)
    im4 = ax4.pcolormesh(simlat2D, z1[:,:,ilon]/1e5, n.log10(NEE), cmap='viridis',vmin=4,vmax=6.5)
    #ax4.coastlines(resolution = '110m',color='black')
    #ax4.add_feature(cfeature.OCEAN, zorder=0, edgecolor='white')# Add gridlines and labels
    #ax4.add_feature(Nightshade(time, alpha=0.2))
    #ax3.set_title('Simulated',fontsize=14,loc='left')
    cbar = plt.colorbar(im4, ax=ax4, orientation='horizontal', fraction=0.046, pad=0.14)
    cbar.set_label('Log10 e- Density @ 145 E',fontsize=10)
    cbar.ax.tick_params(labelsize=8)  # Set font size for colorbar ticks

    #gl = ax4.gridlines(draw_labels=True, linewidth=1, color='gray', alpha=0.5, linestyle='--')
    gl = ax4
    gl.top_labels = False
    gl.right_labels = True
    gl.left_labels = False
    gl.bottom_labels = True
    gl.xlabel_style = {'size': 12, 'color': 'black'}
    gl.ylabel_style = {'size': 12, 'color': 'black'}
    gl.set_ylabel('Altitude (km)')
    gl.set_xlabel('Latitude')

    # Add a single colorbar for both plots
    ##cbar = fig.colorbar(im1, ax=axes[0], orientation='vertical', shrink=0.7)
    ##cbar.set_label('O+ Loss (cm-3s-1)',fontsize=10)
    # Add a single colorbar for both plots
    ##cbar = fig.colorbar(im2, ax=axes[1], orientation='vertical', shrink=0.7)
    ##cbar.set_label('O+ Prod (cm-3s-1)',fontsize=10)
    # Add a single colorbar for both plots
    ##cbar = fig.colorbar(im3, ax=axes[2], orientation='vertical', shrink=0.7)
    ##cbar.set_label('HMF2 (km)',fontsize=10)

    # Add a title to the entire figure
    title = 'TGCM ' + runTag + '\n%4d-%02d-%02d  %02d:%02d:%02d' %(time.year, time.month, time.day, time.hour, time.minute, time.second)
    fig.suptitle(title, fontsize=16, multialignment='center', y=0.95)

    # Adjust layout
    #plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.tight_layout()

    savefigName = os.path.join(runPath,'figs','combo','frame_'+fnout+'_'+'%03d'%proj_alt+'km_'+'%04d'%(i)+'.png')

    p.savefig(savefigName,dpi=300,bbox_inches='tight')
    p.close()

def PlotHMFwDMSP(i,time,nLon,nLat,nLev,longitudes,latitudes,lev,ilon,z1,VAR1,fnvar1,runPath,runTag,proj_alt,const_alt,do_delta,
obstime,obsvar):
    low_lat = 0. #equator
    # = n.zeros([nLat,nLon])
    simlon = n.degrees(longitudes)
    simlat = n.degrees(latitudes)

    dmsp_time_idx = n.searchsorted(obstime, time)
    obslon = n.degrees(convert_longitude(obsvar[dmsp_time_idx, 10]))
    obslat = obsvar[dmsp_time_idx, 9]

    # Print the formatted string using the attributes of the datetime object
    print('%4d-%02d-%02d %02d:%02d:%02d' % (time.year, time.month, time.day, time.hour, time.minute, time.second))

    # Define local time labels (6, 12, 18, and 24 hours)
    local_times = ['06:00', '12:00', '18:00', '24:00']
    local_time_positions = [90, 0, -90, -180]  # Corresponding longitudes

    #print('Sizes: ', n.shape(vals1),n.shape(lon),n.shape(col))
    p.clf()
    # Create a figure with two subplots
    fig, axes = plt.subplots(nrows=1, ncols=1, subplot_kw={'projection': ccrs.PlateCarree()}, figsize=(12, 8))
    #fig, axes = plt.subplots(nrows=2, ncols=1, subplot_kw={'projection': ccrs.Orthographic(0,90)}, figsize=(12, 8))

    ax1 = axes
    #ax2 = axes[0,1]
    #ax3 = axes[1,0]
    #ax4 = axes[1,1]

    #ax4.remove()  # Remove the existing ax4 with the PlateCarree projection
    #ax4 = fig.add_subplot(2, 2, 4)  # Re-create ax4 as a regular subplot

    # Plot TEC1 using pcolormesh

    # Set extent to focus on the area from the North Pole to the equator
    ##ax1.set_extent([-180, 180, 0, 90], ccrs.PlateCarree())

    print("MIN: ",n.amin(VAR1))
    #im1 = ax1.pcolormesh(simlon, simlat, VAR1, transform=ccrs.PlateCarree(), cmap='viridis_r',vmin=-2500,vmax=0)
    im1 = ax1.pcolormesh(simlon, simlat, VAR1, transform=ccrs.PlateCarree(), cmap='inferno',vmin=100,vmax=1200)
    ax1.coastlines(resolution = '110m',color='black')
    ax1.add_feature(cfeature.OCEAN, zorder=0, edgecolor='white')# Add gridlines and labels
    #ax1.add_feature(cfeature.LAND)
    #ax1.add_feature(cfeature.COASTLINE)
    ax1.add_feature(Nightshade(time, alpha=0.2))
    # Plot the marker on the map at the specified location
    ax1.plot(obslon, obslat, marker="*", color='blue', markersize=8, transform=ccrs.PlateCarree())

    #ax1.set_title('Observed',fontsize=14,loc='left')
    cbar = plt.colorbar(im1, ax=ax1, orientation='horizontal', fraction=0.046, pad=0.14)
    cbar.set_label('Log10 O+ Loss (cm-3s-1)',fontsize=10)
    cbar.ax.tick_params(labelsize=8)  # Set font size for colorbar ticks

    gl = ax1.gridlines(draw_labels=True, linewidth=1, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    gl.bottom_labels = True
    gl.xlabel_style = {'size': 18, 'color': 'black'}
    gl.ylabel_style = {'size': 18, 'color': 'black'}

    # Add a title to the entire figure
    title = 'TGCM ' + runTag + '\n%4d-%02d-%02d  %02d:%02d:%02d' %(time.year, time.month, time.day, time.hour, time.minute, time.second)
    fig.suptitle(title, fontsize=16, multialignment='center', y=0.95)

    # Adjust layout
    #plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.tight_layout()

    savefigName = os.path.join(runPath,'figs',fnvar1,'frame_'+fnout+'_'+'%03d'%proj_alt+'km_'+'%04d'%(i)+'.png')

    p.savefig(savefigName,dpi=300,bbox_inches='tight')
    p.close()

def PlotPolar(i,time,nLon,nLat,nLev,longitudes,latitudes,hemisphere,lev,ilev,z1,VAR1,z2,DEN2,runPath,runTag,proj_alt,const_alt,do_delta):
    low_lat = 0. #equator
    # = n.zeros([nLat,nLon])
    lon = longitudes
    lat = latitudes
    col = n.pi/2 - latitudes
    colN = col[col<(n.pi*(90.-low_lat)/180.)]
    colS = col[col>(n.pi*(90.+low_lat)/180.)]
    colS = n.pi - colS
    dlon = (time.hour + time.minute/60.)/24.*2*n.pi
    lon = lon + dlon + n.pi
    lon = n.append(lon,lon[0]+2.*n.pi)

    '''
    low_lat = 45. #equator
    # = n.zeros([nLat,nLon])
    lon1 = longitudes1
    col1 = colatitudes1
    col1N = col1[col1<(n.pi*(90.-low_lat)/180.)]
    col1S = col1[col1>(n.pi*(90.+low_lat)/180.)]
    col1S = n.pi - col1S
    dlon = (time.hour + time.minute/60.)/24.*2*n.pi
    lon1 = lon1 + dlon
    lon1 = n.append(lon1,lon1[0]+2.*n.pi)

    low_lat = -45. #equator
    # = n.zeros([nLat,nLon])
    lon = longitudes
    lat = latitudes
    col = n.pi/2 - latitudes
    col = col[col>(n.pi*(90.-low_lat)/180.)]
    col = n.pi - col #southern hemisphere reverse colat
    dlon = (time.hour + time.minute/60.)/24.*2*n.pi
    lon = lon + dlon + n.pi
    lon = n.append(lon,lon[0]+2.*n.pi)
    '''

    if (len(n.shape(VAR1)) == 2):
        VAR_plot = VAR1*1e-12

    valsN = VAR_plot[col<(n.pi*(90.-low_lat)/180.)]
    valsS = VAR_plot[col>(n.pi*(90.+low_lat)/180.)]
    valsN = n.append(valsN,valsN[:,:1],axis=1)
    valsS = n.append(valsS,valsS[:,:1],axis=1)

    print("VarMax: ",n.max(VAR_plot))

    lower = 0
    upper = 75

    hour_labels = ['06','12','18','00']
    #circle_list = [10,20,30,40,50,60,70,80]
    circle_list = [30,60]
    # convert to string and add degree symbol
    lbls = [str(elem)+u'\xb0' for elem in circle_list]
    hour_labels = ['06','12','18','00']
    LW = 1.0
    latlblclr = 'black'
    #circles = n.sin(n.array(circle_list)*n.pi/180.)
    circles = n.array(circle_list)*n.pi/180.
    tOff = n.pi/2.

    # Print the formatted string using the attributes of the datetime object
    print('%4d-%02d-%02d %02d:%02d:%02d' % (time.year, time.month, time.day, time.hour, time.minute, time.second))
    #print('Sizes: ', n.shape(vals1),n.shape(lon),n.shape(col))
    p.figure(figsize=(12,6))
    p.suptitle('%4d-%02d-%02d  %02d:%02d:%02d' %
           (time.year, time.month, time.day,
           time.hour, time.minute, time.second),
           fontsize=14,ha='center',va='top')

    ax=p.subplot(211,polar=True)
    pp=ax.pcolormesh(lon+tOff,colN,valsN,cmap='viridis',shading='auto',vmin=lower,vmax=upper)#,norm="log")#,vmin=lower,vmax=upper)
    #ax.set_xscale('log')
    #ax.text(90,1.6,runTag[0])
    #ax.set_title(runTag[0])
    #cb=plt.colorbar(pp,ax=ax,pad=0.1,shrink=0.5,orientation="horizontal")
    #cb.set_label('Pedersen Conductance North [S]')
    cb=plt.colorbar(pp,ax=ax,pad=0.1,shrink=1.0,orientation="vertical")
    cb.set_label('TEC [TECU]')
    plt.thetagrids((0.,90.,180.,270.),hour_labels)
    plt.rgrids(circles,lbls,fontsize=8,color='silver')
    ax.grid(True,linewidth=1)

    ax=p.subplot(212,polar=True)
    pp=ax.pcolormesh(lon+tOff,colS,valsS,cmap='viridis',shading='auto',vmin=lower,vmax=upper)#,norm="log")#,vmin=lower,vmax=upper)
    #ax.set_xscale('log')
    #ax.text(90,1.6,runTag[0])
    #ax.set_title(runTag[0])
    cb=plt.colorbar(pp,ax=ax,pad=0.1,shrink=1.0,orientation="vertical")
    cb.set_label('TEC [TECU]')
    plt.thetagrids((0.,90.,180.,270.),hour_labels)
    plt.rgrids(circles,lbls,fontsize=8,color='silver')
    ax.grid(True,linewidth=1)

    savefigName = os.path.join(runPath,'figs',hemisphere,'frame_'+fnout+'_'+'%4d-%02d-%02d-%02d-%02d-%02d'%(tt.tm_year,tt.tm_mon,tt.tm_mday,tt.tm_hour,tt.tm_min,tt.tm_sec)+'.png')
    p.savefig(savefigName,dpi=600,bbox_inches='tight')
    #p.savefig(savefigName+'.eps',format='eps',dpi=600,bbox_inches='tight')
    p.close()

def longitude_to_local_time(longitude):
    # Convert longitude to hours (each 15 degrees of longitude corresponds to 1 hour)
    utc_offset_hours = longitude / 15.0

    # Ensure utc_offset_hours is within the range of -12 to +12
    if utc_offset_hours > 12:
        utc_offset_hours -= 24
    elif utc_offset_hours < -12:
        utc_offset_hours += 24

    # Format the local time as a string
    local_time = f"{int(utc_offset_hours):02d}:00"
    return local_time

def latitude_formatter(latitude):
    # Format latitude as a string with degree symbol
    return f"{latitude:.0f}°"

def getObsData():
    fndir = '/glade/u/home/phamkh/ipy/'
    fn_list = ['gps240509g.002.hdf5','gps240510g.002.hdf5','gps240511g.002.hdf5']
    # Initialize lists to store data
    tec = []
    gdlat = []
    glon = []
    ts = []
    for f,fn in enumerate(fn_list):
        #print(f,fn)
        #fn_full = os.path.join(os.getcwd(),fn)
        #print(fn_full)
        fn_full = os.path.join(fndir,fn)
        with h5py.File(fn_full,'r') as gpsfile:
            ttec = gpsfile['Data']['Array Layout']['2D Parameters']['tec'][:] #lat, lon, time
            tgdlat = gpsfile['Data']['Array Layout']['gdlat'][:] # lat
            tglon = gpsfile['Data']['Array Layout']['glon'][:] # lon
            tts = gpsfile['Data']['Array Layout']['timestamps'][:] #time, unix time
            if f == 0:
                tec = ttec
                gdlat = tgdlat
                glon = tglon
                ts = tts
            else:
                # Append data to the respective lists
                tec = n.concatenate((tec,ttec),axis=2)
                if n.all(gdlat != tgdlat):
                    print("GDLAT not the same")
                if n.all(glon != tglon):
                    print("GLON not the same")
                ts = n.concatenate((ts,tts))

    # Convert to a datetime object
    tslen = len(ts)
    tsdate = []
    for i in range(tslen):
        tsdate.append(datetime.datetime.utcfromtimestamp(ts[i]))

    return (tsdate,glon,gdlat,tec)

def getObsAtTime(obstime,obsvar,tt):
    nT = len(obstime)
    mintime = datetime.timedelta.max
    minindex = 99999999
    for i in range(len(obstime)):
        A = obstime[i] - tt
        if abs(A) < mintime:
            mintime = abs(A)
            minindex = i
    return(minindex)

# Function to create a circular boundary for polar plots
def set_circular_boundary(ax, radius):
    theta = n.linspace(0, 2*n.pi, 100)
    x = radius * n.cos(theta)
    y = radius * n.sin(theta)
    boundary = n.vstack([x, y]).T
    ax.set_boundary(Circle((0.5, 0.5), 0.5, transform=ax.transAxes, color='none'))


#args = ((i,time,nLon,nLat,nLev,longitudes[i],latitudes[i],hemisphere,lev,ilev,z[i],VAR[i],z[i+1],VAR[i+1],runPath,runTag,proj_alt,const_alt,do_delta) for i,time in enumerate(timeRange[index0:index1-1]))

obsdate,obsdat = getDMSP_data()

#args = ((i,time,nLon,nLat,nLev,longitudes[i],latitudes[i],lev,ilev,z[i],VAR[i],z[i+1],VAR[i+1],runPath,runTag,proj_alt,const_alt,do_delta) for i,time in enumerate(timeRange[index0:index1-1]))

print(f'SHAPES: {n.shape(VAR1)} {n.shape(VAR2)} {n.shape(VAR3)}')

args = ((i,time,nLon,nLat,nLev,longitudes,latitudes,lev,nearest_index,z[i],VAR1[i],fnvar1,runPath,runTag,proj_alt,const_alt,do_delta,
obsdate,obsdat) for i,time in enumerate(timeRange))

#for i,time in enumerate(timeRange[index0:index1]):

print('This system has ',cpu_count(logical= False),' cpus.')
ncpus = min(int(ncpus),cpu_count(logical=False))
print('We will use ',ncpus,' cpus for parallelization')

# Create the plots in a memory buffer.
mpl.use('Agg')

# Set global plot font options.
mpl.rc('mathtext', fontset='stixsans', default='regular')
mpl.rc('font', size=24)

if not(SOUTH):
    with Pool(processes=ncpus) as pl:
        pl.starmap(PlotHMFwDMSP,args)
        #pl.starmap(PlotPolar,args)
elif SOUTH:
    with Pool(processes=ncpus) as pl:
        pl.starmap(PlotSouth,args)
else:
    print("SOUTH??: ", SOUTH)

#movieEncoder = pyLTR.Graphics.ffmpeg()
#movieExtension = 'mp4'
#hasMovieConverter = True
#
#frameDir=os.path.join(runPath,'figs',hemisphere)
#if hasMovieConverter:
#    movieEncoder.encode( frameDir, 'frame_tgcm2sum_', '%05d', 'png', 'tgcm2_'+runTag+'_summary_'+hemisphere+'.'+movieExtension )

exit()
