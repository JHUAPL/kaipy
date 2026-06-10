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
from tqdm import tqdm
import concurrent.futures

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
runPath = '/glade/u/home/phamkh/scratch_de/May10_2024_nw_gQtQrQ_r1.35_k2_z9/'
runName = 'May10_2024_nw_gQtQrQ_r1.35_k2_z9'
runPath = '/glade/campaign/hao/msphere/phamkh/May10_2024_gQtQrQ_r1.35_k18_z9/'
runName = 'May10_2024_gQtQrQ_r1.35_k18_z9'
runPath = '/glade/derecho/scratch/phamkh/May10_2024_denfix_gQtQrQ_r1.35_k1_z9/'
runName = 'May10_2024_denfix_gQtQrQ_r1.35_k1_z9'
runPath = '/glade/derecho/scratch/phamkh/May10_2024_denfix_gQtQrQ_r1.35_k3_z9/'
runName = 'May10_2024_denfix_gQtQrQ_r1.35_k3_z9'
runTag = runName

t0 = '2024-05-10-00-00-00'
t1 = '2024-05-12-00-00-00'
#t0 = '2024-05-11-00-40-00'
#t1 = '2024-05-11-00-44-00'

runName = 'Nov2021Storm-s3'
runPath = '/glade/u/home/wiltbemj/scratch/Ortiz/Nov2021Storm-s3'
t0 = '2021-11-03-14-00-00'
t1 = '2021-11-05-14-00-00'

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
ncpus = 256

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
fnvar = 'SON2'
fnout = 'tgcm_ON2_integ'
fnvar = 'TEC'
fnout = 'tgcm_TEC_obs_log'

doLog = True

GOLD = False
proj_alt = 400. #km
pressure_level = -2
const_alt = False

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

## we probably don't need this section
#regex = (r'^([\S\-]+)' + r'_sech_tie_\d{4}\-\d{2}\-\d{2}T\d{2}')
#r = re.match(regex,os.path.basename(fileList[0]))
#if (len(r.groups()) < 1) or (r.groups()[0] != runName):
#    raise(Exception, 'Could not determine run name. Are you looking at the correct directory?')
##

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
VAR = []
JH = []
DEN=[]

a1 = -2

for f in fileList:
    print( f)
    print( 'Reading file: ',f)
    dataset = Dataset(f)
    years = dataset.variables['year'][:]
    times = dataset.variables['mtime'][:]
    lev = dataset.variables['lev'][:]
    l = dataset.variables['lon'][:]
    l = l*n.pi/180. # convert to radians
    t = dataset.variables['lat'][:]
    t = t *n.pi/180. #convert to radians
    #t = n.pi/2 - t #colatitude
    longitudes = l
    latitudes = t 
    nLon = len(l)
    nLat = len(t)
    #
    #for i in range(len(lev)):
    #    print(lev[i],pressure_level)
    #    if lev[i] >= pressure_level:
    #        ilev = i
    #        break
    nLev = len(lev)
    for i in range(4,len(years),5):
        d = datetime.datetime(years[i],1,1)
        d += datetime.timedelta( float(times[i][0] - 1.), #month & day of year
                                 float(times[i][1]*60.0*60.0) + # hour of day
                                 float(times[i][2]*60.0) # minute of day
                                 )
        timeRange.append( d )
        if (d >= t0):
            print('Read time: ',t0,t1,d)
            if t1:
                if d>t1:
                    break
            print( str(d))
            for k in range(len(lev)):
                #print(lev[k],pressure_level)
                if lev[k] >= pressure_level:
                    ilev = k
                    break
            data0 = dataset.variables['Z'][i,:,:,:]
            z.append( data0 )
            #data1 = dataset.variables['Z'][i,ilev,:,:]
            #data1 = data1/100000.
            #Z.append( data1 )
            #data2 = dataset.variables['TN'][i,ilev,:,:]
            #T_N.append( data2 )
            #o1 = dataset.variables['O1'][i,:,:,:]
            #o2 = dataset.variables['O2'][i,:,:,:]
            #n2 = 1. - o2 - o1
            #on2 = o2/n2
            #O_1.append(o1)
            #O_2.append(o2)
            #N_2.append(n2)
            #ON_2.append(on2)
            #so1 = n.zeros([nLat,nLon])
            #sn2 = n.zeros([nLat,nLon])
            #for iA in range(nLev-1,0,-1):
            #   for il in range(nLon):
            #      for it in range(nLat):
            #         #if z[iA,it,il] > 14000000.:
            #         if sn2[it,il] > 1.e17:
            #            continue
            #         n2 = 1. - o2[iA,it,il] - o1[iA,it,il]
            #         sn2[it,il] = sn2[it,il] + n2
            #         so1[it,il] = so1[it,il] + o1[iA,it,il]
            #sON_2.append(so1/sn2)
            #nmf = dataset.variables['NMF2'][i,:,:]
            #nmf2.append(nmf)
            #ne0 = dataset.variables['NE'][i,:,:,:]
            #NE.append(ne0)
            #jh = dataset.variables['QJOULE_INTEG'][i,:,:]
            #JH.append(jh)
            #den0 = dataset.variables['DEN'][i,:,:,:]
            #DEN.append(den0)

            if (fnvar == 'ON2'):
                O_1 = dataset.variables['O1'][i,k,:,:]
                O_2 = dataset.variables['O2'][i,k,:,:]
                N_2 = 1 - O_1 - O_2
                varout = O_1/N_2
            elif (fnvar == 'SON2'):
                O_1 = dataset.variables['O1'][i,:,:,:]
                O_2 = dataset.variables['O2'][i,:,:,:]
                N_2 = 1 - O_1 - O_2
                so1 = n.zeros([nLat,nLon])
                sn2 = n.zeros([nLat,nLon])
                for iA in range(nLev-1,0,-1):
                    for il in range(nLon):
                        for it in range(nLat):
                            #if z[iA,it,il] > 14000000.:
                            if sn2[it,il] > 1.e17:
                                continue
                            n2 = 1. - o2[iA,it,il] - o1[iA,it,il]
                            sn2[it,il] = sn2[it,il] + n2
                            so1[it,il] = so1[it,il] + o1[iA,it,il]
                varout = so1/sn2

            elif (len(n.shape(dataset.variables[fnvar][:])) == 3):
                #tec = dataset.variables['TEC'][i,:,:]
                #TEC.append(tec)
                varout = dataset.variables[fnvar][i,:,:]
            else:
                if (const_alt):
                    varout = dataset.variables[fnvar][i,:,:,:]
                else:
                    varout = dataset.variables[fnvar][i,k,:,:]
            VAR.append(varout)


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
#dirname = os.path.join(runPath,'figs',fnvar)
dirname = os.path.join('/glade/derecho/scratch/phamkh/','figs',fnvar)
if not os.path.exists(dirname):
    os.makedirs( dirname )

def PlotStuff(i,time,nLon,nLat,nLev,longitudes,latitudes,lev,ilev,z1,VAR1,z2,VAR2,runPath,runTag,proj_alt,const_alt,do_delta,
obstime,obslon,obslat,obsvar):
    low_lat = 0. #equator
    # = n.zeros([nLat,nLon])
    simlon = n.degrees(longitudes)
    simlat = n.degrees(latitudes)

    if do_delta:
        simdat = VAR2 - VAR1
    else:
        simdat = VAR1
    simdat = simdat*1e-12

    # Print the formatted string using the attributes of the datetime object
    #print('%4d-%02d-%02d %02d:%02d:%02d' % (time.year, time.month, time.day, time.hour, time.minute, time.second))

    obsind = getObsAtTime(obstime,obsvar,time)

    # Define local time labels (6, 12, 18, and 24 hours)
    local_times = ['06:00', '12:00', '18:00', '24:00']
    local_time_positions = [90, 0, -90, -180]  # Corresponding longitudes

    #print('Sizes: ', n.shape(vals1),n.shape(lon),n.shape(col))
    p.clf()
    # Create a figure with two subplots
    fig, axes = plt.subplots(nrows=2, ncols=1, subplot_kw={'projection': ccrs.PlateCarree()}, figsize=(12, 8))
    #fig, axes = plt.subplots(nrows=2, ncols=1, subplot_kw={'projection': ccrs.Orthographic(0,90)}, figsize=(12, 8))

    # Plot TEC1 using pcolormesh
    ax1 = axes[0]

    # Set extent to focus on the area from the North Pole to the equator
    ##ax1.set_extent([-180, 180, 0, 90], ccrs.PlateCarree())

    if doLog:
        im1 = ax1.pcolormesh(obslon, obslat, n.log10(obsdat[:,:,obsind]), transform=ccrs.PlateCarree(), cmap='jet',vmin=0,vmax=2)
    else:
        im1 = ax1.pcolormesh(obslon, obslat, obsdat[:,:,obsind], transform=ccrs.PlateCarree(), cmap='jet',vmin=0,vmax=50)

    ax1.coastlines(resolution = '110m',color='black')
    ax1.add_feature(cfeature.OCEAN, zorder=0, edgecolor='white')# Add gridlines and labels
    #ax1.add_feature(cfeature.LAND)
    #ax1.add_feature(cfeature.COASTLINE)
    ax1.add_feature(Nightshade(time, alpha=0.2))
    ax1.set_title('Observed',fontsize=14,loc='left')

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

    # Plot TEC1 using pcolormesh
    ax2 = axes[1]
    if doLog:
        im2 = ax2.pcolormesh(simlon, simlat, n.log10(simdat), transform=ccrs.PlateCarree(), cmap='jet',vmin=0,vmax=2)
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
    title = 'TGCM ' + runTag + '\n%4d-%02d-%02d  %02d:%02d:%02d' %(time.year, time.month, time.day, time.hour, time.minute, time.second)
    fig.suptitle(title, fontsize=16, multialignment='center', y=0.95)

    # Adjust layout
    #plt.tight_layout(rect=[0, 0, 1, 0.95])

    savefigName = os.path.join('/glade/derecho/scratch/phamkh/','figs',fnvar,'frame_'+fnout+'_'+'%03d'%proj_alt+'km_'+'%04d'%(i)+'.png')

    p.savefig(savefigName,dpi=300,bbox_inches='tight')
    p.close()

def PlotPolar(i,time,nLon,nLat,nLev,longitudes,latitudes,hemisphere,lev,ilev,z1,VAR1,z2,DEN2,runPath,runTag,proj_alt,const_alt,do_delta,
obstime,obslon,obslat,obsvar):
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
    #fndir = '/glade/u/home/phamkh/ipy/'
    #fn_list = ['gps240509g.002.hdf5','gps240510g.002.hdf5','gps240511g.002.hdf5']

    fndir = '/glade/u/home/sortiz/sortizwork/Ortiz/.ipynb_checkpoints/madrigal_tec_data'
    h5_files = sorted(glob.glob(os.path.join(fndir, "*.hdf5")))

    # Initialize lists to store data
    tec = []
    gdlat = []
    glon = []
    ts = []
    for f,fn in enumerate(h5_files):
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

obsdate,obslon,obslat,obsdat = getObsData()

#args = ((i,time,nLon,nLat,nLev,longitudes[i],latitudes[i],lev,ilev,z[i],VAR[i],z[i+1],VAR[i+1],runPath,runTag,proj_alt,const_alt,do_delta) for i,time in enumerate(timeRange[index0:index1-1]))

args = [(i,time,nLon,nLat,nLev,longitudes,latitudes,lev,ilev,z[i],VAR[i],z[i+1],VAR[i+1],runPath,runTag,proj_alt,const_alt,do_delta,obsdate,obslon,obslat,obsdat) for i,time in enumerate(timeRange[index0:index1-1])]

#for i,time in enumerate(timeRange[index0:index1]):

print('This system has ',cpu_count(logical= False),' cpus.')
ncpus = min(int(ncpus),cpu_count(logical=False)*2)
print('We will use ',ncpus,' cpus for parallelization')

# Create the plots in a memory buffer.
mpl.use('Agg')

# Set global plot font options.
mpl.rc('mathtext', fontset='stixsans', default='regular')
mpl.rc('font', size=24)

if not(SOUTH):
    if not(GOLD):
        print('Doing multithreading on', ncpus, 'threads')
        with concurrent.futures.ProcessPoolExecutor(max_workers=ncpus) as executor:
            futures = [executor.submit(PlotStuff, *args_tuple) for args_tuple in args]
            for _ in tqdm(concurrent.futures.as_completed(futures), total=len(futures)):
                pass
    else:
        with Pool(processes=ncpus) as pl:
            list(tqdm(pool.starmap(PlotPolar, ag), total=len(ag), desc="Generating images"))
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
