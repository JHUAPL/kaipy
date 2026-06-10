from netCDF4 import Dataset
from skyfield.api import EarthSatellite, load, wgs84
import pylab as p
import numpy as n
import datetime
import glob
import os
import re
from multiprocessing import Pool
from psutil import cpu_count
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib as mpl
import cartopy
import cartopy.feature as cfeature
import cartopy.crs as ccrs
from matplotlib.ticker import FuncFormatter
from tqdm import tqdm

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
runPath = '/glade/u/home/phamkh/scratch_de/May10_2024_nw_gQtQrQ_r1.35_k2_z9/'
runName = 'May10_2024_nw_gQtQrQ_r1.35_k2_z9'
runPath = '/glade/campaign/hao/msphere/phamkh/May10_2024_gQtQrQ_r1.35_k19_z9/'
runName = 'May10_2024_gQtQrQ_r1.35_k19_z9'
runPath = '/glade/derecho/scratch/phamkh/May10_2024_denfix_gQtQrQ_r1.35_k3_z9/'
runName = 'May10_2024_denfix_gQtQrQ_r1.35_k3_z9'
runPath = '/glade/u/home/phamkh/scratch_de/nov11_2025_gQrQtQ_k1/'
runName = 'geospace'
runTag = runName
t0 = '2025-11-11-20-00-00'
t1 = '2025-11-13-00-00-00'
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
ncpus = 256
do_TEC = False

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
fnvar = 'TEC'
fnout = 'tgcm_TEC'
fnvar = 'TN'
fnout = 'tgcmTN_L-2_GOLD'
fnvar = 'ON_2'
fnout = 'tgcmON_2_GOLD'
fnvar = 'DEN'
fnout = 'tgcm_DEN_polar'

GOLD = False
proj_alt = 590. #km
pressure_level = -2
const_alt = True
polar = True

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
istart = 0*60
istop = 48*60

for f in fileList:
    print( f)
    print( 'Reading file: ',f)
    dataset = Dataset(f)
    years = dataset.variables['year'][:]
    times = dataset.variables['mtime'][:]
    lev = dataset.variables['lev'][:]
    #
    #for i in range(len(lev)):
    #    print(lev[i],pressure_level)
    #    if lev[i] >= pressure_level:
    #        ilev = i
    #        break
    nLev = len(lev)
    for i in range(istart,min(istop,len(years))):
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
            l = dataset.variables['lon'][:]
            l = l*n.pi/180. # convert to radians
            t = dataset.variables['lat'][:]
            t = t *n.pi/180. #convert to radians
            #t = n.pi/2 - t #colatitude
            #longitudes.append( l )
            #latitudes.append( t )
            longitudes = l
            latitudes = t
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
            
            nLon = len(l)
            nLat = len(t)
            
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
            #VAR.append(so1/sn2)
            
            #nmf = dataset.variables['NMF2'][i,:,:]
            #nmf2.append(nmf)
            #ne0 = dataset.variables['NE'][i,:,:,:]
            #NE.append(ne0)
            #jh = dataset.variables['QJOULE_INTEG'][i,:,:]
            #JH.append(jh)
            #den0 = dataset.variables['DEN'][i,:,:,:]
            #DEN.append(den0)

            varout = dataset.variables[fnvar][i,:,:,:]
            #if (fnvar == 'ON2'):
            #    O_1 = dataset.variables['O1'][i,k,:,:]
            #    O_2 = dataset.variables['O2'][i,k,:,:]
            #    N_2 = 1 - O_1 - O_2
            #    varout = O_1/N_2
            #elif (len(n.shape(dataset.variables[fnvar][:])) == 3):
            #    #tec = dataset.variables['TEC'][i,:,:]
            #    #TEC.append(tec)
            #    varout = dataset.variables[fnvar][i,:,:]
            #else:
            #    if (const_alt):
            #        varout = dataset.variables[fnvar][i,:,:,:]
            #    else:
            #        varout = dataset.variables[fnvar][i,k,:,:]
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

index00 = 0
if t0:
    for i,t in enumerate(timeRange):
        if (t0+datetime.timedelta(minutes=1440)) >= t:
            index00 = i-index0
            print( t, index00 )

index11 = len(timeRange)+1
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
dirname = os.path.join(runPath,'figs',fnvar)
if not os.path.exists(dirname):
    os.makedirs( dirname )

def PlotStuff(i,time,nLon,nLat,nLev,longitudes,latitudes,hemisphere,lev,ilev,z1,DEN1,z2,DEN2,runPath,runTag,proj_alt,const_alt,do_delta):
    low_lat = 0. #equator
    # = n.zeros([nLat,nLon])
    lon = longitudes
    lat = latitudes
    col = n.pi/2 - latitudes
    colN = col[col<(n.pi*(90.-low_lat)/180.)]
    colS = col[col>(n.pi*(90.-low_lat)/180.)]
    dlon = (time.hour + time.minute/60.)/24.*2*n.pi
    dlon = 0
    #lon = lon + dlon + n.pi
    lon = n.append(lon,lon[0]+2.*n.pi)

    if (len(n.shape(DEN1)) == 2):
        print("2D: ",n.shape(DEN1))
        DEN_alt = DEN1
    else:
        DEN_alt = n.zeros([nLat,nLon])
        DEN1_alt = n.zeros([nLat,nLon])
        if const_alt:
            for ilon in range(nLon):
                for ilat in range(nLat):
                    '''
                    for ialt in range(nLev):
                        if z1[ialt,ilat,ilon] >= proj_alt*100000.:
                            break
                    if (z1[ialt,ilat,ilon] < proj_alt*100000. or z1[ialt-1,ilat,ilon] > proj_alt*100000.):
                        print('bad altitude:',proj_alt*100000.,z1[ialt-1,ilat,ilon],z[i][ialt,ilat,ilon])
                        exit()
                    #unnormalize B
                    #if not(bx[i][ilat,ilon]**2 + by[i][ilat,ilon]**2 + bz[i][ilat,ilon]**2 == bmag[i][ilat,ilon]**2):
                    #    print 'bmag?:', bx[i][ilat,ilon],by[i][ilat,ilon],bz[i][ilat,ilon],bmag[i][ilat,ilon]
                    frac1 = (z1[ialt,ilat,ilon] - proj_alt*100000.)/n.mean([z1[ialt,ilat,ilon],z1[ialt-1,ilat,ilon]])
                    frac2 = 1 - frac1
                    if not(frac1 + frac2 == 1.):
                        print ('frac:', frac1, frac2)
                    DEN1_alt[ilat,ilon] = DEN1[ialt,ilat,ilon]* frac1 + DEN1[ialt-1,ilat,ilon] * frac2
                    '''
                    DEN1_alt[ilat,ilon] = n.interp(proj_alt*100000.,z1[:,ilat,ilon],DEN1[:,ilat,ilon])
        else:
            DEN1_alt = DEN1[ilev,:,:]

        if do_delta:
            DEN2_alt = n.zeros([nLat,nLon])
            if const_alt:
                for ilon in range(nLon):
                    for ilat in range(nLat):
                        '''
                        for ialt in range(nLev):
                            if z2[ialt,ilat,ilon] >= proj_alt*100000.:
                                break
                        if (z2[ialt,ilat,ilon] < proj_alt*100000. or z2[ialt-1,ilat,ilon] > proj_alt*100000.):
                            print('bad altitude:',proj_alt*100000.,z2[ialt-1,ilat,ilon],z[i][ialt,ilat,ilon])
                            exit()
                        #unnormalize B
                        #if not(bx[i][ilat,ilon]**2 + by[i][ilat,ilon]**2 + bz[i][ilat,ilon]**2 == bmag[i][ilat,ilon]**2):
                        #    print 'bmag?:', bx[i][ilat,ilon],by[i][ilat,ilon],bz[i][ilat,ilon],bmag[i][ilat,ilon]
                        frac1 = (z2[ialt,ilat,ilon] - proj_alt*100000.)/n.mean([z2[ialt,ilat,ilon],z2[ialt-1,ilat,ilon]])
                        frac2 = 1 - frac1
                        if not(frac1 + frac2 == 1.):
                            print ('frac:', frac1, frac2)
                        DEN2_alt[ilat,ilon] = DEN2[ialt,ilat,ilon]* frac1 + DEN2[ialt-1,ilat,ilon] * frac2
                        '''
                        DEN2_alt[ilat,ilon] = n.interp(proj_alt*100000.,z2[:,ilat,ilon],DEN2[:,ilat,ilon])
            else:
                DEN2_alt = DEN2[ilev,:,:]
            DEN_alt = DEN2_alt-DEN1_alt
        else:
            DEN_alt = DEN1_alt
    #DEN_n = DEN1_alt[col<(n.pi*(90.-low_lat)/180.)]
    #DEN_s = DEN1_alt[col>(n.pi*(90.-low_lat)/180.)]
    #vals1 = DEN_n*1e-5
    #vals2 = DEN_alt*1e-5
    #vals3 = DEN_s*1e-5
    #print(n.amax(vals1))
    
    #vals1 = vals1[colatitudes<(n.pi*(90.-low_lat)/180.)]
    #vals2 = vals2[colatitudes<(n.pi*(90.-low_lat)/180.)]
    #vals3 = vals3[colatitudes<(n.pi*(90.-low_lat)/180.)]
    #vals4 = vals4[colatitudes<(n.pi*(90.-low_lat)/180.)]
    #vals5 = vals5[colatitudes<(n.pi*(90.-low_lat)/180.)]
    #vals6 = vals6[colatitudes<(n.pi*(90.-low_lat)/180.)]

    #vals1 = n.append(vals1,vals1[:,:1],axis=1)
    #vals2 = n.append(vals2,vals2[:,:1],axis=1)
    #vals3 = n.append(vals3,vals3[:,:1],axis=1)

    DEN_alt = n.append(DEN_alt,DEN_alt[:,:1],axis=1)

    #longi = {'data':lon,'name':r'\phi','units':r'rad'}
    #lati = {'data':lat,'name':r'\theta','units':r'rad'}
    #colatN = {'data':colN,'name':r'\theta','units':r'rad'}
    #colatS = {'data':colS,'name':r'\theta','units':r'rad'}

    #val1out={'data':vals1,'name':r'NE','units':r'1e5/cm3'}

    #lonplot = lon *24/(2*n.pi)+12.
    #lonplot[lonplot>24] = lonplot[lonplot>24]-24
    #lonplot[lonplot>24] = lonplot[lonplot>24]-24

    lonplot = lon *24/(2*n.pi)#+12.
    lonplot[lonplot>12] = lonplot[lonplot>12]-24
    lonplot[lonplot>12] = lonplot[lonplot>12]-24
    sortLon = n.argsort(lonplot)
    lonplot = lonplot[sortLon]

    DEN_alt = DEN_alt[:,sortLon]
    DEN_alt = n.append(DEN_alt,DEN_alt[:,:1],axis=1)
    #val1Opts={'min':1.,'max':8,'colormap':'viridis','numContours':501} # NE

    tt=time.timetuple()
    print('%4d-%02d-%02d-%02d-%02d-%02d'%(tt.tm_year,tt.tm_mon,tt.tm_mday,tt.tm_hour,tt.tm_min,tt.tm_sec))
    #print('Sizes: ', n.shape(vals1),n.shape(lon),n.shape(col))
    p.clf()
    p.figure(figsize=(16,8))
    if const_alt:
        p.figtext(0.5,0.92,'TGCM '+runTag+' alt: '+str(proj_alt)+
           '\n%4d-%02d-%02d  %02d:%02d:%02d' %
           (tt.tm_year,tt.tm_mon,tt.tm_mday,
           tt.tm_hour,tt.tm_min,tt.tm_sec),
           fontsize=14,multialignment='center')
    else:
        if (len(n.shape(DEN1)) != 2):
            p.figtext(0.5,0.92,'TGCM '+runTag+' plvl: '+str(pressure_level)+
                '\n%4d-%02d-%02d  %02d:%02d:%02d' %
                (tt.tm_year,tt.tm_mon,tt.tm_mday,
                tt.tm_hour,tt.tm_min,tt.tm_sec),
                fontsize=14,multialignment='center')
        else:
            p.figtext(0.3,0.92,'TGCM '+runTag+
                '\n%4d-%02d-%02d  %02d:%02d:%02d' %
                (tt.tm_year,tt.tm_mon,tt.tm_mday,
                tt.tm_hour,tt.tm_min,tt.tm_sec),
                fontsize=28,multialignment='center')
    #TN
    #ax=p.subplot(311,polar=True)
    #pyLTR.Graphics.PolarPlot.BasicPlotDict(longi,colatN,val1out,val1Opts,userAxes=ax)
    #TEC

    #ax=p.subplot(111)
    if (GOLD):
        print("DOING ORTHO")
        #dlon = (time.hour + time.minute/60.)/24.*2*n.pi
        #projection = ccrs.Orthographic(central_longitude=dlon,central_latitude=0)
        projection = ccrs.Geostationary(central_longitude = -47.5)
        #projection = ccrs.AzimuthalEquidistant(central_longitude=dlon,central_latitude=90.)
    else:
        projection = ccrs.PlateCarree(central_longitude=n.degrees(-dlon))
    ax = plt.axes(projection=projection)
    ax.add_feature(cartopy.feature.LAND, linewidth=0.5, edgecolor='white')
    ax.set_ylabel('Latitude (deg)')
    ax.set_xlabel('Longitude (deg)')
    #ax.set_xlim([-12,12])
    if do_delta:
        clrs=ax.pcolormesh(lonplot,lat*180./n.pi,DEN_alt[:,sortLon]/1e4,vmin=-10.,vmax=10.,cmap='seismic')
    else:
        print(n.amax(DEN_alt),n.amin(DEN_alt))
        #lims = [n.ceil(n.amin(DEN_alt) / 10) * 10, n.floor(n.amax(DEN_alt) / 10) * 10]
        #if lims[0] == lims[1]:
        #    lims[0] = lims[0] -5
        #    lims[1] = lims[1] +5
        ##lims = [n.amin(DEN_alt), n.amax(DEN_alt)]
        if (fnvar == 'ON2'):
            lims = [0,3]
            clrs=ax.pcolormesh(lonplot*360./24.,lat*180./n.pi,DEN_alt[:,sortLon],vmin=lims[0],vmax=lims[1],cmap='magma',transform=ccrs.PlateCarree(central_longitude=n.degrees(-dlon)))
        elif (fnvar == 'ON_2'):
            lims = [0.5,2]
            clrs=ax.pcolormesh(lonplot*360./24.,lat*180./n.pi,DEN_alt[:,sortLon],vmin=lims[0],vmax=lims[1],cmap='magma',transform=ccrs.PlateCarree(central_longitude=n.degrees(-dlon)))
        elif (fnvar == 'TN'):
            DEN_alt = DEN_alt * 1
            lims = [800,1200]
            clrs=ax.pcolormesh(lonplot*360./24.,lat*180./n.pi,DEN_alt[:,sortLon],vmin=lims[0],vmax=lims[1],cmap='inferno',transform=ccrs.PlateCarree(central_longitude=n.degrees(-dlon)))
        elif (fnvar == 'TEC'):
            DEN_alt = DEN_alt *1e-12
            lims = [10,75]
            clrs=ax.pcolormesh(lonplot*360./24.,lat*180./n.pi,DEN_alt[:,sortLon],vmin=lims[0],vmax=lims[1],cmap='viridis',transform=ccrs.PlateCarree(central_longitude=n.degrees(-dlon)))
        elif (fnvar == 'DEN'):
            DEN_alt = DEN_alt * 1e15
            lims = [0,25]
            clrs=ax.pcolormesh(lonplot*360./24.,lat*180./n.pi,DEN_alt[:,sortLon],vmin=lims[0],vmax=lims[1],cmap='viridis',transform=ccrs.PlateCarree(central_longitude=n.degrees(-dlon)))
        elif (fnvar == 'NMF2'):
            DEN_alt = DEN_alt * 1e-6
            lims = [0,4]
            clrs=ax.pcolormesh(lonplot*360./24.,lat*180./n.pi,DEN_alt[:,sortLon],vmin=lims[0],vmax=lims[1],cmap='viridis',transform=ccrs.PlateCarree(central_longitude=n.degrees(-dlon)))
        elif (fnvar == 'HMF2'):
            DEN_alt = DEN_alt * 1
            lims = [300,1000]
            clrs=ax.pcolormesh(lonplot*360./24.,lat*180./n.pi,DEN_alt[:,sortLon],vmin=lims[0],vmax=lims[1],cmap='magma')
        elif (fnvar == 'QJOULE_INTEG'):
            DEN_alt = DEN_alt * 1.
            lims = [1,1000]
            clrs=ax.pcolormesh(lonplot*360./24.,lat*180./n.pi,DEN_alt[:,sortLon],vmin=lims[0],vmax=lims[1],cmap='inferno',norm="log")
        elif (fnvar == 'QJOULE'):
            DEN_alt = DEN_alt * 1.
            lims = [1e3,1e6]
            clrs=ax.pcolormesh(lonplot*360./24.,lat*180./n.pi,DEN_alt[:,sortLon],vmin=lims[0],vmax=lims[1],cmap='inferno',norm="log")

        print("MAX: ",n.amax(DEN_alt))
    x0,x1 = ax.get_xlim()
    y0,y1 = ax.get_ylim()
    #ax.set_aspect((x1-x0)/(y1-y0))
    if (GOLD):
        ax.set_aspect('equal')
    else:
        ax.set_aspect('auto')
    box=ax.get_position()
    #ax_flux_cbar = plt.axes([box.x0*1.01 + box.width * 1.01, box.y0, 0.015, box.height])
    ax_flux_cbar = plt.axes([box.x0*1.15 + box.width * 1.01, box.y0, 0.015, box.height])
    flux_cbar=plt.colorbar(clrs,ax_flux_cbar)
    if do_delta:
        flux_cbar.ax.set_ylabel(r'$\Delta NE (1e4/cm^3$)')
    else:
        #flux_cbar.ax.set_ylabel('TN (K)')
        if (fnvar == 'ON2'):
            flux_cbar.ax.set_ylabel('O/N2 (ratio)')
        elif (fnvar == 'TN'):
            flux_cbar.ax.set_ylabel('Neutral Temperature (K)')
        elif (fnvar == 'TEC'):
            flux_cbar.ax.set_ylabel('TEC (TECU)')
        elif (fnvar == 'DEN'):
            flux_cbar.ax.set_ylabel(r'$DEN (10^{-15} g/cm^3$)')
        elif (fnvar == 'QJOULE_INTEG'):
            flux_cbar.ax.set_ylabel(r'$QJOULE_INTEG (10^{0} erg/cm2/s$)')
        elif (fnvar == 'QJOULE'):
            flux_cbar.ax.set_ylabel(r'$QJOULE (10^{0} erg/g/s$)')
        elif (fnvar == 'NMF2'):
            flux_cbar.ax.set_ylabel(r'$NMF2 (10^{6} 1/cm^{3}$)')
        elif (fnvar == 'HMF2'):
            flux_cbar.ax.set_ylabel(r'$HMF2 (km$)')

    #NE
    #ax=p.subplot(313,polar=True)
    #pyLTR.Graphics.PolarPlot.BasicPlotDict(longi,colatS,val3out,val1Opts,userAxes=ax)

    #ax=p.subplot(225,polar=True)
    #pyLTR.Graphics.PolarPlot.BasicPlotDict(longi,colat,val5out,val5Opts,userAxes=ax)
    #ax=p.subplot(226,polar=True)
    #pyLTR.Graphics.PolarPlot.BasicPlotDict(longi,colat,val6out,val6Opts,userAxes=ax)

    ax.coastlines(resolution = '110m',color='white')
    # Optionally, add land and ocean features for better visualization
    ax.add_feature(cfeature.LAND, zorder=0, edgecolor='white')
    ax.add_feature(cfeature.OCEAN, zorder=0, edgecolor='white')# Add gridlines and labels

    gl = ax.gridlines(draw_labels=True, linewidth=1, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    gl.bottom_labels = False
    #gl.xlabel_style = {'size': 24, 'color': 'black'}
    gl.ylabel_style = {'size': 24, 'color': 'black'}

    '''
    # Set xticks manually to include -180, -165, ..., 180 degrees
    xticks = n.arange(-180, 181, 60)
    ax.set_xticks(xticks, crs=projection)
    #gl.xformatter = plt.FuncFormatter(lambda x, pos: longitude_to_local_time(x))
    # Customize the longitude labels to show local time
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: longitude_to_local_time(x)))

    # Set yticks manually to include -90, -75, ..., 90 degrees
    yticks = n.arange(-90, 91, 30)
    ax.set_yticks(yticks, crs=projection)
    # Customize the latitude labels
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, pos: latitude_formatter(y)))
    '''
    if do_delta:
        savefigName = os.path.join(runPath,'figs',fnvar,'frame_'+fnout+'_'+'%01d'%ilev+'L_'+'%4d-%02d-%02d-%02d-%02d-%02d'%(tt.tm_year,tt.tm_mon,tt.tm_mday,tt.tm_hour,tt.tm_min,tt.tm_sec)+'.png')
    elif not const_alt:
        savefigName = os.path.join(runPath,'figs',fnvar,'frame_'+fnout+'_'+'%01d'%ilev+'L_'+'%4d-%02d-%02d-%02d-%02d-%02d'%(tt.tm_year,tt.tm_mon,tt.tm_mday,tt.tm_hour,tt.tm_min,tt.tm_sec)+'.png')
    else:
        savefigName = os.path.join(runPath,'figs',fnvar,'frame_'+fnout+'_'+'%03d'%proj_alt+'km_'+'%4d-%02d-%02d-%02d-%02d-%02d'%(tt.tm_year,tt.tm_mon,tt.tm_mday,tt.tm_hour,tt.tm_min,tt.tm_sec)+'.png')
    p.savefig(savefigName,dpi=100,bbox_inches='tight')
    p.close()

def PlotStuff2(i,time,nLon,nLat,nLev,longitudes,latitudes,hemisphere,lev,ilev,z1,DEN1,z2,DEN2,runPath,runTag,proj_alt,const_alt,do_delta):
    low_lat = 0. #equator
    # = n.zeros([nLat,nLon])
    lon = longitudes
    lat = latitudes
    col = n.pi/2 - latitudes
    colN = col[col<(n.pi*(90.-low_lat)/180.)]
    colS = col[col>(n.pi*(90.-low_lat)/180.)]
    dlon = (time.hour + time.minute/60.)/24.*2*n.pi
    dlon = 0
    #lon = lon + dlon + n.pi
    lon = n.append(lon,lon[0]+2.*n.pi)

    if (len(n.shape(DEN1)) == 2):
        print("2D: ",n.shape(DEN1))
        DEN_alt = (DEN2 - DEN1)/DEN1 * 100
    else:
        DEN_alt = n.zeros([nLat,nLon])
        DEN1_alt = n.zeros([nLat,nLon])
        if const_alt:
            for ilon in range(nLon):
                for ilat in range(nLat):
                    '''
                    for ialt in range(nLev):
                        if z1[ialt,ilat,ilon] >= proj_alt*100000.:
                            break
                    if (z1[ialt,ilat,ilon] < proj_alt*100000. or z1[ialt-1,ilat,ilon] > proj_alt*100000.):
                        print('bad altitude:',proj_alt*100000.,z1[ialt-1,ilat,ilon],z[i][ialt,ilat,ilon])
                        exit()
                    #unnormalize B
                    #if not(bx[i][ilat,ilon]**2 + by[i][ilat,ilon]**2 + bz[i][ilat,ilon]**2 == bmag[i][ilat,ilon]**2):
                    #    print 'bmag?:', bx[i][ilat,ilon],by[i][ilat,ilon],bz[i][ilat,ilon],bmag[i][ilat,ilon]
                    frac1 = (z1[ialt,ilat,ilon] - proj_alt*100000.)/n.mean([z1[ialt,ilat,ilon],z1[ialt-1,ilat,ilon]])
                    frac2 = 1 - frac1
                    if not(frac1 + frac2 == 1.):
                        print ('frac:', frac1, frac2)
                    DEN1_alt[ilat,ilon] = DEN1[ialt,ilat,ilon]* frac1 + DEN1[ialt-1,ilat,ilon] * frac2
                    '''
                    DEN1_alt[ilat,ilon] = n.interp(proj_alt*100000.,z1[:,ilat,ilon],DEN1[:,ilat,ilon])
        else:
            DEN1_alt = DEN1[ilev,:,:]

        if do_delta:
            DEN2_alt = n.zeros([nLat,nLon])
            if const_alt:
                for ilon in range(nLon):
                    for ilat in range(nLat):
                        '''
                        for ialt in range(nLev):
                            if z2[ialt,ilat,ilon] >= proj_alt*100000.:
                                break
                        if (z2[ialt,ilat,ilon] < proj_alt*100000. or z2[ialt-1,ilat,ilon] > proj_alt*100000.):
                            print('bad altitude:',proj_alt*100000.,z2[ialt-1,ilat,ilon],z[i][ialt,ilat,ilon])
                            exit()
                        #unnormalize B
                        #if not(bx[i][ilat,ilon]**2 + by[i][ilat,ilon]**2 + bz[i][ilat,ilon]**2 == bmag[i][ilat,ilon]**2):
                        #    print 'bmag?:', bx[i][ilat,ilon],by[i][ilat,ilon],bz[i][ilat,ilon],bmag[i][ilat,ilon]
                        frac1 = (z2[ialt,ilat,ilon] - proj_alt*100000.)/n.mean([z2[ialt,ilat,ilon],z2[ialt-1,ilat,ilon]])
                        frac2 = 1 - frac1
                        if not(frac1 + frac2 == 1.):
                            print ('frac:', frac1, frac2)
                        DEN2_alt[ilat,ilon] = DEN2[ialt,ilat,ilon]* frac1 + DEN2[ialt-1,ilat,ilon] * frac2
                        '''
                        DEN2_alt[ilat,ilon] = n.interp(proj_alt*100000.,z2[:,ilat,ilon],DEN2[:,ilat,ilon])
            else:
                DEN2_alt = DEN2[ilev,:,:]
            DEN_alt = DEN2_alt-DEN1_alt
        else:
            DEN_alt = DEN1_alt
    #DEN_n = DEN1_alt[col<(n.pi*(90.-low_lat)/180.)]
    #DEN_s = DEN1_alt[col>(n.pi*(90.-low_lat)/180.)]
    #vals1 = DEN_n*1e-5
    #vals2 = DEN_alt*1e-5
    #vals3 = DEN_s*1e-5
    #print(n.amax(vals1))

    #vals1 = vals1[colatitudes<(n.pi*(90.-low_lat)/180.)]
    #vals2 = vals2[colatitudes<(n.pi*(90.-low_lat)/180.)]
    #vals3 = vals3[colatitudes<(n.pi*(90.-low_lat)/180.)]
    #vals4 = vals4[colatitudes<(n.pi*(90.-low_lat)/180.)]
    #vals5 = vals5[colatitudes<(n.pi*(90.-low_lat)/180.)]
    #vals6 = vals6[colatitudes<(n.pi*(90.-low_lat)/180.)]

    #vals1 = n.append(vals1,vals1[:,:1],axis=1)
    #vals2 = n.append(vals2,vals2[:,:1],axis=1)
    #vals3 = n.append(vals3,vals3[:,:1],axis=1)

    DEN_alt = n.append(DEN_alt,DEN_alt[:,:1],axis=1)

    #longi = {'data':lon,'name':r'\phi','units':r'rad'}
    #lati = {'data':lat,'name':r'\theta','units':r'rad'}
    #colatN = {'data':colN,'name':r'\theta','units':r'rad'}
    #colatS = {'data':colS,'name':r'\theta','units':r'rad'}

    #val1out={'data':vals1,'name':r'NE','units':r'1e5/cm3'}

    #lonplot = lon *24/(2*n.pi)+12.
    #lonplot[lonplot>24] = lonplot[lonplot>24]-24
    #lonplot[lonplot>24] = lonplot[lonplot>24]-24

    lonplot = lon *24/(2*n.pi)#+12.
    lonplot[lonplot>12] = lonplot[lonplot>12]-24
    lonplot[lonplot>12] = lonplot[lonplot>12]-24
    sortLon = n.argsort(lonplot)
    lonplot = lonplot[sortLon]

    DEN_alt = DEN_alt[:,sortLon]
    DEN_alt = n.append(DEN_alt,DEN_alt[:,:1],axis=1)
    #val1Opts={'min':1.,'max':8,'colormap':'viridis','numContours':501} # NE

    tt=time.timetuple()
    print('%4d-%02d-%02d-%02d-%02d-%02d'%(tt.tm_year,tt.tm_mon,tt.tm_mday,tt.tm_hour,tt.tm_min,tt.tm_sec))
    #print('Sizes: ', n.shape(vals1),n.shape(lon),n.shape(col))
    p.clf()
    p.figure(figsize=(16,8))
    if const_alt:
        p.figtext(0.5,0.92,'TGCM '+runTag+' alt: '+str(proj_alt)+
           '\n%4d-%02d-%02d  %02d:%02d:%02d' %
           (tt.tm_year,tt.tm_mon,tt.tm_mday,
           tt.tm_hour,tt.tm_min,tt.tm_sec),
           fontsize=14,multialignment='center')
    else:
        if (len(n.shape(DEN1)) != 2):
            p.figtext(0.5,0.92,'TGCM '+runTag+' plvl: '+str(pressure_level)+
                '\n%4d-%02d-%02d  %02d:%02d:%02d' %
                (tt.tm_year,tt.tm_mon,tt.tm_mday,
                tt.tm_hour,tt.tm_min,tt.tm_sec),
                fontsize=14,multialignment='center')
        else:
            p.figtext(0.3,0.92,'TGCM '+runTag+
                '\n%4d-%02d-%02d  %02d:%02d:%02d' %
                (tt.tm_year,tt.tm_mon,tt.tm_mday,
                tt.tm_hour,tt.tm_min,tt.tm_sec),
                fontsize=28,multialignment='center')
    #TN
    #ax=p.subplot(311,polar=True)
    #pyLTR.Graphics.PolarPlot.BasicPlotDict(longi,colatN,val1out,val1Opts,userAxes=ax)
    #TEC

    #ax=p.subplot(111)
    if (GOLD):
        print("DOING ORTHO")
        #dlon = (time.hour + time.minute/60.)/24.*2*n.pi
        #projection = ccrs.Orthographic(central_longitude=dlon,central_latitude=0)
        projection = ccrs.Geostationary(central_longitude = -47.5)
        #projection = ccrs.AzimuthalEquidistant(central_longitude=dlon,central_latitude=90.)
    else:
        projection = ccrs.PlateCarree(central_longitude=n.degrees(-dlon))
    ax = plt.axes(projection=projection)
    ax.add_feature(cartopy.feature.LAND, linewidth=0.5, edgecolor='white')
    ax.set_ylabel('Latitude (deg)')
    ax.set_xlabel('Longitude (deg)')
    #ax.set_xlim([-12,12])
    if do_delta:
        clrs=ax.pcolormesh(lonplot,lat*180./n.pi,DEN_alt[:,sortLon]/1e4,vmin=-10.,vmax=10.,cmap='seismic')
    else:
        print(n.amax(DEN_alt),n.amin(DEN_alt))
        #lims = [n.ceil(n.amin(DEN_alt) / 10) * 10, n.floor(n.amax(DEN_alt) / 10) * 10]
        #if lims[0] == lims[1]:
        #    lims[0] = lims[0] -5
        #    lims[1] = lims[1] +5
        ##lims = [n.amin(DEN_alt), n.amax(DEN_alt)]
        if (fnvar == 'ON2'):
            lims = [0,3]
            clrs=ax.pcolormesh(lonplot*360./24.,lat*180./n.pi,DEN_alt[:,sortLon],vmin=lims[0],vmax=lims[1],cmap='magma',transform=ccrs.PlateCarree(central_longitude=n.degrees(-dlon)))
        elif (fnvar == 'ON_2'):
            lims = [-50,50]
            clrs=ax.pcolormesh(lonplot*360./24.,lat*180./n.pi,DEN_alt[:,sortLon],vmin=lims[0],vmax=lims[1],cmap='bwr',transform=ccrs.PlateCarree(central_longitude=n.degrees(-dlon)))
        elif (fnvar == 'TN'):
            DEN_alt = DEN_alt * 1
            lims = [800,1200]
            clrs=ax.pcolormesh(lonplot*360./24.,lat*180./n.pi,DEN_alt[:,sortLon],vmin=lims[0],vmax=lims[1],cmap='inferno',transform=ccrs.PlateCarree(central_longitude=n.degrees(-dlon)))
        elif (fnvar == 'TEC'):
            DEN_alt = DEN_alt *1e-12
            lims = [10,75]
            clrs=ax.pcolormesh(lonplot*360./24.,lat*180./n.pi,DEN_alt[:,sortLon],vmin=lims[0],vmax=lims[1],cmap='viridis',transform=ccrs.PlateCarree(central_longitude=n.degrees(-dlon)))
        elif (fnvar == 'DEN'):
            DEN_alt = DEN_alt * 1e15
            lims = [0,25]
            clrs=ax.pcolormesh(lonplot*360./24.,lat*180./n.pi,DEN_alt[:,sortLon],vmin=lims[0],vmax=lims[1],cmap='viridis',transform=ccrs.PlateCarree(central_longitude=n.degrees(-dlon)))
        elif (fnvar == 'NMF2'):
            DEN_alt = DEN_alt * 1e-6
            lims = [0,4]
            clrs=ax.pcolormesh(lonplot*360./24.,lat*180./n.pi,DEN_alt[:,sortLon],vmin=lims[0],vmax=lims[1],cmap='viridis',transform=ccrs.PlateCarree(central_longitude=n.degrees(-dlon)))
        elif (fnvar == 'HMF2'):
            DEN_alt = DEN_alt * 1
            lims = [300,1000]
            clrs=ax.pcolormesh(lonplot*360./24.,lat*180./n.pi,DEN_alt[:,sortLon],vmin=lims[0],vmax=lims[1],cmap='magma')
        elif (fnvar == 'QJOULE_INTEG'):
            DEN_alt = DEN_alt * 1.
            lims = [1,1000]
            clrs=ax.pcolormesh(lonplot*360./24.,lat*180./n.pi,DEN_alt[:,sortLon],vmin=lims[0],vmax=lims[1],cmap='inferno',norm="log")
        elif (fnvar == 'QJOULE'):
            DEN_alt = DEN_alt * 1.
            lims = [1e3,1e6]
            clrs=ax.pcolormesh(lonplot*360./24.,lat*180./n.pi,DEN_alt[:,sortLon],vmin=lims[0],vmax=lims[1],cmap='inferno',norm="log")

        print("MAX: ",n.amax(DEN_alt))
    x0,x1 = ax.get_xlim()
    y0,y1 = ax.get_ylim()
    #ax.set_aspect((x1-x0)/(y1-y0))
    if (GOLD):
        ax.set_aspect('equal')
    else:
        ax.set_aspect('auto')
    box=ax.get_position()
    #ax_flux_cbar = plt.axes([box.x0*1.01 + box.width * 1.01, box.y0, 0.015, box.height])
    ax_flux_cbar = plt.axes([box.x0*1.15 + box.width * 1.01, box.y0, 0.015, box.height])
    flux_cbar=plt.colorbar(clrs,ax_flux_cbar)
    if do_delta:
        flux_cbar.ax.set_ylabel(r'$\Delta NE (1e4/cm^3$)')
    else:
        #flux_cbar.ax.set_ylabel('TN (K)')
        if (fnvar == 'ON2'):
            flux_cbar.ax.set_ylabel('O/N2 (ratio)')
        elif (fnvar == 'TN'):
            flux_cbar.ax.set_ylabel('Neutral Temperature (K)')
        elif (fnvar == 'TEC'):
            flux_cbar.ax.set_ylabel('TEC (TECU)')
        elif (fnvar == 'DEN'):
            flux_cbar.ax.set_ylabel(r'$DEN (10^{-15} g/cm^3$)')
        elif (fnvar == 'QJOULE_INTEG'):
            flux_cbar.ax.set_ylabel(r'$QJOULE_INTEG (10^{0} erg/cm2/s$)')
        elif (fnvar == 'QJOULE'):
            flux_cbar.ax.set_ylabel(r'$QJOULE (10^{0} erg/g/s$)')
        elif (fnvar == 'NMF2'):
            flux_cbar.ax.set_ylabel(r'$NMF2 (10^{6} 1/cm^{3}$)')
        elif (fnvar == 'HMF2'):
            flux_cbar.ax.set_ylabel(r'$HMF2 (km$)')

    #NE
    #ax=p.subplot(313,polar=True)
    #pyLTR.Graphics.PolarPlot.BasicPlotDict(longi,colatS,val3out,val1Opts,userAxes=ax)

    #ax=p.subplot(225,polar=True)
    #pyLTR.Graphics.PolarPlot.BasicPlotDict(longi,colat,val5out,val5Opts,userAxes=ax)
    #ax=p.subplot(226,polar=True)
    #pyLTR.Graphics.PolarPlot.BasicPlotDict(longi,colat,val6out,val6Opts,userAxes=ax)

    ax.coastlines(resolution = '110m',color='white')
    # Optionally, add land and ocean features for better visualization
    ax.add_feature(cfeature.LAND, zorder=0, edgecolor='white')
    ax.add_feature(cfeature.OCEAN, zorder=0, edgecolor='white')# Add gridlines and labels

    gl = ax.gridlines(draw_labels=True, linewidth=1, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    gl.bottom_labels = False
    #gl.xlabel_style = {'size': 24, 'color': 'black'}
    gl.ylabel_style = {'size': 24, 'color': 'black'}

    '''
    # Set xticks manually to include -180, -165, ..., 180 degrees
    xticks = n.arange(-180, 181, 60)
    ax.set_xticks(xticks, crs=projection)
    #gl.xformatter = plt.FuncFormatter(lambda x, pos: longitude_to_local_time(x))
    # Customize the longitude labels to show local time
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: longitude_to_local_time(x)))

    # Set yticks manually to include -90, -75, ..., 90 degrees
    yticks = n.arange(-90, 91, 30)
    ax.set_yticks(yticks, crs=projection)
    # Customize the latitude labels
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, pos: latitude_formatter(y)))
    '''
    if do_delta:
        savefigName = os.path.join(runPath,'figs',fnvar,'frame_'+fnout+'_'+'%01d'%ilev+'L_'+'%4d-%02d-%02d-%02d-%02d-%02d'%(tt.tm_year,tt.tm_mon,tt.tm_mday,tt.tm_hour,tt.tm_min,tt.tm_sec)+'.png')
    elif not const_alt:
        savefigName = os.path.join(runPath,'figs',fnvar,'frame_'+fnout+'_'+'%01d'%ilev+'L_'+'%4d-%02d-%02d-%02d-%02d-%02d'%(tt.tm_year,tt.tm_mon,tt.tm_mday,tt.tm_hour,tt.tm_min,tt.tm_sec)+'.png')
    else:
        savefigName = os.path.join(runPath,'figs',fnvar,'frame_'+fnout+'_'+'%03d'%proj_alt+'km_'+'%4d-%02d-%02d-%02d-%02d-%02d'%(tt.tm_year,tt.tm_mon,tt.tm_mday,tt.tm_hour,tt.tm_min,tt.tm_sec)+'.png')
    p.savefig(savefigName,dpi=100,bbox_inches='tight')
    p.close()

def PlotPolar(i,time,nLon,nLat,nLev,longitudes,latitudes,hemisphere,lev,ilev,z1,VAR1,runPath,runTag,proj_alt,const_alt,do_delta,istart):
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

    #if (len(n.shape(VAR1)) == 2):
    #    VAR_plot = VAR1*1e-12

    print("Var Max/min1:",n.max(VAR1),n.min(VAR1))

    VAR_plot = n.zeros([nLat,nLon])
    if const_alt:
        for ilon in range(nLon):
            for ilat in range(nLat):
                '''
                for ialt in range(nLev):
                    if z1[ialt,ilat,ilon] >= proj_alt*100000.:
                        break
                if (z1[ialt,ilat,ilon] < proj_alt*100000. or z1[ialt-1,ilat,ilon] > proj_alt*100000.):
                    print('bad altitude:',proj_alt*100000.,z1[ialt-1,ilat,ilon],z[i][ialt,ilat,ilon])
                    exit()
                #unnormalize B
                #if not(bx[i][ilat,ilon]**2 + by[i][ilat,ilon]**2 + bz[i][ilat,ilon]**2 == bmag[i][ilat,ilon]**2):
                #    print 'bmag?:', bx[i][ilat,ilon],by[i][ilat,ilon],bz[i][ilat,ilon],bmag[i][ilat,ilon]
                frac1 = (z1[ialt,ilat,ilon] - proj_alt*100000.)/n.mean([z1[ialt,ilat,ilon],z1[ialt-1,ilat,ilon]])
                frac2 = 1 - frac1
                if not(frac1 + frac2 == 1.):
                    print ('frac:', frac1, frac2)
                DEN1_alt[ilat,ilon] = DEN1[ialt,ilat,ilon]* frac1 + DEN1[ialt-1,ilat,ilon] * frac2
                '''
                VAR_plot[ilat,ilon] = n.interp(proj_alt*100000.,z1[:,ilat,ilon],VAR1[:,ilat,ilon])
    else:
        VAR_plot = VAR1[ilev,:,:]

    VAR_plot = VAR_plot * 1e15
    print("Var Max/min2:",n.max(VAR_plot),n.min(VAR_plot))

    valsN = VAR_plot[col<(n.pi*(90.-low_lat)/180.)]
    valsS = VAR_plot[col>(n.pi*(90.+low_lat)/180.)]
    valsN = n.append(valsN,valsN[:,:1],axis=1)
    valsS = n.append(valsS,valsS[:,:1],axis=1)

    print("VarMax: ",n.max(VAR_plot))

    #lower = n.min(VAR_plot)
    #upper = n.max(VAR_plot)
    lower = 0
    upper = 1.5

    #lower = 0.0
    #upper = 1.0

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

    tt=time.timetuple()
    print('%4d-%02d-%02d-%02d-%02d-%02d' % (tt.tm_year, tt.tm_mon, tt.tm_mday, tt.tm_hour, tt.tm_min, tt.tm_sec))

    #print('Sizes: ', n.shape(vals1),n.shape(lon),n.shape(col))
    '''
    p.figure(figsize=(8,6))
    p.suptitle('%4d-%02d-%02d  %02d:%02d:%02d' %
           (tt.tm_year,tt.tm_mon,tt.tm_mday,
           tt.tm_hour,tt.tm_min,tt.tm_sec),
           fontsize=14,ha='center',va='top')

    ax=p.subplot(121,polar=True)
    pp=ax.pcolormesh(lon+tOff,colN,valsN,cmap='viridis',shading='auto',vmin=lower,vmax=upper)#,norm="log")#,vmin=lower,vmax=upper)
    ax.set_title('NORTH')
    #ax.set_xscale('log')
    #ax.text(90,1.6,runTag[0])
    #ax.set_title(runTag[0])
    #cb=plt.colorbar(pp,ax=ax,pad=0.1,shrink=0.5,orientation="horizontal")
    #cb.set_label('Pedersen Conductance North [S]')
    cb=plt.colorbar(pp,ax=ax,pad=0.1,shrink=1.0,orientation="vertical")
    #cb.set_label('TEC [TECU]')
    cb.set_label('Neutral Density []')
    plt.thetagrids((0.,90.,180.,270.),hour_labels)
    plt.rgrids(circles,lbls,fontsize=8,color='silver')
    ax.grid(True,linewidth=1)

    ax=p.subplot(122,polar=True)
    pp=ax.pcolormesh(lon+tOff,colS,valsS,cmap='viridis',shading='auto',vmin=lower,vmax=upper)#,norm="log")#,vmin=lower,vmax=upper)
    ax.set_title('SOUTH')
    #ax.set_xscale('log')
    #ax.text(90,1.6,runTag[0])
    #ax.set_title(runTag[0])
    cb=plt.colorbar(pp,ax=ax,pad=0.1,shrink=1.0,orientation="vertical")
    #cb.set_label('TEC [TECU]')
    cb.set_label('Neutral Density []')
    plt.thetagrids((0.,90.,180.,270.),hour_labels)
    plt.rgrids(circles,lbls,fontsize=8,color='silver')
    ax.grid(True,linewidth=1)
    '''

    fig = plt.figure(figsize=(14, 10))
    fig.suptitle('%4d-%02d-%02d  %02d:%02d:%02d' %
           (tt.tm_year,tt.tm_mon,tt.tm_mday,
           tt.tm_hour,tt.tm_min,tt.tm_sec),
           fontsize=28,ha='center',va='top')
    gs = gridspec.GridSpec(2, 2, height_ratios=[20, 1])  # 2 rows, 2 columns

    # Left: NORTH
    ax_north = fig.add_subplot(gs[0, 0], polar=True)
    pp_north = ax_north.pcolormesh(lon + tOff, colN, valsN, cmap='viridis', shading='auto', vmin=lower, vmax=upper)
    ax_north.set_title('NORTH', fontsize=20, pad=40)
    plt.sca(ax_north)
    plt.thetagrids((0., 90., 180., 270.), hour_labels)
    circle_list = [60,30]
    lbls = [str(elem)+u'\xb0' for elem in circle_list]
    plt.rgrids(circles, lbls, fontsize=14, color='silver')
    ax_north.grid(True, linewidth=1)

    # Right: SOUTH
    ax_south = fig.add_subplot(gs[0, 1], polar=True)
    pp_south = ax_south.pcolormesh(lon + tOff, colS, valsS, cmap='viridis', shading='auto', vmin=lower, vmax=upper)
    ax_south.set_title('SOUTH', fontsize=20, pad=40)
    plt.sca(ax_south)
    plt.thetagrids((0., 90., 180., 270.), hour_labels)
    circle_list = [-60,-30]
    lbls = [str(elem)+u'\xb0' for elem in circle_list]
    plt.rgrids(circles, lbls, fontsize=14, color='silver')
    ax_south.grid(True, linewidth=1)

    # Shared colorbar below both plots
    cbar_ax = fig.add_subplot(gs[1, :])
    cbar = fig.colorbar(pp_north, cax=cbar_ax, orientation='horizontal')

    # Set label with fontsize and labelpad
    cbar.set_label(f'Neutral Density @ {proj_alt} km [1e-15 g/cm3]', fontsize=12, labelpad=10)

    # Set tick label size
    cbar.ax.tick_params(labelsize=10)

    # Optionally, format tick labels to avoid long numbers
    cbar.ax.xaxis.set_major_formatter('{:.2f}'.format)

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    # 10:30 LTDN in degrees and radians
    lt_deg = 10.5 * 15  # 157.5°
    lt_rad = n.deg2rad(lt_deg)
    lt_rad_opposite = (lt_rad + n.pi) % (2 * n.pi)

    # For a full radius line (from center to edge)
    r_max = n.max(colN)  # or whatever your max radius is
    # Plot on NORTH polar plot
    #ax_north.plot([lt_rad, lt_rad], [0, r_max], color='red', linewidth=2, label='10:30 LTDN')
    #ax_north.plot([lt_rad_opposite, lt_rad_opposite], [0, r_max], color='red', linewidth=2)


    # Plot on SOUTH polar plot
    #ax_south.plot([lt_rad, lt_rad], [0, r_max], color='red', linewidth=2, label='10:30 LTDN')
    #ax_south.plot([lt_rad_opposite, lt_rad_opposite], [0, r_max], color='red', linewidth=2)

    # 1 64870U 25154B   25344.19411285  .00003159  00000-0  31124-3 0  9993
    #2 64870  97.6958  47.2727 0006102 153.2221 206.9314 14.92734832 20791
    tle_lines = [
        "1 64870U 25154B   25344.19411285  .00003159  00000-0  31124-3 0  9993",
        "2 64870  97.6958  47.2727 0006102 153.2221 206.9314 14.92734832 20791"
    ]
    ts = load.timescale()
    sat = EarthSatellite(tle_lines[0], tle_lines[1], "TRACERS", ts)

    # Convert your time to UTC components for Skyfield
    t = ts.utc(tt.tm_year, tt.tm_mon, tt.tm_mday, tt.tm_hour, tt.tm_min, tt.tm_sec)
    geocentric = sat.at(t)
    subpoint = wgs84.subpoint(geocentric)
    lat = subpoint.latitude.degrees
    lon = subpoint.longitude.degrees
    alt = subpoint.elevation.km

    print(f"TRACERS Subpoint - Lat: {lat:.2f}°, Lon: {lon:.2f}°, Alt: {alt:.2f} km")

    # Convert to polar plot coordinates
    lon_rad = n.deg2rad(lon)
    lon_rad = lon_rad + dlon + n.pi
        
    # After calculating lat, lon, etc.
    if lat >= 0:
        # Plot in the north polar figure
        ax = ax_north  # or whatever your north axis variable is
        colat_rad = n.deg2rad(90 - lat)
    else:
        # Plot in the south polar figure
        ax = ax_south  # or whatever your south axis variable is
        colat_rad = n.deg2rad(90 + lat)
        print("SOUTH SAT LAT:", colat_rad)

    # Now plot using ax
    ax.plot(lon_rad, colat_rad, marker='*', color='red', label='TRACERS',markersize=10)

    savefigName = os.path.join(runPath,'figs',hemisphere,f'frame_{fnout}_{(i+istart):04d}.png') ##'%4d-%02d-%02d-%02d-%02d-%02d'%(tt.tm_year,tt.tm_mon,tt.tm_mday,tt.tm_hour,tt.tm_min,tt.tm_sec)+'.png')
    p.savefig(savefigName,dpi=600,bbox_inches='tight')
    #p.savefig(savefigName+'.eps',format='eps',dpi=600,bbox_inches='tight')
    p.close(fig)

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

#args = ((i,time,nLon,nLat,nLev,longitudes[i],latitudes[i],hemisphere,lev,ilev,z[i],VAR[i],z[i+1],VAR[i+1],runPath,runTag,proj_alt,const_alt,do_delta) for i,time in enumerate(timeRange[index0:index1-1]))
#args = ((i,time,nLon,nLat,nLev,longitudes[i],latitudes[i],hemisphere,lev,ilev,z[i],TEC[i],z[i+1],TEC[i+1],runPath,runTag,proj_alt,const_alt,do_delta) for i,time in enumerate(timeRange[index0:index1-1]))

#args = ((i,time,nLon,nLat,nLev,longitudes[i],latitudes[i],hemisphere,lev,ilev,z[i],VAR[i],z[i+index00],VAR[i+index00],runPath,runTag,proj_alt,const_alt,do_delta) for i,time in enumerate(timeRange[index0+index00:index1-1]))

#for i,time in enumerate(timeRange[index0:index1]):
# Convert args generator to a list for length calculation
if polar:
    args = [
        (
        i,time,nLon,nLat,nLev,longitudes,latitudes,hemisphere,lev,ilev,z[i],VAR[i],runPath,runTag,proj_alt,const_alt,do_delta,istart
        )
        for i, time in enumerate(timeRange[index0:index1])
    ]
else:
    args = [
        (
            i, time, nLon, nLat, nLev, longitudes[i], latitudes[i], hemisphere, lev, ilev, z[i], VAR[i], z[i+1], VAR[i+1],
            runPath, runTag, proj_alt, const_alt, do_delta
        )
        for i, time in enumerate(timeRange[index0:index1-1])
    ]

print('This system has ',cpu_count(logical= False),' cpus.')
ncpus = min(int(ncpus),cpu_count(logical=False)*2)
print('We will use ',ncpus,' cpus for parallelization')

# Create the plots in a memory buffer.
mpl.use('Agg')

# Set global plot font options.
mpl.rc('mathtext', fontset='stixsans', default='regular')
mpl.rc('font', size=24)

if not(SOUTH):
    with Pool(processes=ncpus) as pl:
        #list(tqdm(pl.starmap(PlotStuff2, args), total=len(args), desc="Generating images"))
        pl.starmap(PlotPolar,args)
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
