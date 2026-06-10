from netCDF4 import Dataset
import pylab as p
import numpy as n
import datetime
import glob
import os
import re
from multiprocessing import Pool
from psutil import cpu_count
import matplotlib.pyplot as plt

'''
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

runPath = '/glade/scratch/phamkh/temp/tiegcm_Aug05/'
runName = 'tiegcm2.0_res1.25'
runTag = 'Aug2005_T'

runPath = ['/glade/p/hao/msphere/phamkh/Aug05_gtr_rcmono/',
            '/glade/u/home/phamkh/hao/Aug05_gtrO/']
runName = ['test',
            'Aug05_gtrO']
runTag  = ['Aug2005_gtr_rcmono',
            'Aug05_gtrO']
runOut = 'Aug2005'

runPath = ['/glade/p/hao/msphere/phamkh/Aug05_gtrO/',
            '/glade/p/hao/msphere/phamkh/tgcm_Aug05_run_weimer/']
runName = ['Aug05_gtrO_vk1_gtr',
            'tgcm_Aug05_run_weimer']
runTag  = ['MAGE',
            'WEIMER']
runOut = 'Aug2005'
'''
runPath = ['/glade/u/home/phamkh/scratch_de/tgcm_Aug05_OneWay_4th_h1.25_m0.5_v0.25/',
            '/glade/u/home/phamkh/scratch_de/tgcm_Aug05_OneWay_6th_h1.25_m2_v0.25/']
runName = ['tgcm_Aug05_OneWay_4th_h1.25_m0.5_v0.25',
            'tgcm_Aug05_OneWay_6th_h1.25_m2_v0.25']
runTag  = ['h1.25_m0.5_v0.25_o4',
            'h1.25_m2_v0.25_o6']
runOut = 'Aug2005'


nrun = len(runPath)
print(nrun)

QJOULE_INTEG = True
t0 = '2005-08-24-08-00-00'
#t1 = '2005-08-24-07-01-00'
t1 =  '2005-08-25-00-00-00'
#t0 = '2005-08-24-12-00-00'
#t1 = '2005-08-24-13-00-00'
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
const_alt = False
ncpus = 1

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


fileList1 = glob.glob(os.path.join(runPath[0],runName[0]) + '*_sech_*nc')
fileList1.sort()
fileList1 = fileList1[0:]
print('RunPath1: ',runPath[0],' runName: ',runName[0],' fileList: ',len(fileList1))

fileList2 = glob.glob(os.path.join(runPath[1],runName[1]) + '*_sech_*nc')
fileList2.sort()
fileList2 = fileList2[0:]
print('RunPath2: ',runPath[1],' runName: ',runName[1],' fileList: ',len(fileList2))

# we probably don't need this section
#regex = (r'^([\S\-]+)' + r'_sech_tie_\d{4}\-\d{2}\-\d{2}T\d{2}')
#r = re.match(regex,os.path.basename(fileList[0]))
#if (len(r.groups()) < 1) or (r.groups()[0] != runName):
#    raise(Exception, 'Could not determine run name. Are you looking at the correct directory?')
##

progbar = False

timeRange1 = []
longitudes1 = []
colatitudes1 = []
ped1 = []
hal1 = []
p01 = []
grav1 = []

timeRange2 = []
longitudes2 = []
colatitudes2 = []
ped2 = []
hal2 = []

ilev1=0
ilev2=0
a1 = -2
proj_alt = 400. #km
pressure_level = 10
'''
for f in fileList1:
    print( 'Reading file: ',f)
    dataset = Dataset(f)
    years1 = dataset.variables['year'][:]
    times1 = dataset.variables['mtime'][:]
    lev1 = dataset.variables['lev'][:]
    nLev1 = len(lev1)
    for i in range(len(years1)):
        d = datetime.datetime(years1[i],1,1)
        d += datetime.timedelta( float(times1[i][0] - 1.), #month & day of year
                                 float(times1[i][1]*60.0*60.0) + # hour of day
                                 float(times1[i][2]*60.0) # minute of day
                                 )
        timeRange1.append( d )
        if (d >= t0):
            print('time: ',t0,t1,d)
            if t1:
                if d>t1:
                    break
            print( str(d))
            for k in range(len(lev1)):
                #print(lev[k],pressure_level)
                if lev1[k] >= pressure_level:
                    ilev1 = k
                    break
            l1 = dataset.variables['lon'][:]
            l1 = l1*n.pi/180. # convert to radians
            t = dataset.variables['lat'][:]
            t = t *n.pi/180. #convert to radians
            t = n.pi/2 - t #colatitude
            longitudes1.append( l1 )
            colatitudes1.append( t )
            nLon1 = len(l1)
            nLat1 = len(t)

            ped0 = dataset.variables['gzigm1'][i,:,:]
            if QJOULE_INTEG:
                try:
                    jh = dataset.variables['QJOULE_INTEG'][i,:,:]
                    JH1.append(jh)
                except:
                    QJOULE_INTEG = False
                    qj0 = dataset.variables['QJI_TN'][i,:,:,:]
                    qj1.append(qj0)
                    p00 = dataset.variables['p0'][:]
                    p01.append(p00)
                    grav0 = dataset.variables['grav'][:]
                    grav1.append(grav0)
            else:
                qj0 = dataset.variables['QJI_TN'][i,:,:,:]
                qj1.append(qj0)
                p00 = dataset.variables['p0'][:]
                p01.append(p00)
                grav0 = dataset.variables['grav'][:]
                grav1.append(grav0)

for f in fileList2:
    QJOULE_INTEG = False
    print( 'Reading file: ',f)
    dataset = Dataset(f)
    years2 = dataset.variables['year'][:]
    times2 = dataset.variables['mtime'][:]
    lev2 = dataset.variables['lev'][:]
    nLev2 = len(lev2)
    for i in range(len(years2)):
        d = datetime.datetime(years2[i],1,1)
        d += datetime.timedelta( float(times2[i][0] - 1.), #month & day of year
                                 float(times2[i][1]*60.0*60.0) + # hour of day
                                 float(times2[i][2]*60.0) # minute of day
                                 )
        timeRange2.append( d )
        if (d >= t0):
            print('time: ',t0,t1,d)
            if t1:
                if d>t1:
                    break
            print( str(d))
            for k in range(len(lev2)):
                #print(lev[k],pressure_level)
                if lev2[k] >= pressure_level:
                    ilev2 = k
                    break
            l2 = dataset.variables['lon'][:]
            l2 = l2*n.pi/180. # convert to radians
            t = dataset.variables['lat'][:]
            t = t *n.pi/180. #convert to radians
            t = n.pi/2 - t #colatitude
            longitudes2.append( l2 )
            colatitudes2.append( t )
            #data0 = dataset.variables['Z'][i,:,:,:]
            #z.append( data0 )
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
            nLon2 = len(l2)
            nLat2 = len(t)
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
            #ne0 = dataset.variables['NE'][i,ilev,:,:]
            #NE.append(ne0)
            #tec = dataset.variables['TEC'][i,:,:]
            #TEC.append(tec)            
            if QJOULE_INTEG:
                try:
                    jh = dataset.variables['QJOULE_INTEG'][i,:,:]
                    JH2.append(jh)
                except:
                    QJOULE_INTEG = False
                    qj0 = dataset.variables['QJI_TN'][i,:,:,:]
                    q2j.append(qj0)
                    p00 = dataset.variables['p0'][:]
                    p02.append(p00)
                    grav0 = dataset.variables['grav'][:]
                    grav2.append(grav0)
            else:
                qj0 = dataset.variables['QJI_TN'][i,:,:,:]
                qj2.append(qj0)
                p00 = dataset.variables['p0'][:]
                p02.append(p00)
                grav0 = dataset.variables['grav'][:]
                grav2.append(grav0)
'''
for f in fileList1:
    print( 'Reading file: ',f)
    dataset = Dataset(f)
    years1 = dataset.variables['year'][:]
    times1 = dataset.variables['mtime'][:]
    lev1 = dataset.variables['lev'][:]
    nLev1 = len(lev1)
    ped0 = dataset.variables['gzigm1'][:,:,:]
    hal0 = dataset.variables['gzigm2'][:,:,:]

    for i in range(len(years1)):
        d = datetime.datetime(years1[i],1,1)
        d += datetime.timedelta( float(times1[i][0] - 1.), #month & day of year
                                 float(times1[i][1]*60.0*60.0) + # hour of day
                                 float(times1[i][2]*60.0) # minute of day
                                 )
        timeRange1.append( d )
        if (d >= t0):
            print('time: ',t0,t1,d)
            if t1:
                if d>t1:
                    break
            print( str(d))
            for k in range(len(lev1)):
                #print(lev[k],pressure_level)
                if lev1[k] >= pressure_level:
                    ilev1 = k
                    break
            l1 = dataset.variables['lon'][:]
            l1 = l1*n.pi/180. # convert to radians
            t = dataset.variables['lat'][:]
            t = t *n.pi/180. #convert to radians
            t = n.pi/2 - t #colatitude
            longitudes1.append( l1 )
            colatitudes1.append( t )
            nLon1 = len(l1)
            nLat1 = len(t)

        ped1.append(ped0[i,:,:])
        hal1.append(hal0[i,:,:])

for f in fileList2:
    print( 'Reading file: ',f)
    dataset = Dataset(f)
    years2 = dataset.variables['year'][:]
    times2 = dataset.variables['mtime'][:]
    lev2 = dataset.variables['lev'][:]
    nLev2 = len(lev2)
    ped0 = dataset.variables['gzigm1'][:,:,:]
    hal0 = dataset.variables['gzigm2'][:,:,:]
    for i in range(len(years2)):
        d = datetime.datetime(years2[i],1,1)
        d += datetime.timedelta( float(times2[i][0] - 1.), #month & day of year
                                 float(times2[i][1]*60.0*60.0) + # hour of day
                                 float(times2[i][2]*60.0) # minute of day
                                 )
        timeRange2.append( d )
        if (d >= t0):
            print('time: ',t0,t1,d)
            if t1:
                if d>t1:
                    break
            print( str(d))
            for k in range(len(lev2)):
                #print(lev[k],pressure_level)
                if lev2[k] >= pressure_level:
                    ilev2 = k
                    break
            l2 = dataset.variables['lon'][:]
            l2 = l2*n.pi/180. # convert to radians
            t = dataset.variables['lat'][:]
            t = t *n.pi/180. #convert to radians
            t = n.pi/2 - t #colatitude
            longitudes2.append( l2 )
            colatitudes2.append( t )
            nLon2 = len(l2)
            nLat2 = len(t)
        ped2.append(ped0[i,:,:])
        hal2.append(hal0[i,:,:])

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


                
index0_1 = 0
if t0:
    for i,t in enumerate(timeRange1):
        if t0 >= t:
            index0_1 = i
            #print(t)

index1_1 = len(timeRange1)+1
if t1:
    for i,t in enumerate(timeRange1):
        if t1 >= t:
            index1_1 = i

index0_2 = 0
if t0:
    for i,t in enumerate(timeRange2):
        if t0 >= t:
            index0_2 = i
            #print(t)

index1_2 = len(timeRange2)+1
if t1:
    for i,t in enumerate(timeRange2):
        if t1 >= t:
            index1_2 = i
            
print( 'Extracting TGCM for time series over %d time steps for run1.' % (index1_1-index0_1) )
print( 'Extracting TGCM for time series over %d time steps for run2.' % (index1_2-index0_2) )

# Output a status bar displaying how far along the computation is.
#if progbar:
#   progress = pyLTR.StatusBar(0, index1-index0)
#   progress.start()

nmfOpts={'min':0.,'max':1e6,'colormap':'inferno','numContours':501}
hmfOpts={'min':-100.,'max':100.,'colormap':'seismic','numContours':501}
fofOpts ={'min':0.5,'max':1.5,'colormap':'viridis','numContours':501}
val1Opts={'min':0.,'max':20,'colormap':'viridis','numContours':501} #Z
val2Opts={'min':-10.,'max':10,'colormap':'bwr','numContours':501} #TN
val3Opts={'min':0.,'max':0.1,'colormap':'viridis','numContours':501} #JH
val4Opts={'min':0.,'max':1.,'colormap':'viridis','numContours':501} #O_1
val5Opts={'min':-10.,'max':10,'colormap':'bwr','numContours':501} #O_2 ## TEC
val6Opts={'min':0.,'max':5,'colormap':'viridis','numContours':501} #NMF2 ## NE

hemisphere = 'north'
if SOUTH:
    hemisphere = 'south'
dirname = os.path.join(runPath[0],'figs',hemisphere)
if not os.path.exists(dirname):
    os.makedirs( dirname )
'''
def JH_INTEG(i,time,qj,p0,grav,lev,nLev,nLat,nLon):
    tt=time.timetuple()
    print(i, '%4d-%02d-%02d-%02d-%02d-%02d'%(tt.tm_year,tt.tm_mon,tt.tm_mday,tt.tm_hour,tt.tm_min,tt.tm_sec))
    qj1 = qj*0.0001 #ergs/g/s to W/kg 10^(-7)*10^3
    p01 = p0*100. #convert millibars to Pa, #1 millibar = 100 Pa
    grav1 = grav *0.01 #cm/s^2 to m/s^2
    dlev = lev[4]-lev[3] #should be constant
    qji_integ = n.zeros([nLat,nLon])
    for iA in range(nLev):
        for ilon in range(nLon):
            for ilat in range(nLat):
                if qj[iA,ilat,ilon] > 1e30:
                    continue
                qji_integ[ilat,ilon] = qji_integ[ilat,ilon] + p01/grav1*n.exp(lev[iA]*-1.)*qj1[iA,ilat,ilon]*dlev
    return qji_integ*1000.  # W/m^2 to erg/cm^2/s

#ncpus = 30
print('Integrate Joule Run1')
if n.shape(JH1)[0] == 0:
    args = ((i,time,qj1[i],p01[i],grav1[i],lev1,nLev1,nLat1,nLon1) for i,time in enumerate(timeRange1[index0_1:index1_1]))
    with Pool(processes=ncpus) as pl:
        JH1 = pl.starmap(JH_INTEG,args)

print('Integrate Joule Run2')
if n.shape(JH2)[0] == 0:
    args = ((i,time,qj2[i],p02[i],grav2[i],lev2,nLev2,nLat2,nLon2) for i,time in enumerate(timeRange2[index0_2:index1_2]))
    with Pool(processes=ncpus) as pl:
        JH2 = pl.starmap(JH_INTEG,args)
'''
def PlotStuff(i,hemisphere,time1,nLon1,nLat1,nLev1,longitudes1,colatitudes1,lev1,ilev1,ped1,hal1,time2,nLon2,nLat2,nLev2,longitudes2,colatitudes2,lev2,ilev2,ped2,hal2,val1Opts,runPath,runTag,const_alt):
    print("DO NORTH",i)
    if time1==time2:
        time = time1
    else:
        print("Time mismatch! ",time1,time2)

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
    
    lon2 = longitudes2
    col2 = colatitudes2
    col2N = col2[col2<(n.pi*(90.-low_lat)/180.)]
    col2S = col2[col2>(n.pi*(90.+low_lat)/180.)]
    col2S = n.pi - col2S
    dlon = (time.hour + time.minute/60.)/24.*2*n.pi
    lon2 = lon2 + dlon
    lon2 = n.append(lon2,lon2[0]+2.*n.pi)
    
    vals1 = ped1
    vals2 = ped2
    
    vals1N = vals1[colatitudes1<(n.pi*(90.-low_lat)/180.)]
    vals2N = vals2[colatitudes2<(n.pi*(90.-low_lat)/180.)]
    vals1S = vals1[colatitudes1>(n.pi*(90.+low_lat)/180.)]
    vals2S = vals2[colatitudes2>(n.pi*(90.+low_lat)/180.)]

    vals1N = n.append(vals1N,vals1N[:,:1],axis=1)
    vals2N = n.append(vals2N,vals2N[:,:1],axis=1)
    vals1S = n.append(vals1S,vals1S[:,:1],axis=1)
    vals2S = n.append(vals2S,vals2S[:,:1],axis=1)

    lower = 0
    upper = n.min([n.max(vals1),n.max(vals2)])
    upper = 20

    hour_labels = ['06','12','18','00']
    circle_list = [10,20,30,40]
    # convert to string and add degree symbol
    lbls = [str(elem)+u'\xb0' for elem in circle_list] 
    hour_labels = ['06','12','18','00']
    LW = 1.0
    latlblclr = 'black'
    circles = n.sin(n.array(circle_list)*n.pi/180.)
    tOff = n.pi/2.

    tt=time.timetuple()
    print('%4d-%02d-%02d-%02d-%02d-%02d'%(tt.tm_year,tt.tm_mon,tt.tm_mday,tt.tm_hour,tt.tm_min,tt.tm_sec))
    #print('Sizes: ', n.shape(vals1),n.shape(lon),n.shape(col))
    p.figure(figsize=(12,6))
    p.suptitle('%4d-%02d-%02d  %02d:%02d:%02d' %
           (tt.tm_year,tt.tm_mon,tt.tm_mday,
           tt.tm_hour,tt.tm_min,tt.tm_sec),
           fontsize=14,ha='center',va='top')
    #ped1N
    ax=p.subplot(231,polar=True)
    pp=ax.pcolormesh(lon1+tOff,col1N,vals1N,cmap='viridis',shading='auto',vmin=lower,vmax=upper)#,vmin=lower,vmax=upper)
    #ax.text(90,1.6,runTag[0])
    ax.set_title(runTag[0])
    #cb=plt.colorbar(pp,ax=ax,pad=0.1,shrink=0.5,orientation="horizontal")
    #cb.set_label('Pedersen Conductance North [S]')
    plt.thetagrids((0.,90.,180.,270.),hour_labels)
    plt.rgrids(circles,lbls,fontsize=8,color='silver')
    ax.grid(True,linewidth=1)

    #ped2N
    ax=p.subplot(233,polar=True)
    pp=ax.pcolormesh(lon2+tOff,col2N,vals2N,cmap='viridis',shading='auto',vmin=lower,vmax=upper)
    #ax.text(90,1.6,runTag[1])
    ax.set_title(runTag[1])
    #cb=plt.colorbar(pp,ax=ax,pad=0.1,shrink=0.5,orientation="horizontal")
    #cb.set_label('Pedersen Conductance North [S]')
    plt.thetagrids((0.,90.,180.,270.),hour_labels)
    plt.rgrids(circles,lbls,fontsize=8,color='silver')
    ax.grid(True,linewidth=1)

    #DeltaPedN
    ax=p.subplot(232,polar=True)
    pp=ax.pcolormesh(lon2+tOff,col2N,vals2N - vals1N,cmap='bwr',shading='auto',vmin=upper/4*-1,vmax=upper/4)
    #ax.text(90,1.6,runTag[1])
    ax.set_title('DELTA')
    #cb=plt.colorbar(pp,ax=ax,pad=0.1,shrink=0.5,orientation="horizontal")
    #cb.set_label('Delta (right - left) [S]')
    plt.thetagrids((0.,90.,180.,270.),hour_labels)
    plt.rgrids(circles,lbls,fontsize=8,color='silver')
    ax.grid(True,linewidth=1)

    #ped1S
    ax=p.subplot(234,polar=True)
    pp=ax.pcolormesh(lon1+tOff,col1S,vals1S,cmap='viridis',shading='auto',vmin=lower,vmax=upper)#,vmin=lower,vmax=upper)
    #ax.text(90,1.6,runTag[0])
    #ax.set_title(runTag[0])
    cb=plt.colorbar(pp,ax=ax,pad=0.1,shrink=0.5,orientation="horizontal")
    cb.set_label('Pedersen Conductance South [S]')
    plt.thetagrids((0.,90.,180.,270.),hour_labels)
    plt.rgrids(circles,lbls,fontsize=8,color='silver')
    ax.grid(True,linewidth=1)

    #ped2S
    ax=p.subplot(236,polar=True)
    pp=ax.pcolormesh(lon2+tOff,col2S,vals2S,cmap='viridis',shading='auto',vmin=lower,vmax=upper)
    #ax.text(90,1.6,runTag[1])
    #ax.set_title(runTag[1])
    cb=plt.colorbar(pp,ax=ax,pad=0.1,shrink=0.5,orientation="horizontal")
    cb.set_label('Pedersen Conductance South [S]')
    plt.thetagrids((0.,90.,180.,270.),hour_labels)
    plt.rgrids(circles,lbls,fontsize=8,color='silver')
    ax.grid(True,linewidth=1)

    #DeltaPedS
    ax=p.subplot(235,polar=True)
    pp=ax.pcolormesh(lon2+tOff,col2S,vals2S - vals1S,cmap='bwr',shading='auto',vmin=upper/4*-1,vmax=upper/4)
    #ax.text(90,1.6,runTag[1])
    #ax.set_title(runTag[1])
    cb=plt.colorbar(pp,ax=ax,pad=0.1,shrink=0.5,orientation="horizontal")
    cb.set_label('Delta (right - left) [S]')
    plt.thetagrids((0.,90.,180.,270.),hour_labels)
    plt.rgrids(circles,lbls,fontsize=8,color='silver')
    ax.grid(True,linewidth=1)

    savefigName = os.path.join(runPath[0],'figs',hemisphere,'frame_JHQO_'+'%4d-%02d-%02d-%02d-%02d-%02d'%(tt.tm_year,tt.tm_mon,tt.tm_mday,tt.tm_hour,tt.tm_min,tt.tm_sec)+'.png')
    p.savefig(savefigName,dpi=600,bbox_inches='tight') 
    #p.savefig(savefigName+'.eps',format='eps',dpi=600,bbox_inches='tight')
    p.close()
    
def PlotSouth(i,time,nLon,nLat,nLev,longitudes,colatitudes,hemisphere,lev,ilev,T_N,JH,TEC,nmf2,val1Opts,val2Opts,val3Opts,val4Opts,val5Opts,val6Opts,runPath,runTag,const_alt):
    low_lat = 0. #equator
    # = n.zeros([nLat,nLon])
    lon = longitudes
    col = colatitudes
    col = col[col>(n.pi*(90.+low_lat)/180.)]
    col = n.pi - col #southern hemisphere reverse colat
    dlon = (time.hour + time.minute/60.)/24.*2*n.pi
    lon = lon + dlon + n.pi
    lon = n.append(lon,lon[0]+2.*n.pi)
    ##lon[lon<0] = lon[lon < 0] + 2*n.pi
    ##lon = n.append(lon,lon[0])
    ##lon[lon<0] = lon[lon<0] + 2*n.pi
    ##lon[lon>2*n.pi] = lon[lon>2*n.pi] - 2*n.pi
    #vals1 = nmf2[i] 
    #vals1 = vals1[col<(n.pi*60./180.)]
    #vals2 = hmf2[i]
    #vals2 = NW/100
    #vals2 = vals2[col<(n.pi*60./180.)]
    #vals3 = fof2[i]
    #vals3 = vals3[col<(n.pi*60./180.)]
    #lon = n.zeros(n.shape(vals)[0],n.shape(vals)[1]+1)
    #col = n.zeros(n.shape(vals)[0],n.shape(vals)[1]+1)
    #for k in range(len(colatitudes[i])):
    #    for j in range(len(longitudes[i])):
    #        lon[k,j] = longitudes[i][j]
    #        col[k,j] = colatitudes[i][k]
    #lon[:,-1]=lon[:,0]
    #col[:,-1]=col[:,0]
    #vals = vals[colatitudes[i]<(n.pi*60./180.),:]#northern hemisphere
    #vals = n.concatenate((vals,vals[:,0:1]),axis=1)
    #col = col[colatitudes[i]<(n.pi*60./180.),:]
    #lon = lon[colatitudes[i]<(n.pi*60./180.),:]
    #vals1 = Z[i]
    #vals2 = T_N[i]
    #vals3 = ON_2[i]
    #vals4 = O_1[i]
    ##vals5 = O_2[i]
    #vals5 = TEC[i]
    #vals6 = nmf2[i]
    #vals1 = Z
    vals2 = T_N
    #vals3 = sON_2
    #vals4 = O_1
    #vals5 = O_2[i]
    vals5 = TEC/1e12
    vals6 = nmf2/1e5
    
    #vals1 = vals1[colatitudes<(n.pi*(90.-low_lat)/180.)]
    vals2 = vals2[colatitudes>(n.pi*(90.+low_lat)/180.)]
    #vals3 = vals3[colatitudes<(n.pi*(90.-low_lat)/180.)]
    #vals4 = vals4[colatitudes<(n.pi*(90.-low_lat)/180.)]
    vals5 = vals5[colatitudes>(n.pi*(90.+low_lat)/180.)]
    vals6 = vals6[colatitudes>(n.pi*(90.+low_lat)/180.)]

    #vals1 = n.append(vals1,vals1[:,:1],axis=1)
    vals2 = n.append(vals2,vals2[:,:1],axis=1)
    #vals3 = n.append(vals3,vals3[:,:1],axis=1)
    #vals4 = n.append(vals4,vals4[:,:1],axis=1)
    vals5 = n.append(vals5,vals5[:,:1],axis=1)
    vals6 = n.append(vals6,vals6[:,:1],axis=1)
    longi = {'data':lon,'name':r'\phi','units':r'rad'}
    colat = {'data':col,'name':r'\theta','units':r'rad'}
    #nmf={'data':vals1,'name':r'Z @ Near Top Level','units':r'km'}
    #hmf={'data':vals2,'name':r'Field-aligned Neutral Wind @ 400km','units':r'm/s'}
    #fof={'data':vals3,'name':r'O/N2 @ Near Top Level','units':r''}
    #val1out={'data':vals1,'name':r'Z','units':r'km'}
    val2out={'data':vals2,'name':r'TN','units':r'K'}
    #val3out={'data':vals3,'name':r'ON2','units':r'O/N2 ratio'}
    #val4out={'data':vals4,'name':r'O1','units':r'mmr'}
    val5out={'data':vals5,'name':r'TEC','units':r'TECU'}
    #val6out={'data':vals6,'name':r'N2','units':r'mmr'}
    val6out={'data':vals6,'name':r'NE','units':r'1e5/cm^3'}
    tt=time.timetuple()
    print('%4d-%02d-%02d-%02d-%02d-%02d'%(tt.tm_year,tt.tm_mon,tt.tm_mday,tt.tm_hour,tt.tm_min,tt.tm_sec))
    #print('Sizes: ', n.shape(vals1),n.shape(lon),n.shape(col))
    p.figure(figsize=(16,6))
    p.figtext(0.5,0.92,'TGCM SOUTH '+runTag+' \nlev: '+str(lev[ilev])+
           '\n%4d-%02d-%02d  %02d:%02d:%02d' %
           (tt.tm_year,tt.tm_mon,tt.tm_mday,
           tt.tm_hour,tt.tm_min,tt.tm_sec),
           fontsize=14,multialignment='center')
    #TN
    ax=p.subplot(131,polar=True)
    #pyLTR.Graphics.PolarPlot.BasicPlotDict(longi,colat,val2out,val2Opts,userAxes=ax)
    #O/N2
    #ax=p.subplot(222,polar=True)
    #pyLTR.Graphics.PolarPlot.BasicPlotDict(longi,colat,val3out,val3Opts,userAxes=ax)
    #TEC
    ax=p.subplot(132,polar=True)
    #pyLTR.Graphics.PolarPlot.BasicPlotDict(longi,colat,val5out,val5Opts,userAxes=ax)
    #NMF2
    ax=p.subplot(133,polar=True)
    #pyLTR.Graphics.PolarPlot.BasicPlotDict(longi,colat,val6out,val6Opts,userAxes=ax)

    #ax=p.subplot(225,polar=True)
    #pyLTR.Graphics.PolarPlot.BasicPlotDict(longi,colat,val5out,val5Opts,userAxes=ax)
    #ax=p.subplot(226,polar=True)
    #pyLTR.Graphics.PolarPlot.BasicPlotDict(longi,colat,val6out,val6Opts,userAxes=ax)
    savefigName = os.path.join(runPath,'figs',hemisphere,'frame_tgcmS2_'+'%01d'%ilev+'L_'+'%4d-%02d-%02d-%02d-%02d-%02d'%(tt.tm_year,tt.tm_mon,tt.tm_mday,tt.tm_hour,tt.tm_min,tt.tm_sec)+'.png')
    print(savefigName)
    p.savefig(savefigName,dpi=600,bbox_inches='tight')
    p.close()
    
for i in range(index0_1,index0_2):
    if timeRange1[index0_1+i]!= timeRange2[index0_2+i]:
        print(timeRange1[index0_1+i],timeRange2[index0_2+i])

for i,time in enumerate(timeRange1[index0_1:index1_1]):
    print(timeRange1[index0_1+i],time,i)
    print(n.shape(ped1[i]),n.shape(hal1[i]))
    print(n.shape(ped2[i]),n.shape(hal2[i]))

args = ((i,hemisphere,timeRange1[index0_1+i],nLon1,nLat1,nLev1,longitudes1[i],colatitudes1[i],lev1,ilev1,ped1[i],hal1[i],timeRange2[index0_2+i],nLon2,nLat2,nLev2,longitudes2[i],colatitudes2[i],lev2,ilev2,ped2[i],hal2[i],val1Opts,runPath,runTag,const_alt) for i,time in enumerate(timeRange1[index0_1:index1_1]))

#for i,time in enumerate(timeRange[index0:index1]):
print('This system has ',cpu_count(logical= False),' cpus.')
ncpus = min(int(ncpus),cpu_count(logical=False))
print('We will use ',ncpus,' cpus for parallelization')

if not(SOUTH):
    print("DO NORTH")
    with Pool(processes=ncpus) as pl:
        pl.starmap(PlotStuff,args)
    print("DONE NORTH")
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
