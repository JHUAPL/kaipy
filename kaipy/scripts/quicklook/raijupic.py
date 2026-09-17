#!/usr/bin/env python

# Import standard modules.
import os
import argparse
import sys
import datetime
import logging

# Import supplemental modules.
import h5py as h5
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import cmasher as cmr
import tqdm
from multiprocessing import Pool
import multiprocessing

# eqBnds below is intentionally not square (e.g. [-15,10,-10,10]), which
# combined with plotXYMin's equal-aspect/adjustable='datalim' axis setup
# always requires matplotlib to widen one of the requested limits to keep
# a 1:1 aspect ratio. That's expected/harmless (the plotted view is still
# correct), but matplotlib logs it via its own logger rather than
# `warnings.warn`, so it isn't suppressible via warnings.filterwarnings.
logging.getLogger('matplotlib.axes._base').setLevel(logging.ERROR)

# Import project-specific modules.
import kaipy.kaiTools as kt
import kaipy.kaiViz as kv
import kaipy.kaiH5 as kh5
import kaipy.gamera.gampp as gampp
import kaipy.gamera.magsphere as msph
import kaipy.gamera.msphViz as mviz
import kaipy.raiju.raijuUtils as ru
import kaipy.raiju.raijuViz as rv
from kaipy.scripts.quicklook._mp_utils import allocated_cpu_count, estimate_safe_ncpus_for_grid, imap_unordered_with_timeout


# Program constants and defaults
# Program description.
description = """Creates simple multi-panel RAIJU figure MAGE run.
"""

# Default identifier for results to read.
default_runid = "msphere"
default_vidOut = "raijuVid"
default_step = -1
default_ut = -1
default_nStride = 10
default_ncpus = 1
default_start = 1
default_runopt = False
domain_opts = ["ACTIVE", "BUFFER"]
default_domain="BUFFER"
projection_opts = ["xy", "sph"]
default_projection="sph"
default_pmax_p = 100
default_pmin_p = 0.5
default_pmax_e = 30
default_pmin_e = 0.5

def get_bVol_dipole(f5):
    colats = ru.getVar(f5,'X')  # [rad]
    R = f5['Grid']['ShellGrid'].attrs['radius']  # [Rp]
    Leq = R/( np.sin(colats[:,0])*np.sin(colats[:,0]) )
    Ni, Nj = colats.shape
    bVol_dipole_1D = np.zeros(Ni)
    for i in range(Ni):
        bVol_dipole_1D[i] = kt.L_to_bVol(Leq[i])
    bVol_dipole_2D = np.broadcast_to(bVol_dipole_1D[:,np.newaxis], (Ni,Nj))
    return bVol_dipole_2D

def create_command_line_parser():
    """Create the command-line argument parser.

    Create the parser for command-line arguments.

    Returns:
        argparse.ArgumentParser: Command-line argument parser for this script.
    """

    parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "-d", type=str, metavar="directory", default=os.getcwd(),
        help="Directory containing data to read (default: %(default)s)"
    )
    parser.add_argument(
        "-id", type=str, metavar="runid", default=default_runid,
        help="Run ID of data (default: %(default)s)"
    )
    parser.add_argument(
        "-n", "-ne", type=int, metavar="step", default=default_step,
        help="Time slice to plot (last slice if video; default: %(default)s)"
    )
    parser.add_argument(
        "-ns", type=int, metavar="startstep", default=default_start,
        help="First slice of video; default: %(default)s)"
    )
    parser.add_argument(
        "-dn", type=int, metavar="stride", default=default_nStride,
        help="Step stride in case of vid (default: %(default)s)"
    )
    parser.add_argument(
        "-uts", type=str, metavar=kt.isotfmt, default=default_ut,
        help="First UT of video (default: %(default)s)"
    )
    parser.add_argument(
        "-ut", "-ute", type=str, metavar=kt.isotfmt, default=default_ut,
        help="UT to plot (overrides -n if provided; last UT if video; default: %(default)s)"
    )
    parser.add_argument(
        '-domain', choices=domain_opts, default=default_domain,
        help="Domain to include (always includes active) (default: %(default)s)"
    )
    parser.add_argument(
        '-diff',action='store_true', default=False,
        help="Do difference of some quantities from dipole (default: %(default)s)"
    )
    parser.add_argument(
        '-proj', choices=projection_opts, default=default_projection,
        help="Projection to equator (default: %(default)s)"
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", default=False,
        help="Print verbose output (default: %(default)s)."
    )
    parser.add_argument(
        '-vid', action='store_true', default=False,
        help="Make a video and store in mixVid directory (default: %(default)s)"
    )
    parser.add_argument(
        "-vidOut", type=str, metavar="dir", default=default_vidOut,
        help="Output directory if doing video (default: %(default)s)"
    )
    parser.add_argument(
        '-overwrite', action='store_true', default=False,
        help="Overwrite existing vid files (default: %(default)s)"
    )
    parser.add_argument(
        '-nohash', action='store_true', default=False,
        help="Don't display branch/hash info (default: %(default)s)"
    )
    parser.add_argument(
        '-runopt', action='store_true', default=False,
        help="Optimize plots for this specific run (default: %(default)s)"
    )
    parser.add_argument(
        '-pmax', type=float, metavar="nPa", default=default_pmax_p,
        help="Max pressure for proton plot (default: %(default)s)"
    )
    parser.add_argument(
        '-pmin', type=float, metavar="nPa", default=default_pmin_p,
        help="Min pressure for proton plot (default: %(default)s)"
    )
    parser.add_argument(
        '-pmax_e', type=float, metavar="nPa", default=default_pmax_e,
        help="Max pressure for electron plot (default: %(default)s)"
    )
    parser.add_argument(
        '-pmin_e', type=float, metavar="nPa", default=default_pmin_e,
        help="Min pressure for electron plot (default: %(default)s)"
    )
    parser.add_argument(
        '--ncpus', type=int, default=default_ncpus,
        help="Number of threads for parallel vid (default: %(default)s)"
    )
    
    return parser


def genMomentNorms(raiI, config):
    """
    Set colorbar ranges for moments.
    Has default but will use run maxes if config['doRunOpt']=T
    """
    # Defaults
    config['norm_pressEle'   ] = kv.genNorm(config['pmin_e'], config['pmax_e'], doLog=True)
    config['norm_pressProton'] = kv.genNorm(config['pmin_p'], config['pmax_p'], doLog=True)

    if config['doRunOpt']:
        if config['doVerbose']: print("Finding max density and pressures")
        maxDen, maxPress, maxDen_step, maxPress_step = ru.getSpcMomentMaxes(raiI)
        if maxDen[0] == -1:
            return  # Older run, doesn't have max moment info. Stick with defaults
        spcIdx_p = ru.spcIdx(raiI.species, ru.flavs_s['HOTP'])
        spcIdx_e = ru.spcIdx(raiI.species, ru.flavs_s['HOTE'])
        config['norm_pressEle'   ] = kv.genNorm(0.5e-1, 0.95*maxPress[spcIdx_e], doLog=True)
        config['norm_pressProton'] = kv.genNorm(0.5e-1, 0.95*maxPress[spcIdx_p], doLog=True)


def plot_frame(pairs,varDict, config):
    """
    Generate and save a single raijupic image

    Args:
        pairs: tuple with iPlt (video frame number) and nPlt (raiju index to plot)
        varDict: dictionary holding various model info
        config: dicitonary of config settings
    """
    iPlt, nPlt = pairs
    raiI  = varDict.get("raiI", None)

    if config['doGam']:
        gampp = varDict.get("gampp", None)
        ut = raiI.UTs[nPlt]
        iUT_gam = np.abs(np.array(gampp.UT) - ut).argmin()
        if np.abs((gampp.UT[iUT_gam] - ut).total_seconds()) > 60:
            doGam_step = False
        else:
            doGam_step = True
            iUT_gam = gampp.sids[iUT_gam]
        


    f5 = h5.File(raiI.fname,'r')

    fgSize = (13,7)
    #eqBnds = [-15,10,-10,10]
    eqBnds = [-15,12.5,-12.5,12.5]
    norm_pressProton = config['norm_pressProton']
    norm_pressEle    = config['norm_pressEle']
    norm_den   = kv.genNorm(0,10, doLog=False)
    norm_psphDen = kv.genNorm(0.1, 1000, doLog=True)
    norm_bvol = kv.genNorm(1e-4,1e0,doLog=True)
    norm_temp_ion = kv.genNorm(1, 80,doLog=False)
    norm_temp_ele = kv.genNorm(1, 20,doLog=False)
    norm_dBz = kv.genNorm(mviz.dbMax)
    norm_ent  = kv.genNorm(1e-4,0.3,doLog=False)
    norm_wimag = kv.genNorm(0,1,doLog=False)
    norm_srcDT = kv.genNorm(5, 80, doLog=False)
    norm_Tb = kv.genNorm(0,180,doLog=False)

    cmap_diff = 'RdBu_r'
    cmap_dBz  = mviz.dbCM
    cmap_srcDT = 'viridis'
    cmap_press = cmr.lilac
    cmap_bvol = cmr.dusk
    cmap_ent = 'terrain'
    cmap_temp = cmr.ember
    cmap_psphDen = cmr.nuclear

    nRows = 4
    nCols = 4
    fig = plt.figure(figsize=fgSize)
    gs = gridspec.GridSpec(nRows,nCols,height_ratios=[0.1,1,1,0.1],hspace=0.2,wspace=0.18)
    axs = []
    for iRow in range(nRows):
        axRow = []
        for iCol in range(nCols):
            axRow.append(fig.add_subplot(gs[iCol,iRow]))
        axs.append(axRow)

    axCol = axs[0]
    kv.genCB(axCol[0], norm_pressProton, "Proton Pressure [nPa]",cmap_press)
    axCol[0].xaxis.set_ticks_position("top")
    axCol[0].xaxis.set_label_position("top")
    kv.genCB(axCol[3], norm_pressEle   , "Electron Pressure [nPa]",cmap_press)
    axCol = axs[1]
    #kv.genCB(axCol[0], norm_den, "Proton Density [#/cc]")
    kv.genCB(axCol[0], norm_temp_ion, "Proton Temperature [keV]", cM = cmap_temp)
    axCol[0].xaxis.set_ticks_position("top")
    axCol[0].xaxis.set_label_position("top")
    #kv.genCB(axCol[3], norm_den, "Electron Density [#/cc]")
    kv.genCB(axCol[3], norm_temp_ele, "Electron Temperature [keV]", cM = cmap_temp)
    axCol = axs[2]
    kv.genCB(axCol[0], norm_psphDen, "Plasmasphere Density [#/cc]",cmap_psphDen)
    axCol[0].xaxis.set_ticks_position("top")
    axCol[0].xaxis.set_label_position("top")
    kv.genCB(axCol[3], norm_ent , "Flux tube entropy",cmap_ent)
    axCol = axs[3]
    #kv.genCB(axCol[0], norm_bMin, "bMin [nT]")
    #kv.genCB(axCol[3], norm_Tb, "Tbounce [s]")
    if config['doGam']:
        kv.genCB(axCol[0], norm_dBz, "dBz [nT]",cmap_dBz)
        kv.genCB(axCol[3], norm_srcDT, "MHD ingestion timescale [s]", cmap_srcDT)
    else:
        kv.genCB(axCol[0], norm_bvol, "bVol",cmap_bvol)
        kv.genCB(axCol[3], norm_wimag, "wIMAG")
    axCol[0].xaxis.set_ticks_position("top")
    axCol[0].xaxis.set_label_position("top")

    def fillPlots(nPlt):
        for iRow in range(1,nRows-1):
            for iCol in range(nCols):
                axs[iCol][iRow].clear()
        if raiI.stepStrs[nPlt] == "Step#0":
            return
        s5 = f5[raiI.stepStrs[nPlt]]
        # H+  press | H+ den  | bVol    | wIMAG
        # Ele press | Ele den | entropy | Tbounce

        #spc_p = raiI.getSpcFromFlav(ru.flavs_s['HOTP'])
        #spc_e = raiI.getSpcFromFlav(ru.flavs_s['HOTE'])
        #spc_psph = raiI.getSpcFromFlav(ru.flavs_s['PSPH'])
        spcIdx_p = ru.spcIdx(raiI.species, ru.flavs_s['HOTP'])
        spcIdx_e = ru.spcIdx(raiI.species, ru.flavs_s['HOTE'])
        spcIdx_psph = ru.spcIdx(raiI.species, ru.flavs_s['PSPH'])

        fig.suptitle(raiI.UTs[nPlt])

        xmin = ru.getVar(s5,'xmin')
        ymin = ru.getVar(s5,'ymin')
        xmincc = kt.to_center2D(xmin)
        ymincc = kt.to_center2D(ymin)

        if config['projection']=='xy':
            xmin_plot = xmin
            ymin_plot = ymin
            xmincc_plot = xmincc
            ymincc_plot = ymincc
        elif config['projection']=="sph":
            zmin = ru.getVar(s5,'zmin')
            rmin = np.sqrt(xmin**2 + ymin**2)
            rad = np.linalg.norm(np.array((xmin, ymin, zmin)), axis=0)
            #xmin_plot = np.ma.masked_where(rmin == 0, xmin*rad/rmin)
            #ymin_plot = np.ma.masked_where(rmin == 0, ymin*rad/rmin)
            rmin[rmin==0] = 1
            xmin_plot = xmin*rad/rmin
            ymin_plot = ymin*rad/rmin
            xmincc_plot = kt.to_center2D(xmin_plot)
            ymincc_plot = kt.to_center2D(ymin_plot)


        topo = ru.getVar(s5,'topo')
        active = ru.getVar(s5,'active')
        if config['domain'] == "ACTIVE":
            mask_cc = active != ru.domain['ACTIVE']
            mask_grid = ru.getMask_cornerByCellCondition(active == ru.domain['ACTIVE'])
        elif config['domain'] == "BUFFER":
            mask_cc = active == ru.domain['INACTIVE']
            mask_grid = ru.getMask_cornerByCellCondition(active != ru.domain['INACTIVE'])
        mask_corner = topo==ru.topo['OPEN']
        press_all = ru.getVar(s5,'Pressure',mask=mask_cc,broadcast_dims=(2,))
        den_all   = ru.getVar(s5,'Density'  ,mask=mask_cc,broadcast_dims=(2,))
        tBounce = ru.getVar(s5,'Tbounce',mask=mask_corner)
        vaFrac  = ru.getVar(s5,'vaFrac',mask=mask_corner)
        bVol    = ru.getVar(s5,'bVol'   ,mask=mask_corner)
        # tBounce/vaFrac/bVol are all corner-shaped (like xmin/ymin), but
        # plotXYMin's pcolormesh needs its var one cell-size smaller than
        # xmin/ymin to recognize them as explicit cell edges; passing an
        # equal-shape var instead makes it infer edges from these
        # (non-monotonic, curvilinear bmin-footpoint) coordinates treated
        # as cell centers, which triggers a matplotlib warning and is a
        # less robust edge computation.
        tBounce_cc = kt.to_center2D(tBounce)
        vaFrac_cc = kt.to_center2D(vaFrac)
        bVol_cc = kt.to_center2D(bVol)

        pot_corot = ru.getVar(s5, 'pot_corot', mask=mask_corner)
        pot_iono  = ru.getVar(s5, 'pot_iono' , mask=mask_corner)
        pot_total = pot_corot + pot_iono

        xmin_grid = np.ma.masked_where(mask_grid, xmin_plot)
        ymin_grid = np.ma.masked_where(mask_grid, ymin_plot)

        press_p = press_all[:,:,spcIdx_p+1]  # First slot is bulk
        press_e = press_all[:,:,spcIdx_e+1]
        den_p = den_all[:,:,spcIdx_p+1]
        den_e = den_all[:,:,spcIdx_e+1]
        entropy = press_all[:,:,0]*bVol_cc**(5./3.)  # Wolf units [nPa * (Rx/nT)^(5/3)]
        den_psph =  den_all[:,:,spcIdx_psph+1]
        levels_psphDen = [1,10,100,1000]
        levels_pot = np.arange(-250, 255, 5)

        tempMask_p = np.logical_or(den_p < 0.1, press_p < 0.1)
        tempMask_e = np.logical_or(den_e < 0.1, press_e < 0.1)
        temp_p = np.ma.masked_where(tempMask_p, 6.25*press_p/den_p)
        temp_e = np.ma.masked_where(tempMask_e, 6.25*press_e/den_e)

        def plotActiveContour(ax):
            ax.contour(xmincc_plot,ymincc_plot,active,levels=[0.5],colors='orange', linewidths=0.8, alpha=0.75)


        axCol = axs[0]
        rv.plotXYMin(axCol[1], xmin_plot, ymin_plot, press_p,norm=norm_pressProton,bnds=eqBnds,cmap=cmap_press)
        axCol[1].contour(xmin_plot, ymin_plot, pot_total, levels=levels_pot, colors='white',linewidths=0.5, alpha=0.3)
        plotActiveContour(axCol[1])
        rv.plotXYMin(axCol[2], xmin_plot, ymin_plot, press_e,norm=norm_pressEle   ,bnds=eqBnds,cmap=cmap_press)
        axCol[2].contour(xmin_plot, ymin_plot, pot_total, levels=levels_pot, colors='white',linewidths=0.5, alpha=0.3)
        plotActiveContour(axCol[2])

        axCol = axs[1]
        #rv.plotXYMin(axCol[1], xmin_plot, ymin_plot, den_p,norm=norm_den,bnds=eqBnds)
        rv.plotXYMin(axCol[1], xmin_plot, ymin_plot, temp_p,norm=norm_temp_ion,cmap=cmap_temp,bnds=eqBnds)
        axCol[1].contour(xmincc_plot, ymincc_plot, den_psph,levels=levels_psphDen,colors='white',linewidths=0.5,alpha=0.4)
        plotActiveContour(axCol[1])
        #rv.plotXYMin(axCol[2], xmin_plot, ymin_plot, den_e,norm=norm_den,bnds=eqBnds)
        rv.plotXYMin(axCol[2], xmin_plot, ymin_plot, temp_e,norm=norm_temp_ele,cmap=cmap_temp,bnds=eqBnds)
        plotActiveContour(axCol[2])

        axCol = axs[2]
        rv.plotXYMin(axCol[1], xmin_plot, ymin_plot, den_psph,norm=norm_psphDen,bnds=eqBnds,cmap=cmap_psphDen)
        axCol[1].contour(xmincc_plot, ymincc_plot, den_psph,levels=levels_psphDen,colors='white',linewidths=0.5,alpha=0.4)
        plotActiveContour(axCol[1])
        rv.drawGrid(axCol[1], xmin_grid, ymin_grid, alpha=0.7)
        rv.plotXYMin(axCol[2], xmin_plot, ymin_plot, entropy ,norm=norm_ent    ,bnds=eqBnds,cmap=cmap_ent)
        plotActiveContour(axCol[2])

        axCol = axs[3]

        if config['doGam'] and doGam_step:
            Bz = mviz.PlotEqB(gampp, iUT_gam, eqBnds, axCol[1], AxCB=None, doDeco=False, doBz=False, doVerb=False)
            kv.addEarth2D(ax=axCol[1])
            axCol[1].grid(alpha=0.25)

            srcDT = gampp.EggSlice("SrcDT", iUT_gam, doEq=True, doVerb=False)
            axCol[2].pcolormesh(gampp.xxi, gampp.yyi, srcDT, cmap=cmap_srcDT, norm=norm_srcDT)
            kv.addEarth2D(ax=axCol[2])
            kv.SetAx(eqBnds, axCol[2])
            axCol[2].grid(alpha=0.25)
        else:
            rv.plotXYMin(axCol[1], xmin_plot, ymin_plot, bVol_cc,norm=norm_bvol,bnds=eqBnds,cmap=cmap_bvol)
            rv.plotXYMin(axCol[2], xmin_plot, ymin_plot, vaFrac_cc,norm=norm_wimag,bnds=eqBnds)
        lvls_bVol = np.logspace(-3,1,15)
        axCol[1].contour(xmin_plot, ymin_plot, bVol, levels=lvls_bVol, colors='green',linewidths=0.5, alpha=0.45)
        plotActiveContour(axCol[1])
        plotActiveContour(axCol[2])
        #rv.plotXYMin(axCol[2], xmin_plot, ymin_plot, tBounce,norm=norm_Tb,bnds=eqBnds)
        #axCol[1].tick_params(axis="x",direction="in", pad=tickIn_pad)
        #axCol[2].tick_params(axis="x",direction="in", pad=tickIn_pad)
        #axCol[1].yaxis.set_major_formatter(mtk.NullFormatter())
        #axCol[2].yaxis.set_major_formatter(mtk.NullFormatter())

    # Add Branch and Hash info
    if not config['noHash']:
        fig.text(0.1,0.95,f"branch/commit: {config['branch']}/{config['hash']}", fontsize=6)

    if config['doVid'] == False:
        fillPlots(nPlt)
        kv.savePic('qkraijupic.png')
    else:
        if nPlt == 0:
            print("WE HAVE ZERO??")
        outdir = config['vidOut']
        kh5.CheckDirOrMake(outdir)
        fillPlots(nPlt)
        fname = "raijupic.{:>04d}.png".format(iPlt)
        kv.savePic(os.path.join(outdir, fname))

    # Clean up
    f5.close()
    plt.close()

def plot_frame_wrapper(args_tuple):
    return plot_frame(*args_tuple)

def makeSuperPlot(varDict, config):
    """
    Main entry point into plot making. Manage single plot or parallel video making

    Args:
        varDict: dictionary holding various model info
        config: dicitonary of config settings
    """

    if not config['doVid']:
        plot_frame((0,config['nPlt']),varDict, config)  # keep your original single-frame mode
        return

    # Create the plots in a memory buffer.
    mpl.use('Agg')

    # Set global plot font options.
    mpl.rc('mathtext', fontset='stixsans', default='regular')
    mpl.rc('font', size=10)

    os.makedirs(config['vidOut'], exist_ok=True)
    frame_indices = list(range(config['nStart'], config['nPlt'], config['nStride']))
    frame_pairs = list(enumerate(frame_indices))

    args_list = [((idx, frame_idx), varDict, config) for idx, frame_idx in frame_pairs]

    # Cap at what this job's CPU affinity mask actually allows (the real
    # allocation on whatever node it landed on -- see
    # allocated_cpu_count's docstring), then further cap by estimated
    # available memory.
    ncpus = min(int(config.get("nCPU", 1)), allocated_cpu_count())
    ncpus = estimate_safe_ncpus_for_grid(ncpus, varDict['raiI'].Ni * varDict['raiI'].Nj)
    print('Doing multithreading on', ncpus, 'threads')

    with Pool(processes=ncpus, maxtasksperchild=1) as pool:
        try:
            for f in tqdm.tqdm(imap_unordered_with_timeout(pool, plot_frame_wrapper, args_list), total=len(args_list)):
                f  # No need for f.result(), just iterate to trigger exceptions
        except KeyboardInterrupt:
            print("Interrupted by user. Terminating worker pool...")
            pool.terminate()
            pool.join()
            return
        except multiprocessing.TimeoutError:
            print(
                "A worker did not return a result in time -- it was likely "
                "killed (e.g. out of memory) partway through a frame. Try "
                "again with a lower -ncpus. Terminating worker pool..."
            )
            pool.terminate()
            pool.join()
            raise
        except RuntimeError as e:
            # Python 3.12 can raise this while unwinding multiprocessing
            # iterator state during Ctrl-C.
            if str(e) == 'release unlocked lock':
                print("Interrupted during pool shutdown. Worker pool terminated.")
                pool.terminate()
                pool.join()
                return
            print(f"Runtime error in worker process: {e}")
            pool.terminate()
            pool.join()
            raise
        except Exception as e:
            print(f"Error in worker process: {e}")
            pool.terminate()
            pool.join()
            raise
        pool.terminate()

    print("Done making all the images.")

def main():
    """Main function to run the script."""
    parser = create_command_line_parser()
    args = parser.parse_args()
    config = {
        "indir"      : args.d,
        "id"         : args.id,
        "nPlt"       : args.n,
        "nStride"    : args.dn,
        "utPlt"      : args.ut,
        "domain"     : args.domain,
        "doDiff"     : args.diff,
        "projection" : args.proj,
        "doVerbose"  : args.verbose,
        "doVid"      : args.vid,
        "vidOut"     : args.vidOut,
        "doOverwrite": args.overwrite,
        "noHash"     : args.nohash,
        "nCPU"       : args.ncpus,
        "nStart"     : args.ns,
        "doRunOpt"   : args.runopt,
        "pmax_p"     : args.pmax,
        "pmin_p"     : args.pmin,
        "pmax_e"     : args.pmax_e,
        "pmin_e"     : args.pmin_e,
    }
    print(config)

    varDict = {}

    fname = os.path.join(config['indir'],
                        config['id']+".raiju.h5")
    raiI = ru.RAIJUInfo(fname,useTAC=True)
    if (config['doVerbose']): raiI.printStepInfo()

    genMomentNorms(raiI, config)

    # Determine plot time
    if config['utPlt'] != default_ut:
        utPlot = datetime.datetime.strptime(config['utPlt'],kt.isotfmt)
        config['nPlt'] = np.abs(raiI.UTs-utPlot).argmin()
    else:
        if config['nPlt'] == -1 or config['nPlt'] > raiI.Nt:
            config['nPlt'] = raiI.Nt-1
        #nPlot = raiI.steps[config['nPlt']]
    # Get branch/hash info
    if not config['noHash']:
        config['branch'] = kh5.GetBranch(fname)
        config['hash'] = kh5.GetHash(fname)
    print("Plotting RAIJU step {} (t={}, UT={})".format(raiI.steps[config['nPlt']],raiI.times[config['nPlt']], raiI.UTs[config['nPlt']]))

    varDict = {
        "raiI": raiI
    }

    # See if we can add gamera data
    gamType, f0 = gampp.CheckGamDataExists(config['indir'], config['id'])
    config['doGam'] = gamType is not None
    if config['doGam']:
        print("Found GAMERA data")
        varDict['gampp'] = msph.GamsphPipe(config['indir'], config['id'], doFast=True, doVerbose=False)


    makeSuperPlot(varDict, config)


if __name__ == "__main__":
	main()
