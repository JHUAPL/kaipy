#!/usr/bin/env python


"""Make a quick figure of a Gamera magnetosphere run.

Make a quick figure of a Gamera magnetosphere run.

Author
------
Kareem Sorathia (kareem.sorathia@jhuapl.edu)
Eric Winter (eric.winter@jhuapl.edu)
"""


# Import standard modules.
import argparse
import os

import h5py

# Import supplemental modules.
import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import warnings
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from multiprocessing import Pool
import multiprocessing
import tqdm

# Import project-specific modules.
from kaipy import cdaweb_utils
import kaipy.gamera.gampp as gampp
import kaipy.gamera.magsphere as msph
import kaipy.gamera.msphViz as mviz
import kaipy.gamera.rcmpp as rcmpp
import kaipy.kaiH5 as kh5
import kaipy.kaiViz as kv
import kaipy.kaiTools as ktools
import kaipy.kdefs as kdefs
import kaipy.remix.remix as remix
import kaipy.remix.volt as volt
import kaipy.raiju.raijuViz as rv
from kaipy.scripts.quicklook._mp_utils import allocated_cpu_count, estimate_safe_ncpus_for_grid, imap_unordered_with_timeout

# Program constants and defaults

# Program description.
description = """Creates simple multi-panel figure for Gamera magnetosphere run
Top Panel - Residual vertical magnetic field
Bottom Panel - Pressure (or density) and hemispherical insets
NOTE: There is an optional -size argument for domain bounds options
(default: std), which is passed to kaiViz functions.
"""

# Default identifier for results to read.
default_runid = "msphere"

# Plot the last step by default.
default_step = -1

# Color to use for spacecraft position symbols.
SPACECRAFT_COLOR = 'red'


def findIM(indir: str, tag: str) -> str:
    """Determine whether run used RCM, RAIJU, or no Inner Mag

    Inputs:
        indir [str]: directory to search
        tag   [str]: run tag (e.g. msphere)

    Returns:
        modelName [str]: Imag model used, or None if no Imag model

    """

    strfmt = os.path.join(indir, "{}.{}.h5")

    if os.path.exists(strfmt.format(tag, "raiju")):
        return "RAIJU"
    elif os.path.exists(strfmt.format(tag, "mhdrcm")):
        return "RCM"
    else:
        return None

def voltHasIonData(fname: str) -> bool:
    """Check that a Volt file has the datasets the ionosphere panels need.

    Older Volt files have no 'TubeShell/J11i' under their steps; for those the
    ionosphere panels are drawn from the ReMIX file instead.

    Args:
        fname (str): Path to the Volt HDF5 file.

    Returns:
        bool: True if the first step holds 'TubeShell/J11i'.
    """
    try:
        with h5py.File(fname, 'r') as f:
            for k in f.keys():
                if k.startswith('Step#'):
                    return 'TubeShell' in f[k] and 'J11i' in f[k]['TubeShell']
    except OSError:
        pass
    return False


def addIMBox(Ax, bnds):
    """
	Add a rectangular box to the given Axes object.

	Args:
		Ax: The Axes object to which the rectangle will be added.

	Returns:
		None
	"""
    
    if (Ax is None):
        Ax = plt.gca()
    xy0 = (bnds[0],bnds[2])
    H = bnds[3]-bnds[2]
    W = bnds[1]-bnds[0]
    rcmRec = patches.Rectangle( (xy0),W,H, fill=False,edgecolor="dodgerblue")
    Ax.add_patch(rcmRec)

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
        "--debug", action="store_true", default=False,
        help="Print debugging output (default: %(default)s)."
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
        "-n", type=int, metavar="step", default=default_step,
        help="Time slice to plot (default: %(default)s)"
    )
    parser.add_argument(
        "-bz", action="store_true", default=False,
        help="Show Bz instead of dBz (default: %(default)s)."
    )
    parser.add_argument(
        "-den", action="store_true", default=False,
        help="Show density instead of pressure (default: %(default)s)."
    )
    parser.add_argument(
        "-jy", action="store_true", default=False,
        help="Show Jy instead of pressure (default: %(default)s)."
    )
    parser.add_argument(
        "-ephi", action="store_true", default=False,
        help="Show Ephi instead of pressure (default: %(default)s)."
    )
    parser.add_argument(
        "-noion", action="store_true", default=False,
        help="Don't show ReMIX data (default: %(default)s)."
    )
    parser.add_argument(
        "-nompi", action="store_true", default=False,
        help="Don't show MPI boundaries (default: %(default)s)."
    )
    parser.add_argument(
        "-noIM", action="store_true", default=False,
        help="Don't show Inner Mag data (default: %(default)s)."
    )
    parser.add_argument(
        "-bigIM", action="store_true", default=False,
        help="Show entire Inner Mag domain (default: %(default)s)."
    )
    parser.add_argument(
        "-src", action="store_true", default=False,
        help="Show source term (default: %(default)s)."
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", default=False,
        help="Print verbose output (default: %(default)s)."
    )
    parser.add_argument(
        "--spacecraft", type=str, metavar="spacecraft", default=None,
        help="Names of spacecraft to plot positions, separated by commas (default: %(default)s)"
    )
    parser.add_argument(
        '-vid', action='store_true', default=False,
        help="Make a video and store in mixVid directory (default: %(default)s)"
    )
    parser.add_argument(
        '-overwrite', action='store_true', default=False,
        help="Overwrite existing vid files (default: %(default)s)"
    )
    parser.add_argument(
        '--ncpus', type=int, metavar="ncpus", default=1,
        help="Number of threads to use with --vid (default: %(default)s)"
    )
    parser.add_argument(
        '-nohash', action='store_true', default=False,
        help="Don't display branch/hash info (default: %(default)s)"
    )
    # Add an option for plot domain size.
    mviz.AddSizeArgs(parser)
    return parser

def makePlot(i,spacecraft,nStp, args, varDict):
    debug = args.debug
    verbose = args.verbose
    fdir = args.d
    ftag = args.id
    doDen = args.den
    noIon = args.noion
    noMPI = args.nompi
    doMPI = not noMPI
    doJy = args.jy
    doEphi = args.ephi
    doSrc = args.src
    doBz = args.bz
    noIM = args.noIM
    bigIM = args.bigIM
    do_vid = args.vid
    do_overwrite = args.overwrite
    do_hash = not args.nohash
    ncpus = args.ncpus

    # Extract missing variables from varDict
    n_pad = varDict.get('n_pad', 0)
    outDir = varDict.get('outDir', 'msphVid')
    doIon = varDict.get('doIon', not noIon)
    doMIX = varDict.get('doMIX', False)
    doIM = varDict.get('doIM', not noIM)
    doBigIM = varDict.get('doBigIM', bigIM)
    rcmdata = varDict.get('rcmdata', None)
    raiI = varDict.get('raiI', None)
    rmxChk = varDict.get('rmxChk', None)
    doVOLT = varDict.get('doVOLT', False)
    voltChk = varDict.get('voltChk', None)
    gsph = varDict.get('gsph', None)
    xyBds = varDict.get('xyBds', None)
    branch = varDict.get('branch', 'unknown')
    githash = varDict.get('githash', 'unknown')
    figSz = varDict.get('figSz', (12, 7.5))
    imName = varDict.get('imName', None)


    # Disable some warning spam if not debug
    if not debug:
        warnings.filterwarnings("ignore", message="The input coordinates to pcolor are interpreted as cell centers.*")

    # Name of plot output file.
    if do_vid:
        fOut = "{}.{:0>{n}d}.png".format("msphpic", i, n=n_pad)
        outPath = os.path.join(outDir, fOut)
    else:
        # Name of plot output file.
        fOut = "qkmsphpic.png"
        outPath = fOut

    # Skip this file if it already exists and we're not supposed to overwrite
    if not do_overwrite and os.path.exists(outPath) and do_vid:
        return

    # Init figure
    fig = plt.figure(figsize=figSz)

    # Open the ionosphere data if available: Volt (split-apart Voltron run)
    # is preferred over the legacy ReMIX file.
    ion = None
    if doVOLT:
        ion = volt.volt(voltChk, nStp)
    elif doMIX:
        print("Found ReMIX data")
        ion = remix.remix(rmxChk, nStp)
    if debug:
        print("ion = %s" % ion)

    gs = gridspec.GridSpec(3, 6, height_ratios=[20, 1, 1], hspace=0.025)
    if debug:
        print("fig = %s" % fig)
        print("gs = %s" % gs)

    # Create the plotting Axes objects.
    AxL = fig.add_subplot(gs[0, 0:3])
    AxR = fig.add_subplot(gs[0, 3:])
    AxC1 = fig.add_subplot(gs[-1, 0:2])
    AxC2 = fig.add_subplot(gs[-1, 2:4])
    AxC3 = fig.add_subplot(gs[-1, 4:6])
    if debug:
        print("AxL = %s" % AxL)
        print("AxR = %s" % AxR)
        print("AxC1 = %s" % AxC1)
        print("AxC2 = %s" % AxC2)
        print("AxC3 = %s" % AxC3)

    # Create the field-aligned current colorbar on Axes #2.
    facMax = ion.variables['current']['max'] if ion is not None else remix.facMax
    cbM = kv.genCB(
        AxC2, kv.genNorm(facMax), "FAC", cM=remix.facCM, Ntk=4
    )
    AxC2.xaxis.set_ticks_position('top')
    if debug:
        print("cbM = %s" % cbM)

    # On the left, plot the z-component of the residual magnetic field.
    Bz = mviz.PlotEqB(gsph, nStp, xyBds, AxL, AxC1, doBz=doBz)

    # Make any requested optional plots, or just pressure.
    if doJy:
        mviz.PlotJyXZ(gsph, nStp, xyBds, AxR, AxC3)
    elif doEphi:
        mviz.PlotEqEphi(gsph, nStp, xyBds, AxR, AxC3)
    else:
        mviz.PlotMerid(gsph, nStp, xyBds, AxR, doDen, doIM, AxC3, doSrc=doSrc)

    # Add the date and time for the plot.
    gsph.AddTime(nStp, AxL, xy=[0.025, 0.89], fs="x-large")

    # Add the solar wind description text.
    gsph.AddSW(nStp, AxL, xy=[0.625, 0.025], fs="small")

    # If available, add the inset Inner Mag plot.
    if imName is not None:
        mviz.vP = kv.genNorm(1.0e-2, 100.0, doLog=True)
        if imName=="RAIJU":
            stepStr = "Step#"+str(nStp)
            AxIM = inset_axes(AxL, width="30%", height="30%", loc=3)
            inset_bnds = rv.plotInset(AxIM, raiI, stepStr, mviz.vP, ax_gam=AxL)
        if imName=="RCM":
            AxIM = inset_axes(AxL, width="30%", height="30%", loc=3)
            inset_bnds = rcmpp.RCMInset(AxIM, rcmdata, nStp, mviz.vP)
        # Add dBz contours.
        AxIM.contour(
            kv.reWrap(gsph.xxc), kv.reWrap(gsph.yyc), kv.reWrap(Bz), [0.0],
            colors=mviz.bz0Col, linewidths=mviz.cLW
        )
            # Show the IM region as a box.
        addIMBox(AxL,inset_bnds)

    # Plot the ionosphere (Volt or REMIX) data, if requested and available.
    if doIon and ion is not None:
        mviz.AddIonBoxes(gs[0, 3:], ion)
        # Volt files don't store CPCP, so compute it from the potential
        cpcp = mviz.GetIonCPCP(ion) if doVOLT else None
        gsph.AddCPCP(nStp, AxR, xy=[0.610, 0.925], cpcp=cpcp)

    # Show the MPI decomposition, if requested.
    if doMPI:
        mviz.PlotMPI(gsph, AxL)
        mviz.PlotMPI(gsph, AxR)

    # If requested, overlay the spacecraft locations.
    if spacecraft:
        print("Overplotting spacecraft trajectories of %s." % spacecraft)

        # Split the list into individual spacecraft names.
        spacecraft = spacecraft.split(',')
        if debug:
            print("spacecraft = %s" % spacecraft)

        # Fetch the MJD start and end time of the model results.
        fname = gsph.f0
        if debug:
            print("fname = %s" % fname)
        MJD_start = kh5.tStep(fname, gsph.s0, aID="MJD")
        if debug:
            print("MJD_start = %s" % MJD_start)
        MJD_end = kh5.tStep(fname, gsph.sFin, aID="MJD")
        if debug:
            print("MJD_end = %s" % MJD_end)

        # Convert the statrt and stop MJD to a datetime object in UT.
        ut_start = ktools.MJD2UT(MJD_start)
        if debug:
            print("ut_start = %s" % ut_start)
        ut_end = ktools.MJD2UT(MJD_end)
        if debug:
            print("ut_end = %s" % ut_end)

        # Fetch and plot the trajectory of each spacecraft from CDAWeb.
        for (i_sc, sc) in enumerate(spacecraft):

            # Fetch the spacecraft trajectory in Solar Magnetic (SM)
            # Cartesian coordinates between the start and end times.
            sc_x, sc_y, sc_z = cdaweb_utils.fetch_spacecraft_SM_trajectory(
                sc, ut_start, ut_end
            )
            if debug:
                print("sc_x, sc_y, sc_z = %s, %s, %s" % (sc_x, sc_y, sc_z))

            # Skip if no trajectory found.
            if sc_x is None:
                print("No trajectory found for spacecraft %s." % sc)
                continue

            # Convert coordinates to units of Earth radius.
            CM_TO_KM = 1e-5  # Centimeters to kilometers
            Re_km = kdefs.Re_cgs*CM_TO_KM  # Earth radius in kilometers
            sc_x_Re = sc_x/Re_km
            sc_y_Re = sc_y/Re_km
            sc_z_Re = sc_z/Re_km
            if debug:
                print("sc_x_Re, sc_y_Re, sc_z_Re = %s, %s, %s" %
                (sc_x_Re, sc_y_Re, sc_z_Re))

            # Plot a labelled trajectory of the spacecraft. Also plot a larger
            # dot at the last point in the trajectory.
            # Left plot
            SPACECRAFT_COLORS = list(mpl.colors.TABLEAU_COLORS.keys())
            color = SPACECRAFT_COLORS[i_sc % len(SPACECRAFT_COLORS)]
            AxL.plot(sc_x_Re, sc_y_Re, marker=None, linewidth=1, c=color)
            AxL.plot(sc_x_Re[-1], sc_y_Re[-1], 'o', c=color)
            x_nudge = 1.0
            y_nudge = 1.0
            AxL.text(sc_x_Re[-1] + x_nudge, sc_y_Re[-1] + y_nudge, sc, c=color)
            # Right plot
            AxR.plot(sc_x_Re, sc_z_Re, marker=None, linewidth=1, c=color)
            AxR.plot(sc_x_Re[-1], sc_z_Re[-1], 'o', c=color)
            x_nudge = 1.0
            z_nudge = 1.0
            AxR.text(sc_x_Re[-1] + x_nudge, sc_z_Re[-1] + z_nudge, sc, c=color)

    # Add Branch and Hash info
    if do_hash:
        fig.text(0.1,0.87,f"branch/commit: {branch}/{githash}", fontsize=6)

    # Save the plot to a file.
    kv.savePic(outPath, bLenX=45)
    plt.close(fig)


# Per-run data shared by every frame (varDict holds gsph/rcmdata/raiI, which
# can be large). It is handed to each worker once through the Pool
# initializer instead of being pickled into every task tuple; with the
# default 'fork' start method the worker simply inherits it.
_sharedVarDict = None


def _init_worker(varDict):
    global _sharedVarDict
    _sharedVarDict = varDict


def makePlot_wrapper(args_tuple):
    i, spacecraft, nStp, args = args_tuple
    return makePlot(i, spacecraft, nStp, args, _sharedVarDict)


def main():
    """Make a quick figure of a Gamera magnetosphere run."""

    # Set up the command-line parser.
    parser = create_command_line_parser()

    # Parse the command-line arguments.
    args = parser.parse_args()
    debug = args.debug
    verbose = args.verbose
    fdir = args.d
    ftag = args.id
    nStp = args.n
    doDen = args.den
    noIon = args.noion
    noMPI = args.nompi
    doMPI = not noMPI
    doJy = args.jy
    doEphi = args.ephi
    doSrc = args.src
    doBz = args.bz
    doIM = not args.noIM
    doBigIM = args.bigIM
    do_vid = args.vid
    do_overwrite = args.overwrite
    do_hash = not args.nohash
    ncpus = args.ncpus
    spacecraft = args.spacecraft
    if debug:
        print("args = %s" % args)

    # Get the domain size in Re.
    xyBds = mviz.GetSizeBds(args)
    if debug:
        print("xyBds = %s" % xyBds)

    # Set figure parameters.
    doFast = False
    doIon = not noIon
    figSz = (12, 7.5)

    # Open the gamera results pipe.
    gsph = msph.GamsphPipe(fdir, ftag, doFast=doFast)

    
    # Check for the presence of IM results.
    imName = findIM(fdir, ftag)
    if debug:
        print("imName = %s" % imName)

    # Check for the presence of remix results, and of Volt results from a
    # split-apart Voltron run (preferred for the ionosphere panels).
    rmxChk = os.path.join(fdir, "%s.mix.h5" % ftag)
    doMIX = os.path.exists(rmxChk)
    voltChk = os.path.join(fdir, "%s.volt.h5" % ftag)
    doVOLT = os.path.exists(voltChk)
    if doVOLT and not voltHasIonData(voltChk):
        # Older Volt layout: fall back to ReMIX for the ionosphere panels
        doVOLT = False
    if debug:
        print("rmxChk = %s" % rmxChk)
        print("doMIX = %s" % doMIX)
        print("voltChk = %s" % voltChk)
        print("doVOLT = %s" % doVOLT)
    if doVOLT:
        print("Found Volt data")

    # Get branch/hash info
    branch, githash = 'unknown', 'unknown'
    if doVOLT or doMIX:
        branch = kh5.GetBranch(voltChk if doVOLT else rmxChk)
        githash = kh5.GetHash(voltChk if doVOLT else rmxChk)
        if debug:
            print(f'branch/commit: {branch}/{githash}')

    # Open inner mag data if available, and initialize visualization.
    if imName=="RAIJU":
        print("Found RAIJU data")
        import kaipy.raiju.raijuUtils as ru
        import kaipy.raiju.raijuViz as rv
        raiI = ru.RAIJUInfo(os.path.join(fdir, ftag + ".raiju.h5"))
        
    else:
        raiI = None
    if imName=="RCM":
        print("Found RCM data")
        rcmdata = gampp.GameraPipe(fdir, ftag + ".mhdrcm")
        mviz.vP = kv.genNorm(1.0e-2, 100.0, doLog=True)
        rcmpp.doEll = not doBigIM
        if debug:
            print("rcmdata = %s" % rcmdata)
    else:
        rcmdata = None

    # Setup the figure.
    mpl.use('Agg')  # Plot in memory buffer.

    # Set global plot font options.
    mpl.rc('mathtext', fontset='stixsans', default='regular')
    mpl.rc('font', size=10)

    if not do_vid: # If we are making a single image, keep original functionality
        # If needed, fetch the number of the last step.
        if nStp < 0:
            nStp = gsph.sFin - 1
            print("Using Step %d" % nStp)
        varDict = {
            'n_pad': 0,
            'outDir': 'msphVid',
            'doIon': doIon,
            'doMIX': doMIX,
            'doIM': doIM,
            'doBigIM': doBigIM,
            'rcmdata': rcmdata,
            'raiI': raiI,
            'rmxChk': rmxChk,
            'doVOLT': doVOLT,
            'voltChk': voltChk,
            'gsph': gsph,
            'xyBds': xyBds,
            'branch': branch,
            'githash': githash,
            'figSz': figSz,
            'imName': imName
        }
        makePlot(nStp,spacecraft,nStp, args, varDict)

    else: # then we make a video, i.e. series of images saved to msphVid

        # Get video loop parameters
        s0 = max(gsph.s0,1) # Skip Step#0
        sFin = gsph.sFin
        nsteps = sFin - s0
        sIds = np.array(range(s0,sFin))
        outDir = 'msphVid'
        kh5.CheckDirOrMake(outDir)

        # How many 0's do we need for filenames?
        n_pad = int(np.log10(nsteps)) + 1

        if ncpus == 1:
            for i, nStp in enumerate(sIds):
                varDict = {
                    'n_pad': n_pad,
                    'outDir': outDir,
                    'doIon': doIon,
                    'doMIX': doMIX,
                    'doIM': doIM,
                    'doBigIM': doBigIM,
                    'rcmdata': rcmdata,
                    'raiI': raiI,
                    'rmxChk': rmxChk,
                    'doVOLT': doVOLT,
                    'voltChk': voltChk,
                    'gsph': gsph,
                    'xyBds': xyBds,
                    'branch': branch,
                    'githash': githash,
                    'figSz': figSz,
                    'imName': imName
                }
                makePlot(i, spacecraft, nStp, args, varDict)
        else:
            varDict = {
                'n_pad': n_pad,
                'outDir': outDir,
                'doIon': doIon,
                'doMIX': doMIX,
                'doIM': doIM,
                'doBigIM': doBigIM,
                'rcmdata': rcmdata,
                'raiI': raiI,
                'rmxChk': rmxChk,
                'doVOLT': doVOLT,
                'voltChk': voltChk,
                'gsph': gsph,
                'xyBds': xyBds,
                'branch': branch,
                'githash': githash,
                'figSz': figSz,
                'imName': imName
            }
            # Make list of parallel arguments
            ag = [(i, spacecraft, nStp, args) for i, nStp in enumerate(sIds)]
            # Cap at 2x this job's CPU affinity mask (the real allocation
            # on whatever node it landed on -- see allocated_cpu_count's
            # docstring). Empirically profiled (via raijupic.py) on a real
            # 5640-frame run: 2x was mildly faster than 1x (8.20 vs 7.69
            # it/s) and 4x showed no further benefit (7.79 it/s), so 2x is
            # kept for a little headroom rather than pushing higher. The
            # memory-based cap is disabled for now -- re-enable
            # (uncomment) if this causes OOM/hangs.
            ncpus = min(int(ncpus), allocated_cpu_count() * 2)
            # ncpus = estimate_safe_ncpus_for_grid(ncpus, gsph.Ni * gsph.Nj * gsph.Nk)
            print('Doing multithreading on', ncpus, 'threads')
            with Pool(processes=ncpus, maxtasksperchild=1,
                      initializer=_init_worker, initargs=(varDict,)) as pl:
                try:
                    for f in tqdm.tqdm(imap_unordered_with_timeout(pl, makePlot_wrapper, ag), total=len(ag)):
                        f  # No need for f.result(), just iterate to trigger exceptions
                except KeyboardInterrupt:
                    print("Interrupted by user. Terminating worker pool...")
                    pl.terminate()
                    pl.join()
                    return
                except multiprocessing.TimeoutError:
                    print(
                        "A worker did not return a result in time -- it was likely "
                        "killed (e.g. out of memory) partway through a frame. Try "
                        "again with a lower -ncpus. Terminating worker pool..."
                    )
                    pl.terminate()
                    pl.join()
                    raise
                except RuntimeError as e:
                    # Python 3.12 can raise this while unwinding
                    # multiprocessing iterator state during Ctrl-C.
                    if str(e) == 'release unlocked lock':
                        print("Interrupted during pool shutdown. Worker pool terminated.")
                        pl.terminate()
                        pl.join()
                        return
                    print(f"Runtime error in worker process: {e}")
                    pl.terminate()
                    pl.join()
                    raise
                except Exception as e:
                    print(f"Error in worker process: {e}")
                    pl.terminate()
                    pl.join()
                    raise  # Optionally re-raise to stop the script
                pl.terminate()
            print("Done making all the images. Go to msphVid folder")

if __name__ == "__main__":
    main()