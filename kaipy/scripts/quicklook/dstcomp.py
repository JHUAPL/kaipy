#!/usr/bin/env python
#Make a plot of Dst from multiple Gamera-RCM runs on a single axis

# Standard modules
import argparse
from argparse import RawTextHelpFormatter
import datetime
import os
import sys

# Third-party modules
import matplotlib as mpl
mpl.use('Agg')
import h5py
import numpy as np
import kaipy.kaiTools as kt
from matplotlib import dates
import matplotlib.gridspec as gridspec
from astropy.time import Time

# Kaipy modules
import matplotlib.pyplot as plt
import kaipy.gamera.magsphere as msph
import kaipy.kaiViz as kv
import kaipy.kaiH5 as kaiH5

def create_command_line_parser():
    """Create the command-line argument parser."""
    fdir = os.getcwd()
    ftag = "msphere"
    swfname = "bcwind.h5"
    tpad = 8 

    MainS = """Creates a plot comparing SYM-H from the OMNI dataset against multiple Gamera-RCM simulation runs.
    Provide a space-separated list of directories to read from using the '-d' flag, and corresponding labels using '--labels'.
    """
    parser = argparse.ArgumentParser(description=MainS, formatter_class=RawTextHelpFormatter)
    
    # Changed to nargs='+' to take multiple directories and labels
    parser.add_argument('-d', type=str, metavar="directory", nargs='+', default=[fdir],
                        help="Space-separated list of directories to read from (default: current directory)")
    parser.add_argument('--labels', type=str, metavar="label", nargs='+', default=None,
                        help="Custom labels matching each directory order. If omitted, directory names are used.")
    
    parser.add_argument('-id', type=str, metavar="runid", default=ftag, help="RunID of data (default: %(default)s)")
    parser.add_argument('-tpad', type=float, metavar="time padding", default=tpad, help="Time beyond MHD data (in hours) to plot (default: %(default)s)")
    parser.add_argument('-swfile', type=str, metavar='filename', default=swfname, help="Solar wind file name (default: %(default)s)")
    parser.add_argument('--dps', action='store_true', help="Also plot the DPS Dst (default: %(default)s)")

    return parser

def main():
    iMax = -1
    parser = create_command_line_parser()
    args = parser.parse_args()
    
    dirs = args.d
    labels = args.labels
    tpad = args.tpad
    swfname = args.swfile
    doDPS = args.dps
    ftag = args.id

    # Auto-generate labels from directory basenames if none or mismatched count are provided
    if labels is None or len(labels) != len(dirs):
        labels = [os.path.basename(os.path.normpath(d)) for d in dirs]

    # UT formats for plotting
    isotfmt = '%Y-%m-%dT%H:%M:%S.%f'
    utfmt   = '%H:%M \n%Y-%m-%d'

    # --- 1. Baseline SYM-H Validation Loop ---
    base_ut_symh = None
    base_dstD = None
    
    for idx, d in enumerate(dirs):
        fBC = os.path.join(d, swfname)
        kaiH5.CheckOrDie(fBC)
        ut_symh, tD, dstD = kt.GetSymH(fBC)
        
        if idx == 0:
            base_ut_symh = ut_symh
            base_dstD = dstD
        else:
            # Quick check on array lengths and contents to confirm identical observational inputs
            if len(dstD) != len(base_dstD) or not np.allclose(dstD, base_dstD, atol=1e-2):
                print(f"WARNING: Observational SYM-H data in '{d}' differs from baseline '{dirs[0]}'.")
                print("Proceeding using baseline data for observational visualization.")

    # --- 2. Canvas Setup ---
    LW = 0.75
    fSz = (14, 7)
    fig = plt.figure(figsize=fSz)
    gs = gridspec.GridSpec(1, 1, hspace=0.05, wspace=0.05)
    ax = fig.add_subplot(gs[0, 0])
    
    # Plot single baseline observational stream
    ax.plot(base_ut_symh, base_dstD, label="SYM-H (Obs)", color='black', linewidth=2.5*LW, zorder=2)

    # Track absolute timestamp bounds across all directories
    global_xMaxS = np.array(base_ut_symh).min() # Seed boundary tracker
    global_xMinD = np.array(base_ut_symh).min()
    global_xMaxD = np.array(base_ut_symh).max()

    # Colors palette cycle for multiple run variations
    colors = plt.cm.tab10(np.linspace(0, 1, 10))

    # --- 3. Process & Plot Loop for Runs ---
    for idx, d in enumerate(dirs):
        fvolt = os.path.join(d, ftag + ".volt.h5")
        if not os.path.exists(fvolt):
            print(f"Skipping missing simulation output run file: {fvolt}")
            continue

        BSDst  = kaiH5.getTs(fvolt, sIds=None, aID="BSDst")
        MJD    = kaiH5.getTs(fvolt, sIds=None, aID="MJD")
        
        if doDPS:
            DPSDst = kaiH5.getTs(fvolt, sIds=None, aID="DPSDst")
            
        I = np.isinf(MJD)
        MJD0 = MJD[~I].min() - 1
        MJD[I] = MJD0

        UT = Time(MJD, format='mjd').isot
        ut = [datetime.datetime.strptime(UT[n], isotfmt) for n in range(len(UT))]
        
        current_iMax = min(len(ut) - 1, iMax) if iMax != -1 else len(ut) - 1

        # Drop step artifacts
        deldt = []
        for it in range(current_iMax, 1, -1):
            dt = ut[it] - ut[it-1]
            if dt.total_seconds() < 2.:
                deldt.append(it)    

        BSDst = np.delete(BSDst, deldt)
        ut = np.delete(ut, deldt)
        
        # Track layout boundaries dynamically
        if len(ut) > 0:
            global_xMaxS = max(global_xMaxS, np.array(ut).max())

        # Alternate line styling if you have many tracks
        color = colors[idx % 10]
        ax.plot(ut, BSDst, label=f"Biot-Savart ({labels[idx]})", color=color, linewidth=LW)
        
        if doDPS:
            ax.plot(ut, np.delete(DPSDst, deldt), label=f"DPS ({labels[idx]})", 
                    color=color, linestyle="--", linewidth=LW)

    # --- 4. Final Formatting ---
    ax.legend(loc='upper right', fontsize="small", ncol=2)
    ax.axhline(color='magenta', linewidth=0.5*LW)
    ax.xaxis_date()
    xfmt = dates.DateFormatter(utfmt)
    ax.set_ylabel("Dst [nT]")
    ax.xaxis.set_major_formatter(xfmt)
    
    # Bounds logic utilizing combined tracks
    if global_xMaxD > global_xMaxS:
        xMax = min(global_xMaxS + datetime.timedelta(hours=tpad), global_xMaxD)
    else:
        xMax = global_xMaxS

    ax.set_xlim(global_xMinD, xMax)
    kv.savePic("qkdstpic_compare.png")
    print("Comparison plot saved to 'qkdstpic_compare.png'")

if __name__ == "__main__":
    main()