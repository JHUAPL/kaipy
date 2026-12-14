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
    parser.add_argument('--trange', type=str, nargs='+', default=['full'], metavar='TRANGE',
                        help="Time range to plot, one of:\n"
                             "  full       : SYM-H start to the last simulation time plus -tpad (default)\n"
                             "  common     : truncate to the span where all simulation runs have data\n"
                             "  START END  : user-specified UT range in ISO format, e.g.\n"
                             "               2024-05-10T12:00 2024-05-11T06:00")

    return parser

def parse_trange(parser, trange):
    """Validate --trange, returning 'common', 'full', or a (start, end) datetime tuple."""
    if len(trange) == 1 and trange[0] in ("common", "full"):
        return trange[0]
    if len(trange) == 2:
        try:
            tstart, tend = (datetime.datetime.fromisoformat(t) for t in trange)
        except ValueError as e:
            parser.error(f"--trange: could not parse time ({e}), use ISO format e.g. 2024-05-10T12:00")
        if tstart >= tend:
            parser.error(f"--trange: START ({tstart}) must be before END ({tend})")
        return (tstart, tend)
    parser.error("--trange expects 'common', 'full', or two times START END")

def main():
    iMax = -1
    parser = create_command_line_parser()
    args = parser.parse_args()
    trange = parse_trange(parser, args.trange)
    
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

    # --- 2. Load Simulation Runs ---
    runs = []
    for idx, d in enumerate(dirs):
        fvolt = os.path.join(d, ftag + ".volt.h5")
        if not os.path.exists(fvolt):
            print(f"Skipping missing simulation output run file: {fvolt}")
            continue

        BSDst  = kaiH5.getTs(fvolt, sIds=None, aID="BSDst")
        MJD    = kaiH5.getTs(fvolt, sIds=None, aID="MJD")
        DPSDst = kaiH5.getTs(fvolt, sIds=None, aID="DPSDst") if doDPS else None
            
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
        if doDPS:
            DPSDst = np.delete(DPSDst, deldt)

        if len(ut) > 0:
            runs.append({'label': labels[idx], 'color': idx % 10, 'ut': ut, 'BSDst': BSDst, 'DPSDst': DPSDst})

    if not runs:
        raise SystemExit("No simulation output found in any of the given directories.")

    # --- 3. Time Range ---
    base_ut_symh = np.asarray(base_ut_symh)
    base_dstD = np.asarray(base_dstD)
    starts = [r['ut'].min() for r in runs]
    ends = [r['ut'].max() for r in runs]
    if trange == "full":
        # Observations start through the last simulation time, padded by tpad if SYM-H extends further
        xMin = base_ut_symh.min()
        xMaxS, xMaxD = max(ends), base_ut_symh.max()
        xMax = min(xMaxS + datetime.timedelta(hours=tpad), xMaxD) if xMaxD > xMaxS else xMaxS
    elif trange == "common":
        xMin, xMax = max(starts), min(ends)
        if xMin > xMax:
            raise SystemExit("Runs have no overlapping time range, try --trange full.")
    else:
        xMin, xMax = trange

    # Truncate observations and runs to the plotted window so y-limits reflect only plotted data
    if trange != "full":
        I = (base_ut_symh >= xMin) & (base_ut_symh <= xMax)
        base_ut_symh, base_dstD = base_ut_symh[I], base_dstD[I]
        for r in runs:
            I = (r['ut'] >= xMin) & (r['ut'] <= xMax)
            if not I.any():
                print(f"WARNING: {r['label']} has no data between {xMin} and {xMax}")
            r['ut'], r['BSDst'] = r['ut'][I], r['BSDst'][I]
            if doDPS:
                r['DPSDst'] = r['DPSDst'][I]

    # --- 4. Canvas Setup & Plotting ---
    LW = 0.75
    fSz = (14, 7)
    fig = plt.figure(figsize=fSz)
    gs = gridspec.GridSpec(1, 1, hspace=0.05, wspace=0.05)
    ax = fig.add_subplot(gs[0, 0])
    
    # Plot single baseline observational stream
    ax.plot(base_ut_symh, base_dstD, label="SYM-H (Obs)", color='black', linewidth=2.5*LW, zorder=2)

    # Colors palette cycle for multiple run variations
    colors = plt.cm.tab10(np.linspace(0, 1, 10))

    for r in runs:
        color = colors[r['color']]
        ax.plot(r['ut'], r['BSDst'], label=f"Biot-Savart ({r['label']})", color=color, linewidth=LW)
        
        if doDPS:
            ax.plot(r['ut'], r['DPSDst'], label=f"DPS ({r['label']})", 
                    color=color, linestyle="--", linewidth=LW)

    # --- 5. Final Formatting ---
    ax.legend(loc='upper right', fontsize="small", ncol=2)
    ax.axhline(color='magenta', linewidth=0.5*LW)
    ax.xaxis_date()
    xfmt = dates.DateFormatter(utfmt)
    ax.set_ylabel("Dst [nT]")
    ax.xaxis.set_major_formatter(xfmt)
    
    ax.set_xlim(xMin, xMax)
    kv.savePic("qkdstpic_compare.png")
    print("Comparison plot saved to 'qkdstpic_compare.png'")

if __name__ == "__main__":
    main()