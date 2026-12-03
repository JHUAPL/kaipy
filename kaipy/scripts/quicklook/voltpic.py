#!/usr/bin/env python


"""Create north and south ionosphere plots from the split-apart Voltron
(Volt + DK) output files.

Author
------
Kareem Sorathia (kareem.sorathia@jhuapl.edu)
Eric Winter (eric.winter@jhuapl.edu)

This is the split-Voltron analog of mixpic.py: instead of reading potential,
field-aligned current, conductance, and precipitation all out of a single
legacy REMIX file (<runid>.mix.h5), it reads the electrostatic potential and
field-aligned current out of <runid>.volt.h5 (kaipy.remix.volt) and the
ionospheric conductance/precipitation out of <runid>.dk.h5 (kaipy.remix.dk).

Example PBS script to use multiprocessing to make a video on Lou Data Analysis Nodes:

#!/bin/bash
#PBS -N VoltVid
#PBS -j oe
#PBS -lselect=1:ncpus=36:mem=750GB
#PBS -lwalltime=2:00:00
#PBS -q ldan
#PBS -W group_list=s2521
export RUNID=“geospace”
# load modules and set python environment
source ~/.bashrc
setPy
cd $PBS_O_WORKDIR
voltpic.py -id $RUNID --vid -ncpus 36

"""


# Import standard modules.
import argparse
import gc
import sys
import os
import re

# Import supplemental modules.
from astropy.time import Time
import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import h5py as h5
import tqdm
from alive_progress import alive_it
from multiprocessing import Pool
import multiprocessing

# Import project-specific modules.
import kaipy.cdaweb_utils as cdaweb_utils
import kaipy.kaiH5 as kaiH5
import kaipy.kaiTools as ktools
import kaipy.remix.volt as volt
import kaipy.remix.dk as dk
import kaipy.kaiViz as kv
import kaipy.kdefs as kd
from kaipy.scripts.quicklook._mp_utils import allocated_cpu_count, estimate_safe_ncpus, imap_unordered_with_timeout


# Program constants and defaults

# Program description.
description = """Creates simple multi-panel ionosphere figure for a split-apart Voltron run.
Top Row - FAC (with potential contours overplotted, from Volt), Pedersen and Hall Conductances (from DK)
Bottom Row - Joule heating rate (from DK), particle energy and energy flux (from DK)
"""

# Default identifier for results to read.
default_runid = "msphere"

# Plot the last step by default.
default_step = -1

# Color to use for magnetic footprint positions.
FOOTPRINT_COLOR = 'red'


def list_step_ids_from_h5(h5file):
    """Return sorted integer Step IDs present as groups named 'Step#<id>'."""
    step_ids = []
    with h5.File(h5file, 'r') as f:
        for key in f.keys():
            m = re.fullmatch(r'Step#(\d+)', key)
            if m:
                step_ids.append(int(m.group(1)))
    return sorted(step_ids)


def create_command_line_parser():
    """
    Create the command-line argument parser.

    Returns:
        parser (argparse.ArgumentParser): Command-line argument parser for this script.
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
        "-id", type=str, metavar="runid", default=default_runid,
        help="Run ID of data (default: %(default)s)"
    )
    parser.add_argument(
        "-n", type=int, metavar="step", default=default_step,
        help="Time slice to plot (default: %(default)s)"
    )
    parser.add_argument(
        '-nflux', action='store_true', default=False,
        help="Show number flux instead of joule heating (default: %(default)s)"
    )
    parser.add_argument(
        '-MNDF', action='store_true', default=False,
        help="Show mono-diffuse energy/flux/eflux in linear/log green/blue colormap, using dk.h5's "
             "'Auroral type' field as the mono(>2)/diffuse(<=2) discriminant (default: %(default)s)"
    )
    parser.add_argument(
        '-cstep', type=float, metavar="cstep", default=15.,
        help="Spacing in kV between overplotted potential contours; symmetric about zero but "
             "offset by half a step so no level falls exactly at zero, and doubled automatically "
             "if the potential is unusually large so contours don't pile up. Raise or lower this "
             "depending on activity level (default: %(default)s)"
    )
    parser.add_argument(
        '-minlat', type=float, metavar="minlat", default=45.,
        help="Lowest latitude (in degrees) to show in each polar plot (default: %(default)s)"
    )
    parser.add_argument(
        '-print', action='store_true', default=False,
        help="Print list of all steps and time labels, then exit (default: %(default)s)"
    )
    parser.add_argument(
        "--spacecraft", type=str, metavar="spacecraft", default=None,
        help="Names of spacecraft to plot magnetic footprints, separated by commas (default: %(default)s)"
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", default=False,
        help="Print verbose output (default: %(default)s)."
    )
    parser.add_argument(
        '-vid', action='store_true', default=False,
        help="Make a video and store in voltVid directory (default: %(default)s)"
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
    return parser


def makePlot(i, voltFile, dkFile, nStp, args, varDict):
    debug = args.debug
    do_nflux = args.nflux
    do_mndf = args.MNDF
    cstep = args.cstep
    minlat = args.minlat
    spacecraft = args.spacecraft
    verbose = args.verbose
    do_vid = args.vid
    do_overwrite = args.overwrite
    do_hash = not args.nohash

    # Extract missing variables from varDict
    branch = varDict.get('branch', 'unknown')
    githash = varDict.get('githash', 'unknown')
    n_pad = varDict.get('n_pad', 6)
    outDir = varDict.get('outDir', 'voltVid')

    # Init figure
    fig = plt.figure(figsize=(12, 7.5))

    with h5.File(voltFile, 'r') as f5:
        foundT = f5['Step#' + str(nStp)].attrs['MJD']
    if debug:
        print("foundT = %s" % foundT)
    utS = ktools.MJD2UT(foundT)
    if debug:
        print("utS = %s" % utS)

    # If both N and S files exist, skip it
    if do_vid:
        filenameN = "{}.{:0>{n}d}.png".format("volt_n", i, n=n_pad)
        outPathN = os.path.join(outDir, filenameN)
        filenameS = "{}.{:0>{n}d}.png".format("volt_s", i, n=n_pad)
        outPathS = os.path.join(outDir, filenameS)
        if not do_overwrite and os.path.exists(outPathN) and os.path.exists(outPathS):
            return

    # Read the data into the volt (potential/FAC) and dk (conductance/precip) objects.
    voltIon = volt.volt(voltFile, nStp)
    dkIon = dk.dk(dkFile, nStp)

    # Load only the fields this invocation will actually plot, e.g. skip
    # DK's 'Potential' (only needed to compute 'joule') when -nflux selects
    # 'flux' instead. Anything left out is still available on demand if
    # touched later (see volt.volt._ensure_var / dk.dk._ensure_var).
    volt_vars = ['current', 'potential']
    dk_vars = ['sigmap', 'sigmah', 'energy', 'eflux', 'flux' if do_nflux else 'joule']
    if do_mndf:
        dk_vars.append('amtype')

    # Load this Step's global (both-hemisphere) data once; hemisphere
    # slicing (a cheap view/flip, not a re-read) happens per hemisphere
    # below, right before plotting each panel set.
    voltIon.init_vars(variables=volt_vars)
    dkIon.init_vars(variables=dk_vars)
    if debug:
        print("voltIon = %s" % voltIon)
        print("dkIon = %s" % dkIon)

    for h in ['NORTH', 'SOUTH']:
        if h == 'NORTH':
            hemi = 'n'
        if h == 'SOUTH':
            hemi = 's'

        if do_vid:
            filename = "{}.{:0>{n}d}.png".format("volt_" + hemi, i, n=n_pad)
            outPath = os.path.join(outDir, filename)
        else:
            outPath = "volt_" + hemi + ".png"

        # Skip this file if it already exists and we're not supposed to overwrite
        if not do_overwrite and os.path.exists(outPath) and do_vid:
            continue

        plt.clf()

        # Add a label.
        plt.figtext(
            0.5, 0.94, 'VOLT (' + h + ')\n' + Time(foundT, format='mjd').iso,
            fontsize=12, multialignment='center', horizontalalignment='center'
        )

        # Slice the preloaded global datasets for this hemisphere.
        voltIon.set_hemisphere(h)
        dkIon.set_hemisphere(h)

        # Create the plot layout for the current hemisphere.
        gs = gridspec.GridSpec(
            2, 3, figure=fig, left=0.03, right=0.97, top=0.9, bottom=0.03
        )

        # Create the individual plots for the current hemisphere.
        axs = [None] * 6
        axs[0] = voltIon.plot('current', gs=gs[0, 0], contour_step=cstep, min_lat=minlat)
        axs[1] = dkIon.plot('sigmap', gs=gs[0, 1], min_lat=minlat)
        axs[2] = dkIon.plot('sigmah', gs=gs[0, 2], min_lat=minlat)
        if do_nflux:
            axs[3] = dkIon.plot('flux', gs=gs[1, 0], doMNDF=do_mndf, min_lat=minlat)
        else:
            axs[3] = dkIon.plot('joule', gs=gs[1, 0], min_lat=minlat)
        axs[4] = dkIon.plot('energy', gs=gs[1, 1], doMNDF=do_mndf, min_lat=minlat)
        axs[5] = dkIon.plot('eflux', gs=gs[1, 2], doMNDF=do_mndf, min_lat=minlat)

        # If requested, plot the magnetic footprints for the specified
        # spacecraft.
        if spacecraft:
            for sc in spacecraft:
                if verbose:
                    print("Overplotting %s magnetic footprint for %s." % (h, sc))

                # Fetch the footprint position for this hemisphere.
                if h.lower() == 'north':
                    fp_lat, fp_lon = cdaweb_utils.fetch_satellite_magnetic_northern_footprint_position(
                        sc, utS
                    )
                else:
                    fp_lat, fp_lon = cdaweb_utils.fetch_satellite_magnetic_southern_footprint_position(
                        sc, utS
                    )
                if debug:
                    print("fp_lat, fp_lon = %s, %s" % (fp_lat, fp_lon))

                # Skip if no footprint found.
                if fp_lat is None:
                    print("No %s footprint found for spacecraft %s." % (h, sc))
                    continue

                # The footprint locations are in geographic (GEO) coordinates.
                # They must be converted to Solar Magnetic (SM) coordinates
                # for plotting.

                # Convert the footprint position to the coordinate system used
                # by these plots, which show contours at the surface of the
                # ionosphere, about 122 km above the surface of the Earth.
                # Note that this adjustment assumes the field lines impinging
                # on the magnetic footprint descend vertically at the
                # footprint point, which is not technically accurate.
                fp_lat_rad = np.radians(fp_lat)
                fp_lon_rad = np.radians(fp_lon)
                fp_x = np.cos(fp_lat_rad) * np.cos(fp_lon_rad)
                fp_y = np.cos(fp_lat_rad) * np.sin(fp_lon_rad)
                fp_theta = np.arctan2(fp_y, fp_x)  # [-pi, pi]
                fp_r = np.sqrt(fp_x ** 2 + fp_y ** 2)

                # Plot a labelled dot at the location of each footprint.
                for ax in axs:
                    ax.plot(fp_theta, fp_r, 'o', c=FOOTPRINT_COLOR)
                    ax.text(fp_theta, fp_r, sc)

        # Add Branch and Hash info
        if do_hash:
            fig.text(0.1, 0.95, f"branch/commit: {branch}/{githash}", fontsize=6)

        # Save to file
        kv.savePic(outPath)

    # Release cached Step datasets after both hemispheres are done.
    voltIon.ion.clear_cache()
    dkIon.ion.clear_cache()

    plt.close('all')  # close all figures, not just the current one
    gc.collect()      # free large arrays before worker process exits
    return 1


def makePlot_wrapper(args_tuple):
    return makePlot(*args_tuple)


def main():
    """Plot volt/dk ionosphere data, either a single time step or as a movie"""

    # Set up the command-line parser.
    parser = create_command_line_parser()

    # Parse the command-line arguments.
    args = parser.parse_args()
    debug = args.debug
    runid = args.id
    nStp = args.n
    do_print = args.print
    spacecraft = args.spacecraft
    do_vid = args.vid
    do_hash = not args.nohash
    ncpus = args.ncpus

    if debug:
        print("args = %s" % args)

    # Construct the names of the Volt and DK results files.
    voltFile = runid + '.volt.h5'
    dkFile = runid + '.dk.h5'
    if debug:
        print("voltFile = %s" % voltFile)
        print("dkFile = %s" % dkFile)

    # Get branch/hash info
    branch = 'unknown'
    githash = 'unknown'
    if do_hash:
        branch = kaiH5.GetBranch(voltFile)
        githash = kaiH5.GetHash(voltFile)
        if debug:
            print(f'branch/commit: {branch}/{githash}')

    # Split the original string into a list of spacecraft IDs.
    if spacecraft:
        spacecraft = spacecraft.split(',')
        if debug:
            print("spacecraft = %s" % spacecraft)

    # Enumerate real Step groups in each file and use only the overlap
    # interval: [max(start step), min(end step)]. Within that interval,
    # keep only steps that exist in both files.
    sIdsVolt = list_step_ids_from_h5(voltFile)
    sIdsDK = list_step_ids_from_h5(dkFile)
    if not sIdsVolt:
        raise TypeError(f"No Step# groups found in {voltFile}!")
    if not sIdsDK:
        raise TypeError(f"No Step# groups found in {dkFile}!")

    overlap_start = max(sIdsVolt[0], sIdsDK[0])
    overlap_end = min(sIdsVolt[-1], sIdsDK[-1])
    if overlap_start > overlap_end:
        raise TypeError(
            "No overlapping step interval between %s and %s "
            "(volt range: %d-%d, dk range: %d-%d)!" % (
                voltFile, dkFile, sIdsVolt[0], sIdsVolt[-1], sIdsDK[0], sIdsDK[-1]
            )
        )

    overlap_range = set(range(overlap_start, overlap_end + 1))
    sIds = sorted((set(sIdsVolt) & set(sIdsDK)) & overlap_range)
    if not sIds:
        raise TypeError(
            "No common steps found in overlap interval %d-%d between %s and %s!" % (
                overlap_start, overlap_end, voltFile, dkFile
            )
        )
    if set(sIdsVolt) != set(sIdsDK):
        print(
            "Warning: step IDs in %s and %s do not fully match; using %d common steps "
            "within overlap interval [%d, %d]." % (
                voltFile, dkFile, len(sIds), overlap_start, overlap_end
            )
        )
    nsteps = len(sIds)
    if debug:
        print("nsteps = %s" % nsteps)
        print("sIds = %s" % sIds)

    # Check that the requested step exists.
    if nStp >= 0 and nStp not in sIds:  # ANY nStp<0 gets last step.
        raise TypeError(
            f"Step #{nStp} not available in common overlap range [{sIds[0]}, {sIds[-1]}] "
            f"between {voltFile} and {dkFile}!"
        )

    # Get the times from the result file.
    if do_print:
        T = kaiH5.getTs(voltFile, sIds, aID='MJD')
        if debug:
            print("T = %s" % T)
        for i, tt in enumerate(T):
            print('Step#%06d: ' % sorted(sIds)[i], Time(tt, format='mjd').iso)
        sys.exit(0)

    # Create the plots in a memory buffer.
    mpl.use('Agg')

    # Set global plot font options.
    mpl.rc('mathtext', fontset='stixsans', default='regular')
    mpl.rc('font', size=10)

    if not do_vid:  # Then we are making a single image, keep original functionality
        # Find the time for the specified step.
        if nStp == -1:
            # Take the last step.
            nStp = sorted(sIds)[-1]
        if debug:
            print("nStp = %s" % nStp)
        varDict = {
            'branch': branch,
            'githash': githash,
            'n_pad': 0,
            'outDir': 'volt'
        }
        makePlot(nStp, voltFile, dkFile, nStp, args, varDict)

    else:  # Then we make a video, i.e. series of images saved to voltVid
        outDir = 'voltVid'
        kaiH5.CheckDirOrMake(outDir)

        # How many 0's do we need for filenames?
        n_pad = int(np.log10((len(sIds)))) + 1

        if ncpus == 1:
            for i, nStp in enumerate(alive_it(sIds, length=kd.barLen, bar=kd.barDef)):
                varDict = {
                    'branch': branch,
                    'githash': githash,
                    'n_pad': n_pad,
                    'outDir': outDir
                }
                makePlot(i, voltFile, dkFile, nStp, args, varDict)
        else:
            varDict = {
                'branch': branch,
                'githash': githash,
                'n_pad': n_pad,
                'outDir': outDir
            }
            # Make list of parallel arguments
            ag = [(i, voltFile, dkFile, nStp, args, varDict) for i, nStp in enumerate(sIds)]
            # Cap at 2x this job's CPU affinity mask (the real allocation
            # on whatever node it landed on -- see allocated_cpu_count's
            # docstring). Empirically profiled (via raijupic.py) on a real
            # 5640-frame run: 2x was mildly faster than 1x (8.20 vs 7.69
            # it/s) and 4x showed no further benefit (7.79 it/s), so 2x is
            # kept for a little headroom rather than pushing higher. The
            # memory-based cap is disabled for now -- re-enable
            # (uncomment) if this causes OOM/hangs.
            ncpus = min(int(ncpus), allocated_cpu_count() * 2)
            # ncpus = estimate_safe_ncpus(ncpus, dkFile)
            print('Doing multithreading on', ncpus, 'threads')
            with Pool(processes=ncpus, maxtasksperchild=1) as pool:
                try:
                    for f in tqdm.tqdm(imap_unordered_with_timeout(pool, makePlot_wrapper, ag), total=len(ag)):
                        f  # No need for f.result(), just iterate to trigger exceptions
                except multiprocessing.TimeoutError:
                    print(
                        "A worker did not return a result in time -- it was likely "
                        "killed (e.g. out of memory) partway through a frame. Try "
                        "again with a lower -ncpus. Terminating worker pool..."
                    )
                    pool.terminate()
                    pool.join()
                    raise
                except Exception as e:
                    print(f"Error in worker process: {e}")
                    pool.terminate()
                    pool.join()
                    raise  # Optionally re-raise to stop the script
                # All results collected — terminate immediately instead of pool.close()+join().
                # With maxtasksperchild=1, each worker exits after 1 task; waiting for graceful
                # Python interpreter shutdown (h5py/matplotlib atexit handlers) across hundreds
                # of workers causes the post-tqdm hang. terminate() kills them instantly.
                pool.terminate()

            print("Done making all the images. Go to voltVid folder")


if __name__ == "__main__":
    main()
