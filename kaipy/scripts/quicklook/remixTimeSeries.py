#!/usr/bin/env python
#
# remixTimeSeries.py
#
# Description:
# ------------
#   Generates summary time series plots of global ionospheric parameters from REMIX output,
#   including cross polar cap potential (CPCP), hemispheric power (HP), integrated positive
#   field-aligned current (FAC), and Joule heating (JH) for both hemispheres. Outputs include a PNG image, a Python
#   pickle file, and an HDF5 file containing the computed time series data.
#
# Usage:
# ------
#   python remixTimeSeries.py [-id msphere] [-path .]
#
#   See --help for all options.
#
# Example:
# --------
#   python remixTimeSeries.py -id geospace -path /path/to/remix/files
#
# Authors:
# --------
#   Michael Wiltberger (wiltbemj@ucar.edu)
#   Kevin Pham (phamkh@ucar.edu)
#

# Standard Python imports
import sys
import os
import argparse
import pickle
from argparse import RawTextHelpFormatter
from functools import partial
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

# Numpy and matplotlib
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# Kaipy and related
import h5py
import kaipy.kaiH5 as kaiH5
import kaipy.remix.remix as remix
import kaipy.kaiViz as kv
from kaipy.kaiTools import MJD2UT
from kaipy.scripts.quicklook._mp_utils import allocated_cpu_count

def create_command_line_parser():
    """Create the command-line argument parser.

    Returns:
        argparse.ArgumentParser: Command-line argument parser for this script.
    """
    #Defaults
    MainS = """Creates a summary plot of global ionospheric paramters including
    CPCP, HP, FAC, JH.  Creates a PNG image file, python pickle file as well as a HDF5 file with the data.
    """

    ftag = 'msphere'
    ptag = '.'
    parser = argparse.ArgumentParser(description=MainS,
        formatter_class=RawTextHelpFormatter)
    parser.add_argument('-id',type=str,metavar='runid',default=ftag,
        help='RunID of data (default: %(default)s)')
    parser.add_argument('-path',type=str,metavar='path',default=ptag,
        help='Path to directory containing REMIX files (default: %(default)s)')
    parser.add_argument('--ncpus',type=int,metavar='ncpus',default=4,
        help='Maximum number of worker processes, capped at the CPUs available (default: %(default)s)')

    return parser

def process_id(remixFile, Id, areaMixGrid):
    """
    Process a single time step for both hemispheres.

    Args:
        remixFile (str): Path to the remix HDF5 file.
        Id (int): Time step identifier.
        areaMixGrid (np.ndarray): Area grid for integration.

    Returns:
        tuple: (Id, {hemi: (cpcp_val, ipfac_val, hp_val, jh_val)})
    """
    # Load the remix data for this time step (read once, used for both
    # hemispheres; 'pot' holds everything needed below)
    ion = remix.remix(remixFile, Id)
    vals = {}
    for hemi in ('NORTH', 'SOUTH'):
        ion.init_vars(hemi, sliced='pot')

        # Cross polar cap potential (CPCP)
        pot = ion.variables['potential']['data']
        cpcp_val = np.max(pot) - np.min(pot)

        # Integrated Positive Field-Aligned Current (FAC)
        fac = np.clip(ion.variables['current']['data'], 0.0, None)  # upward FAC only
        ipfac_val = (areaMixGrid * fac).sum() / 1.0e12  # Convert to MA

        # Hemispheric Power (HP)
        flux = ion.variables['flux']['data']
        energy = ion.variables['energy']['data']
        hp_val = (areaMixGrid * energy * flux).sum() * 1.6e-21  # Convert to GW

        # Joule Heating (JH), SigmaP * E^2 integrated over the hemisphere
        jh_val = (areaMixGrid * ion.joule()).sum() / 1.0e9  # W/m^2 -> GW

        vals[hemi] = (cpcp_val, ipfac_val, hp_val, jh_val)

    return Id, vals

def main():
    # Parse command-line arguments
    parser = create_command_line_parser()
    args = parser.parse_args()

    # Build the path to the remix HDF5 file
    remixFile = os.path.join(args.path, args.id + '.mix.h5')
    assert(os.path.isfile(remixFile))

    # Get the available time steps and their MJD times
    nsteps, sIds = kaiH5.cntSteps(remixFile)
    mjd = kaiH5.getTs(remixFile, sIds, aID='MJD')
    utall = MJD2UT(mjd)  # Convert MJD to UT for plotting

    # Prepare dictionaries to store time series data for both hemispheres
    hemispheres = ('NORTH', 'SOUTH')
    cpcp = {'NORTH': [], 'SOUTH': []}
    hp = {'NORTH': [], 'SOUTH': []}
    ipfac = {'NORTH': [], 'SOUTH': []}
    jh = {'NORTH': [], 'SOUTH': []}

    # Read the data and calculate the integrated quantities for each hemisphere
    ri = 6500.0e3  # Earth's radius in meters
    # Grid info (the same grid for every step and both hemispheres)
    ion = remix.remix(remixFile, sIds.min())
    x = ion.ion['X']
    y = ion.ion['Y']
    areaMixGrid = ion.calcFaceAreas(x, y) * ri * ri  # Area grid for integration

    # Use a process pool to parallelize the calculation over all time steps
    with ProcessPoolExecutor(max_workers=max(1, min(args.ncpus, allocated_cpu_count()))) as executor:
        futures = []
        for Id in sorted(sIds):
            # Submit each time step for processing
            futures.append(executor.submit(process_id, remixFile, Id, areaMixGrid))

        results = []
        # Collect results as they complete, with a progress bar
        for future in tqdm(as_completed(futures), total=len(futures), desc='Processing'):
            results.append(future.result())  # result is (Id, {hemi: (cpcp, ipfac, hp, jh)})

        # Sort results by Id to maintain time order
        results.sort(key=lambda x: x[0])

        # Unpack results into the dictionaries
        for Id_val, vals in results:
            for hemi in hemispheres:
                cpcp_val, ipfac_val, hp_val, jh_val = vals[hemi]
                cpcp[hemi].append(cpcp_val)
                ipfac[hemi].append(ipfac_val)
                hp[hemi].append(hp_val)
                jh[hemi].append(jh_val)

    # Add units and names for plotting and saving
    cpcp['units'] = 'kV'
    cpcp['name'] = r'$\Phi$'
    hp['units'] = 'GW'
    hp['name'] = 'HP'
    ipfac['units'] = 'MA'
    ipfac['name'] = 'FAC'
    jh['units'] = 'GW'
    jh['name'] = 'JH'

    # Plot the time series for CPCP, FAC, HP, and JH
    figsize = (10, 12)
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(4, 1)
    Ax1 = fig.add_subplot(gs[0, 0])
    Ax2 = fig.add_subplot(gs[1, 0], sharex=Ax1)
    Ax3 = fig.add_subplot(gs[2, 0], sharex=Ax1)
    Ax4 = fig.add_subplot(gs[3, 0], sharex=Ax1)

    # Plot CPCP for both hemispheres
    Ax1.plot(utall[1:], cpcp['NORTH'][1:])
    Ax1.plot(utall[1:], cpcp['SOUTH'][1:])
    kv.SetAxLabs(Ax1, None, cpcp['name'] + ' [' + cpcp['units'] + ']')

    # Plot FAC for both hemispheres
    Ax2.plot(utall[1:], ipfac['NORTH'][1:])
    Ax2.plot(utall[1:], ipfac['SOUTH'][1:])
    kv.SetAxLabs(Ax2, None, ipfac['name'] + ' [' + ipfac['units'] + ']', doLeft=False)

    # Plot HP for both hemispheres
    Ax3.plot(utall[1:], hp['NORTH'][1:])
    Ax3.plot(utall[1:], hp['SOUTH'][1:])
    kv.SetAxLabs(Ax3, None, hp['name'] + ' [' + hp['units'] + ']')

    # Plot JH for both hemispheres
    Ax4.plot(utall[1:], jh['NORTH'][1:])
    Ax4.plot(utall[1:], jh['SOUTH'][1:])
    kv.SetAxLabs(Ax4, "UT", jh['name'] + ' [' + jh['units'] + ']', doLeft=False)
    kv.SetAxDate(Ax4)

    # Add legend and title
    Ax1.legend(hemispheres, loc='best')
    Ax1.set_title(remixFile)
    plt.subplots_adjust(hspace=0)

    # Save the figure as a PNG file
    fn = os.path.join(args.path, 'remixTimeSeries.png')
    kv.savePic(fn)

    # Save the results to a Python pickle file
    # JH is appended last so the first four entries keep their original layout
    fn = os.path.join(args.path, 'remixTimeSeries.pkl')
    fh = open(fn, 'wb')
    pickle.dump([cpcp, ipfac, hp, utall, jh], fh)
    fh.close()

    # Save the results to an HDF5 file
    with h5py.File(os.path.join(args.path, 'remixTimeSeries.h5'), 'w') as f:
        dset = f.create_dataset('MJD', data=mjd)
        for hemi in hemispheres:
            dset = f.create_dataset('cpcp' + hemi, data=cpcp[hemi])
            dset.attrs['units'] = cpcp['units']
            dset.attrs['name'] = cpcp['name']
            dset = f.create_dataset('hp' + hemi, data=hp[hemi])
            dset.attrs['units'] = hp['units']
            dset.attrs['name'] = hp['name']
            dset = f.create_dataset('ipfac' + hemi, data=ipfac[hemi])
            dset.attrs['units'] = ipfac['units']
            dset.attrs['name'] = ipfac['name']
            dset = f.create_dataset('jh' + hemi, data=jh[hemi])
            dset.attrs['units'] = jh['units']
            dset.attrs['name'] = jh['name']


if __name__ == "__main__":
    main()


