#!/usr/bin/env python

"""This script checks the run for satellites with data available and sets up PBS job scripts for running interpolation in parallel."""

# Standard modules
import sys
import os
import glob
import argparse
import subprocess
import time
from argparse import RawTextHelpFormatter

# Third-party modules
import numpy as np

# Kaipy modules
from   astropy.time import Time
import h5py
import kaipy.kaiH5 as kaiH5
import kaipy.kaiViz as kv
import kaipy.kaiTools as kaiTools
import kaipy.kaijson as kj
import kaipy.satcomp.scutils as scutils
import spacepy.datamodel as dm


def create_command_line_parser():
    """Create the command-line argument parser.

    Returns:
        argparse.ArgumentParser: Command-line argument parser for this script.
    """
    parser = argparse.ArgumentParser(
        description="Checks the run for satellites with data available and sets up PBS job scripts for running interpolation in parallel.",
        formatter_class=RawTextHelpFormatter
    )
    parser.add_argument('-id', type=str, metavar='runid', default='msphere',
                        help='RunID of data (default: %(default)s)')
    parser.add_argument('-path', type=str, metavar='path', default='.',
                        help='Path to directory containing files (default: %(default)s)')
    parser.add_argument('-satId', type=str, metavar='Satellite Id',
                        default=None, help='Name of Satellite to compare')
    parser.add_argument('-cmd', type=str, metavar='command', default=None,
                        help='Full path to sctrack.x command')
    parser.add_argument('-acct', type=str, metavar='acct', default=None,
                        help='Account number to use in PBS script')
    parser.add_argument('--keep', action='store_true',
                        help='Keep intermediate files')
    return parser


def main():
    parser = create_command_line_parser()
    args = parser.parse_args()

    fdir = args.path
    ftag = args.id
    cmd = args.cmd
    scRequested = args.satId
    keep = args.keep
    acct = args.acct

    if None == acct:
        acct = os.getenv('DAV_PROJECT')
        if None == acct:
            print('Must input a valid account to charge, use -acct flag')
            sys.exit()

    if fdir == '.':
        fdir = os.getcwd()

    if None == cmd:
        my_env = os.environ.copy()
        cmd = os.path.join(os.getenv('KAIJUDIR'),'build','bin','sctrack.x')
    if not (os.path.isfile(cmd) and os.access(cmd, os.X_OK)):
        print(cmd,'either not found or not executable')
        sys.exit()

    scIds = scutils.getScIds()

    #print(cmddir)
    #print('Extracting GAMERA data along',scId, 'trajectory')
    #cmd = "/Users/wiltbemj/src/kaiju/build/bin/sctrack.x"
    #Pull the timestep information from the magnetosphere files
    (fname,isMPI,Ri,Rj,Rk) = kaiTools.getRunInfo(fdir,ftag)
    nsteps,sIds=kaiH5.cntSteps(fname)
    gamMJD=kaiH5.getTs(fname,sIds,aID='MJD')
    gamT=kaiH5.getTs(fname,sIds,aID='time')
    gamUT = kaiTools.MJD2UT(gamMJD)
    ## Deal with startup by using the first non zero time as the inital
    ## MJD
    loc = np.argwhere(gamT > 0.0)[0][0]
    t0 = gamUT[loc]
    t1 = gamUT[-1]
    deltaT = np.round(gamT[loc+1]-gamT[loc])
    mjdFileStart = gamMJD[loc]
    secFileStart = gamT[loc]
    numPer = 3
    numSegments=int(np.floor(((t1-t0).total_seconds()/deltaT)/numPer))

    if None == scRequested:
        scToDo = scIds
    else:
        scToDo = []
        scToDo.append(scRequested)

    for scId in scToDo:
        print('Getting spacecraft data for', scId)
        status,data = scutils.getSatData(scIds[scId],
            t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
            t1.strftime("%Y-%m-%dT%H:%M:%SZ"),deltaT)

        if status['http']['status_code'] != 200 or data is None:
            print('No data available for', scId)
        else:
            print("Found data for", scId)
            expected = [
                os.path.join(fdir, f"{scId}.{seg:04d}.sc.h5")
                for seg in range(1, numSegments + 1)
            ]
            # If all segment files already exist, reuse them and skip PBS submission
            if all(os.path.exists(f) for f in expected):
                print("All segment files already exist for", scId, "- skipping PBS submission")
                sucess = True
                jobId = ["existing"]
                lockId = ["existing"]
            else:
                print("Creating input files for", scId)
                (scTrackName,xmlFileName,toRe) = scutils.createInputFiles(data,
                    scIds[scId],scId,mjdFileStart,secFileStart,
                    fdir,ftag,numSegments)
                print("Created input files for", scId, "with", numSegments, "segments")

                lockCmdName = os.path.join(fdir,'makeLock.sh')
                fLock = open(lockCmdName,'w')
                fLock.write("#!/bin/bash\ntouch $1")
                fLock.close()
                os.chmod(lockCmdName,0o775)
                pbsName = scutils.genSatCompPbsScript(scId,fdir,cmd,account=acct)
                pbsCmd = ['qsub','-J','1-'+str(numSegments),pbsName]
                results = subprocess.run(pbsCmd,capture_output=True)
                jobId = results.stdout.decode('utf-8').split('.')

                pbsLockName = scutils.genSatCompLockScript(scId,fdir,account=acct)
                pbsLockCmd = ['qsub','-W','depend=afterok:'+jobId[0],pbsLockName]
                results = subprocess.run(pbsLockCmd,capture_output=True)
                lockId = results.stdout.decode('utf-8').split('.')
                
                lockFileName = os.path.join(fdir,scId+'.lock')
                sucess = False
                for check in np.arange(360):
                    print("Check for the "+str(check)+"th time for PBS job completion for", scId)
                    if all(os.path.exists(f) for f in expected):
#                    if os.path.exists(lockFileName):
                        sucess = True 
                        break
                    time.sleep(60)
                if sucess:
                    print("Successfully completed PBS jobs for", scId)
                    
            if sucess:
                Re = 6380.0
                toRe = 1.0
                if 'UNITS' in data['Ephemeris'].attrs:
                    if "km" in data['Ephemeris'].attrs['UNITS']:
                        toRe = 1.0 / Re
                elif 'UNIT_PTR' in data['Ephemeris'].attrs:
                    if data[data['Ephemeris'].attrs['UNIT_PTR']][0]:
                        toRe = 1.0 / Re

                print("Merging files for", scId)
                h5name = scutils.mergeFiles(scId,fdir,numSegments)
                print("Merged files into", h5name)
                print("Adding GAMERA data to", h5name)
                scutils.addGAMERA(data,scIds[scId],h5name)
                print("GAMERA data added to", scId, "data structure")
                scutils.matchUnits(data)
                cdfname = os.path.join(fdir, scId + '.comp.cdf')
                if os.path.exists(cdfname):
                    print('Deleting %s' % cdfname)
                    os.system('rm %s' % cdfname)
                print('Creating CDF file',cdfname,'with',scId,'and GAMERA data')
                dm.toCDF(cdfname,data)
                plotname = os.path.join(fdir,scId+'.png')
                print('Plotting results to',plotname)
                kv.compPlot(plotname,scId,data)
                print('Computing Errors')
                errname = os.path.join(fdir,scId+'-error.txt')
                scutils.errorReport(errname,scId,data)
                plotname = os.path.join(fdir,scId+'-traj.png')
                print('Plotting trajectory to',plotname)
                kv.trajPlot(plotname,scId,data,toRe)
                if not keep:
                    h5parts = glob.glob(os.path.join(fdir,scId)+'.*.sc.h5')
                    for file in h5parts:
                        os.remove(file)
                    jobParts = glob.glob(os.path.join(fdir,scId)+
                        '.o'+jobId[0].split('[')[0]+'.*')
                    for file in jobParts:
                        os.remove(file)
                    pbsScripts = glob.glob(os.path.join(fdir,scId)+'*pbs')
                    for file in pbsScripts:
                        os.remove(file)
                    lockLog = os.path.join(fdir,scId+'.o'+lockId[0])
                    os.remove(lockLog)
                    lockFile = os.path.join(fdir,scId+'.lock')
                    os.remove(lockFile)
                    lockFile = os.path.join(fdir,scId+'.xml')
                    os.remove(lockFile)
            else:
                failedJobs = []
                pbsLogFiles = glob.glob(os.path.join(fdir,scId)+
                        '.o'+jobId[0].split('[')[0]+'.*')
                for logFile in pbsLogFiles:
                    with open(logFile) as f:
                        for line in f:
                            if 'job killed' in line:
                                failedJobs.append(logFile)
                print('Following jobs failed')
                print(*failedJobs,sep='\n')



if __name__ == '__main__':
    main()