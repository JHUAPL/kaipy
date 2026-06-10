#!/usr/bin/env python3

# Python version of write_xml12_derecho.m
# This script generates XML, PBS, and optional TIEGCM namelist files for simulation runs

## NEED TO FIX NRES TO ACCOUNT FOR COUPLING DELAY

import os
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path

# --- User-configurable flags ---
doMultiF = False
const_sigma = False

# RCM flags
rcm = True
fakercm = False
fdg = True

# Raiju
raiju = True

# Coupling flags
waccmx = True
doGCM = True

# TIEGCM specific flags
apr2025 = False
short_sech = True
nudge = False
opcap2 = False
opcap3 = False

# --- User input start and end times (numeric month format) ---

srun = 'May10_2024_denfix_gQrQ_r1.35_k2_z9_testtest'
#srun = 'May10_2024_GTRai_gQtQrQ_r1.5_k3_z9_c05'
t0str = '05-09-2024 20:00:00'  # MM-DD-YYYY HH:MM:SS
#t0str = '05-10-2024 12:00:00'
t1str = '05-12-2024 00:00:00'  # MM-DD-YYYY HH:MM:SS
'''
srun = 'Apr17_2025_HIWIND_gQtQrQ_k1_z9'
t0str = '04-16-2025 20:00:00'
t1str = '04-19-2025 00:00:00'

srun = 'Mar16_2013_GTRai_gQtQrQ_k4_z9_bw'
t0str = '03-15-2013 20:00:00'
t1str = '03-19-2013 00:00:00'
'''

srun = 'Jan19_2016_GRaiju_gQtQrQ_cusp2'
srun = 'Jan19_2016_GTRaiju_GlobalPotentialSolver_run1'
t0str = '01-18-2016 20:00:00'
t1str = '01-22-2016 00:00:00'

#

runlabel = "msphere"
base_path = '/glade/derecho/scratch/phamkh/'
project = 'P28100045'
#project = 'UOSS0001'
#project = 'NHAO0027'
res = 'quad'

if waccmx:
    # WACCM-X will use base_path + /run/
    # All others will use base_path + srun
    CIME_OUTPUT_ROOT = '/glade/derecho/scratch/phamkh/ui_tests/'
    CASE = 'jan2016_UIbench_GWRaiju'
    t0str = '01-18-2016 20:00:00'
    t1str = '01-22-2016 00:00:00'


    srun = CASE
    base_path = os.path.join(CIME_OUTPUT_ROOT, CASE)
    #cesm_bld = '/glade/u/home/phamkh/scratch_de/ui_tests/mage_se_1deg/bld/cesm.exe'
    cesm_bld = os.path.join(base_path, 'bld', 'cesm.exe')

# --- General simulation configuration ---
tres = res
bcwifn = 'bcwind.h5'
Ca = 10.0
stephours = 6
delaycouplinghrs = 4
nhelpers = 3
ewmtype = "BW"

if waccmx:
    doGCM = True

# --- Compute t0, t1, and maxhours from user inputs ---
def compute_maxhours(t0_input, t1_input):
    if isinstance(t0_input, str):
        t0 = datetime.strptime(t0_input, '%m-%d-%Y %H:%M:%S')
    else:
        t0 = t0_input
    if isinstance(t1_input, str):
        t1 = datetime.strptime(t1_input, '%m-%d-%Y %H:%M:%S')
    else:
        t1 = t1_input
    return t0, t1, int((t1 - t0).total_seconds() // 3600)

t0, t1, maxhours = compute_maxhours(t0str, t1str)

# --- Derived settings ---
if waccmx:
    xml_dir = Path(f'{base_path}/run/')
else:
    xml_dir = Path(f'{base_path}/{srun}/')
xml_dir.mkdir(parents=True, exist_ok=True)

if res == 'quad' or res == 'quadoct':
    gridfn = 'lfmQ.h5'
    ngnodes = 6
elif res == 'oct':
    gridfn = 'lfmO.h5'
    ngnodes = 36
elif res == 'hex':
    gridfn = 'lfmH.h5'
    ngnodes = 6
else:
    gridfn = 'lfmQ.h5'
    ngnodes = 6

ngcpus = 4
ntnodes = 3
ntiegcm = 288
nwnodes = 16
nwcpus = 128
nwaccmx = nwnodes * nwcpus
ngcpernode = 32
nvcpus = ngnodes * ngcpus + nhelpers + 1

dtout = 60 # seconds

# --- Preprocessing overrides ---
if doMultiF:
    nSpc = 2
    fluidarray = ['SW_H', 'PSPH_H', 'PWIND_H', 'CUSP_O', 'AURO_O']
    rcm = True
    doGCM = False
    fedder = True

if fakercm:
    rcm = True
    fedder = True

if raiju:
    rcm = True

im_type = 'RAIJU' if raiju else 'RCM'

# --- Loop settings ---
il = 0
#iu = (maxhours + stephours - 1) // stephours  # Equivalent to ceil(maxhours / stephours)
ic = int(np.ceil(delaycouplinghrs / stephours))
iu = ((maxhours - delaycouplinghrs) // stephours) + ic

# --- XML generation ---
def generate_xml(ii):
    tFin = min([ii,1]) * 3600 *delaycouplinghrs + 4
    nRes = 0
    if ii > 1:
        nRes = delaycouplinghrs * 3600 / 1800
        nRes = nRes + (ii-2)*2*stephours
    nRes = int(nRes)

    if ii > ic:
        if waccmx and (ii == ic + 1):
            tFin_offset = 5
        else:
            tFin_offset = 0
        if waccmx and raiju:
            tFin_offset = tFin_offset + 3
        tFin = tFin + (ii-1) * 3600 * stephours + tFin_offset
    filename = xml_dir / f'volt-{ii:03d}.xml'
    with open(filename, 'w') as f:
        f.write('<!-- Example XML file for coupled RCM+Gamera+ReMIX+CHIMP -->\n' if rcm else '<!-- Example XML file for coupled Gamera+ReMIX -->\n')
        f.write('<?xml version="1.0"?>\n')
        f.write('<!-- Magnetosphere params, Voltron times in seconds -->\n')
        f.write('<Kaiju>\n')
        f.write('  <VOLTRON>\n')
        f.write(f'    <time tFin="{tFin:.1f}"/>\n')
        f.write(f'    <output dtOut="{dtout}" dtCon="100" doTimer="T"/>\n')
        f.write('    <restart dtRes="1800.0"/>\n')
        f.write('    <threading NumTh="128"/>\n')
        if ii == 0 and not rcm:
            if doMultiF:
                f.write('    <coupling dt="5.0" doGCM="F" doAsyncShallow="F"/>\n')
            else:
                f.write('    <coupling dtCouple="5.0" doGCM="F" doDeep="F"/>\n')
        elif ii == 0 and rcm:
            f.write('    <imag doInit="T"/>\n')
            f.write(f'    <coupling dtCouple="5.0" doGCM="F" imType="{im_type}" doQkSquish="T" qkSquishStride="2" doAsyncCoupling="F"/>\n')
        else:
            gcmstr = 'T' if doGCM and ii > ic else 'F'
            if not rcm:
                if doMultiF:
                    f.write(f'    <coupling dt="5.0" doGCM="{gcmstr}" doAsyncShallow="F"/>\n')
                else:
                    f.write(f'    <coupling dtCouple="5.0" doGCM="{gcmstr}" doDeep="F" doAsyncCoupling="F"/>\n')
            elif (rcm):
                f.write(f'    <coupling dtCouple="5.0" doGCM="{gcmstr}" imType="{im_type}" doQkSquish="T" doDynDT="F" qkSquishStride="2" doAsyncCoupling="F"/>\n')

        if ii == 0:
            f.write('    <spinup doSpin="T" tSpin="14400.0"/>\n') if res == 'quad' else f.write('    <spinup doSpin="T" tSpin="7200.0"/>\n')
        if res == 'hex':
            f.write('    <imag2ion doBigIMag2Ion="F"/>\n')
            f.write('    <helpers numHelpers="3" useHelpers="T" doSquishHelp="T"/>\n')
        else:
            if not rcm:
                f.write('    <imag2ion doBigIMag2Ion="F"/>\n')
                f.write('    <helpers numHelpers="1" useHelpers="F" doSquishHelp="T"/>\n')
            else:
                f.write(f'    <helpers numHelpers="{nhelpers}" useHelpers="T" doSquishHelp="T"/>\n')
        if raiju:
            f.write('    <grid Nt="270" Np="360" gType="WARPSPH"/>\n')
        f.write('  </VOLTRON>\n')
        f.write('  <Gamera>\n')
        f.write(f'    <sim runid="{runlabel}" doH5g="T" H5Grid="{gridfn}" icType="user" pdmb="0.75" rmeth="7UP"/>\n')
        f.write('    <floors pFloor="1.0e-6" dFloor="1.0e-4" />\n')
        if ii == 0:
            f.write('    <restart doRes="F"/>\n')
        else:
            f.write(f'    <restart doRes="T" nRes="{nRes}" resID="{runlabel}"/>\n')
        f.write('    <timestep doCPR="T" limCPR="0.10"/>\n')
        f.write(f'    <physics doMHD="T" doBoris="T" Ca="{Ca}"/>\n')
        f.write('    <ringknobs doVClean="T"/>\n')
        f.write('    <ring gid="lfm" doRing="T"/>\n')
        f.write(f'    <wind tsfile="{bcwifn}"/>\n')
        if res in ['quad', 'quadoct']:
            f.write('    <iPdir N="6" bcPeriodic="F" />\n')
            f.write('    <jPdir N="4" bcPeriodic="F" />\n')
            f.write('    <kPdir N="1" bcPeriodic="T" />\n')
        elif res == 'oct':
            f.write('    <iPdir N="12" bcPeriodic="F" />\n')
            f.write('    <jPdir N="12" bcPeriodic="F" />\n')
            f.write('    <kPdir N="1" bcPeriodic="T" />\n')
        elif res == 'hex':
            f.write('    <iPdir N="24" bcPeriodic="F" />\n')
            f.write('    <jPdir N="16" bcPeriodic="F" />\n')
            f.write('    <kPdir N="1" bcPeriodic="T" />\n')
        if fakercm:
            f.write('    <source doSource="T" doWolfLim="T" doBounceDT="T" nBounce="1.0" doIngest="F" />\n')
        elif rcm:
            f.write('    <source doSource="T" doWolfLim="T" doBounceDT="T" nBounce="1.0" doIngest="T" />\n')
        f.write(f'    <threading NumTh="{ngcpernode}"/>\n')
        f.write('    <coupling blockHalo="T"/>\n')
        f.write('  </Gamera>\n')
        f.write('  <REMIX>\n')
        f.write('    <precipitation aurora_model_type="LINMRG" doAuroralSmooth="F" beta="0.2" />\n')
        if const_sigma:
            f.write('    <conductance const_sigma="T" ped0="10.0" />\n')
        elif doGCM:
            f.write('    <conductance apply_cap="F" const_sigma="F" doEMA="F" />\n')
        else:
            f.write('    <conductance apply_cap="F" const_sigma="F" />\n')
        f.write('  </REMIX>\n')
        if rcm or raiju:
            f.write('  <CHIMP>\n')
            f.write('    <units uid="EARTHCODE"/>\n')
            f.write('    <fields grType="LFM"/>\n')
            f.write('    <tracer epsds="0.05"/>\n')
            f.write('    <domain dtype="MAGE"/>\n')
            f.write('  </CHIMP>\n')
        if rcm and not raiju:
            f.write('  <RCM>\n')
            f.write('    <ellipse xSun="15.0" xTail="-20.0" yDD="15.0"/>\n')
            f.write('    <plasmasphere doRefill="T" initKp="3"/>\n')
            if fdg:
                f.write('    <loss eLossMethod="FDG" doFLCLoss="T"/>\n')
            f.write('  </RCM>\n')
        elif raiju:
            f.write('  <RAIJU>\n')
            f.write('    <output loudConsole="T" doDebug="F" writeGhosts="F"/>\n')
            f.write('    <grid gType="SHGRID" ThetaL="15" ThetaU="50"/>\n')
            f.write('    <domain tail_buffer="18.0" sun_buffer="15.0" tail_active="12.0" sun_active="15.0"/>\n')
            f.write('    <sim pdmb="0.75"/>\n')
            f.write('    <config fname="raijuconfig.h5"/>\n')
            f.write('    <plasmasphere doPsphere="T" doExcessMap="T"/>\n')
            if ewmtype == "SS":
                f.write(f'    <losses doLosses="T" doCX="T" doCC="T" doEWM="T" ewmType="{ewmtype}" ssMult="3.0"/>\n')
            else:
                f.write(f'    <losses doLosses="T" doCX="T" doCC="T" doEWM="T" ewmType="{ewmtype}"/>\n')
            #f.write('    <cpl nFluidsIn="1" startupTscl="7200.0" vaFracThresh="0.60" bminThresh="5.0" Pstd="5.0" normAngThresh="180.0"/>\n')
            f.write('    <cpl nFluidsIn="1" startupTscl="7200.0"/>\n')
            f.write('    <fluidIn1 imhd="0" flav="2" excessToPsph="T"/>\n')
            f.write('  </RAIJU>\n')
        f.write('</Kaiju>\n')
def generate_pbs(ii):
    if waccmx:
        filename = xml_dir / f'runGRW-{ii:03d}.pbs'
        tc = t0 + timedelta(hours=delaycouplinghrs)
        t1 = tc + timedelta(hours=(ii - 1 - ic) * stephours)
        t2 = tc + timedelta(hours=(ii -ic) * stephours)
        t3 = t2.timetuple().tm_yday if not (t2.month == 1 and t2.day == 1 and t2.hour == 0) else t1.timetuple().tm_yday + 1

        date_str = t1.strftime("%Y-%m-%d")
        seconds_of_day = t1.hour * 3600 + t1.minute * 60
        rpointer_suffix = f"{date_str}-{seconds_of_day:05d}"

        waccmx_restart = ""
        if (ii == ic + 2):
            waccmx_restart = f"""\
sed -i 's/\\bstartup\\b/continue/g' nuopc.runconfig
sed -i 's/rpointer\\.cpl\\..*/rpointer.cpl/' nuopc.runconfig
ln -sf rpointer.ice.{rpointer_suffix} rpointer.ice
ln -sf rpointer.cpl.{rpointer_suffix} rpointer.cpl
"""
        else:
            waccmx_restart = f"""\
ln -sf rpointer.ice.{rpointer_suffix} rpointer.ice
ln -sf rpointer.cpl.{rpointer_suffix} rpointer.cpl
"""
    else:
        filename = xml_dir / f'runVOLTRON-{ii:03d}.pbs'
    with open(filename, 'w') as f:
        f.write('#!/bin/bash\n')
        f.write(f'#PBS -N {srun}-volt-{ii:03d}\n')
        f.write('#PBS -j oe\n')
        f.write('#PBS -q main\n')
        f.write(f'#PBS -A {project}\n')
        f.write('#PBS -l walltime=12:00:00\n')

        if doGCM and ii > ic:
            if rcm:
                ntcpus = ntiegcm // ntnodes
                nnodes = ntnodes + ngnodes + nhelpers + 1
                if waccmx:
                    f.write(f'#PBS -l select={nwnodes}:ncpus=128:mpiprocs={nwcpus}'
                            f'+{ngnodes}:ncpus=128:mpiprocs={ngcpus}:ompthreads={ngcpernode}'
                            f'+{nhelpers+1}:ncpus=128:mpiprocs=1:ompthreads=128\n')

                else:
                    f.write(f'#PBS -l select={ntnodes}:ncpus=128:mpiprocs={ntcpus}'
                        f'+{ngnodes}:ncpus=128:mpiprocs={ngcpus}:ompthreads={ngcpernode}'
                        f'+{nhelpers+1}:ncpus=128:mpiprocs=1:ompthreads=128\n')
            else:
                # Non-RCM layout example ? adapt as needed
                f.write('#PBS -l select=3:ncpus=128:mpiprocs=96:mem=109GB\n')
        else:
            nnodes = ngnodes + nhelpers + 1
            f.write(f'#PBS -l select={ngnodes}:ncpus=128:mpiprocs={ngcpus}:ompthreads={ngcpernode}'
                    f'+{nhelpers+1}:ncpus=128:mpiprocs=1:ompthreads=128\n')

        f.write('\nexport TMPDIR=/glade/derecho/scratch/$USER/tmp\n')
        f.write('mkdir -p $TMPDIR\n')
        f.write('module restore kaiju\n')
        f.write('export KMP_STACKSIZE=512M\n')
        f.write('export JNUM=${PBS_ARRAY_INDEX:-0}\n')
        f.write('ulimit -s unlimited\n')

        #if doGCM and ii > ic and not waccmx:
        #    f.write('export NODEFILE=$TMPDIR/nodefile.$PBS_JOBID\n')
        #    f.write('cp $PBS_NODEFILE $NODEFILE\n')
        #    f.write('export NODEFILE_1=${NODEFILE}.1\n')
        #    f.write('export NODEFILE_2=${NODEFILE}.2\n')
        #    f.write(f'head -n {ntiegcm} $NODEFILE > $NODEFILE_1\n')
        #    f.write(f'tail -n {nvcpus} $NODEFILE > $NODEFILE_2\n')
        #    f.write('cat $NODEFILE_1 $NODEFILE_2 > ${NODEFILE}.T\n')
        #    f.write('export PBS_NODEFILE=${NODEFILE}.T\n')

        f.write('module list\nhostname\ndate\n')

        if doGCM and ii > ic:
            if not waccmx:
                f.write(f'ln -sf tiegcm_namelist-{ii:03d}.inp tiegcm_namelist.inp\n')
                f.write(f'mpiexec -n {ntiegcm} ./tiegcm.x tiegcm_namelist.inp : '
                        f'-n {nvcpus} ${{KAIJUHOME}}/scripts/preproc/pinCpuCores.sh ./voltron_mpi.x volt-{ii:03d}.xml > volt{ii:03d}.${{PBS_JOBID}}.out\n')
            else:
                f.write(waccmx_restart)
                f.write(f'mpiexec --label --line-buffer -n {nwaccmx} {cesm_bld} : -n {nvcpus} ${{KAIJUHOME}}/scripts/preproc/pinCpuCores.sh ./voltron_mpi.x volt-{ii:03d}.xml > volt{ii:03d}.${{PBS_JOBID}}.out\n')
        else:
            f.write(f'echo "Running voltron step {ii}"\n')
            f.write(f'mpiexec -n {nvcpus} ${{KAIJUHOME}}/scripts/preproc/pinCpuCores.sh ./voltron_mpi.x volt-{ii:03d}.xml > volt{ii:03d}.${{PBS_JOBID}}.out\n')
        
        if ii < iu-1:
            if waccmx:
                f.write(f'qsub runGRW-{ii+1:03d}.pbs\n')
            else:
                f.write(f'qsub runVOLTRON-{ii+1:03d}.pbs\n')
def generate_tiegcm_namelist(ii):
    tc = t0 + timedelta(hours=delaycouplinghrs)
    t1 = tc + timedelta(hours=(ii - 1 - ic) * stephours)
    t2 = tc + timedelta(hours=(ii -ic) * stephours)
    t3 = t2.timetuple().tm_yday if not (t2.month == 1 and t2.day == 1 and t2.hour == 0) else t1.timetuple().tm_yday + 1

    filename = xml_dir / f'tiegcm_namelist-{ii:03d}.inp'
    with open(filename, 'w') as f:
        f.write('&tgcm_input\n\n')
        f.write('! RUN INFORMATION\n')
        f.write(f'  LABEL = \'{srun}\'\n')
        f.write(f'  START_YEAR = {t1.year}\n')
        f.write(f'  START_DAY = {t1.timetuple().tm_yday}\n')
        f.write('  CALENDAR_ADVANCE = 1\nSTEP = 5\nNSTEP_SUB = 50\n\n')
        f.write('! PRIMARY HISTORY FILE PARAMETERS\n')
        f.write(f'  PRISTART = {t1.timetuple().tm_yday},{t1.hour},0,0\n')
        f.write(f'  PRISTOP = {t3},{t2.hour},0,0\n')
        f.write(f'  PRIHIST = 0,{stephours},0,0\n')
        f.write(f"  OUTPUT = '{srun}_tie_{t1:%Y-%m-%dT%H}-00-00.nc','{srun}_tie_{t2:%Y-%m-%dT%H}-00-00.nc'\n")
        f.write('  MXHIST_PRIM = 1\n\n')
        f.write('! SECONDARY HISTORY FILE PARAMETERS\n')
        f.write(f'  SECSTART = {t1.timetuple().tm_yday},{t1.hour},1,0\n')
        f.write(f'  SECSTOP = {t3},{t2.hour},0,0\n')
        f.write('  SECHIST = 0,0,1,0\n')
        f.write(f"  SECOUT = '{srun}_sech_tie_{t1:%Y-%m-%dT%H}-01-00_{t2:%Y-%m-%dT%H}-00-00.nc'\n")
        f.write(f'  MXHIST_SECH = {60 * stephours}\n')
        if short_sech:
          f.write("  SECFLDS = 'TN','UN','VN','OP','NE','OMEGA','Z','TEC','DEN'\n\n")
        else:
          f.write("  SECFLDS = 'TN','UN','VN','O2','O1','NO','NO_COOL','OP','TI','TE','NE','HMF2','NMF2','OMEGA','Z','POTEN','TEC','UI_ExB','VI_ExB','WI_ExB','DEN','QJOULE_INTEG','HE','N2'\n\n")
        f.write('! POTENTIAL\n')
        f.write("  POTENTIAL_MODEL = 'HEELIS'\n\n")
        f.write('! IMF Parameters\n')
        if apr2025:
            f.write("  GPI_NCFILE = '/glade/campaign/hao/itmodel/tiegcm3.0/new_data/boundary_files/GPI/gpi_1960001-2025120.nc'\n\n")

        else:
            f.write("  GPI_NCFILE = '/glade/campaign/hao/itmodel/tiegcm3.0/GPI/gpi_1960001-2024187.nc'\n\n")
        f.write('! Stability Parameters\n')
        if opcap3:
            f.write('  JOULEFAC = 1\n  OPDIFFCAP = 2.e9\n  OPDIFFRATE = 0.4\n  OPDIFFLEV = 7\n')
            f.write('  OPFLOOR = 3000\n  OPRATE = 0.4\n  OPLEV = 7\n  OPLATWIDTH = 20\n')
        elif opcap2:
            f.write('  JOULEFAC = 1\n  OPDIFFCAP = 1.e9\n  OPDIFFRATE = 0.3\n  OPDIFFLEV = 7\n')
            f.write('  OPFLOOR = 3000\n  OPRATE = 0.3\n  OPLEV = 7\n  OPLATWIDTH = 20\n')
            f.write('  TE_CAP = 10000\n  TI_CAP = 10000\n')
        else:
            f.write('  opdiffcap = 2e9\n  opdiffrate = 0.3\n  opdifflev = 7\n  oprate = 0.3\n  oplev = 7\n  oplatwidth = 20\n')
        f.write('\n')
        if nudge:
            f.write("! Nudging Parameters\n")
            f.write("  NUDGE_NCFILE = './waccmx_mean.nc'\n")
            f.write("  NUDGE_FLDS = 'TN', 'UN', 'VN', 'Z'\n")
            f.write('  NUDGE_LBC = .TRUE., .TRUE., .TRUE., .TRUE.\n')
            f.write('  NUDGE_F4D = .FALSE., .FALSE., .FALSE., .FALSE.\n')
            f.write('  NUDGE_SPONGE = 0, 2\n  NUDGE_DELTA = 1, 0.4\n  NUDGE_POWER = 1, 1\n  NUDGE_ALPHA = 1\n\n')
        f.write('! GSWM\n')
        f.write('  TIDE = 0.,0.,0.,0.,0.,0.,0.,0.,0.,0.\n  TIDE2 = 0.,0.\n  DUFF = .true.\n')
        if res == 'quad':
            f.write("  GSWM_MI_DI_NCFILE = '/glade/campaign/hao/itmodel/tiegcm3.0/data/gswm_diurn_1.25d_99km.nc'\n")
            f.write("  GSWM_MI_SDI_NCFILE = '/glade/campaign/hao/itmodel/tiegcm3.0/data/gswm_semi_1.25d_99km.nc'\n")
            f.write("  GSWM_NM_DI_NCFILE = '/glade/campaign/hao/itmodel/tiegcm3.0/data/gswm_nonmig_diurn_1.25d_99km.nc'\n")
            f.write("  GSWM_NM_SDI_NCFILE = '/glade/campaign/hao/itmodel/tiegcm3.0/data/gswm_nonmig_semi_1.25d_99km.nc'\n")
        else:
            f.write("  GSWM_MI_DI_NCFILE = '/glade/campaign/hao/itmodel/tiegcm3.0/data/gswm_diurn_0.625d_99km.nc'\n")
            f.write("  GSWM_MI_SDI_NCFILE = '/glade/campaign/hao/itmodel/tiegcm3.0/data/gswm_semi_0.625d_99km.nc'\n")
            f.write("  GSWM_NM_DI_NCFILE = '/glade/campaign/hao/itmodel/tiegcm3.0/data/gswm_nonmig_diurn_0.625d_99km.nc'\n")
            f.write("  GSWM_NM_SDI_NCFILE = '/glade/campaign/hao/itmodel/tiegcm3.0/data/gswm_nonmig_semi_0.625d_99km.nc'\n")
        f.write("  HE_COEFS_NCFILE = '/glade/campaign/hao/itmodel/tiegcm3.0/data/he_coefs_dres.nc'\n")
        f.write("  ECLIPSE_LIST = '/glade/campaign/hao/itmodel/tiegcm3.0/data/eclipse_list.nc'\n")
        f.write('/\n')

# Use `generate_pbs(ii)` for each timestep to write the job scripts.
# Use `generate_tiegcm_namelist(ii)` for each timestep > ic if doGCM is True.

# The final loop continues to run all three generation steps:
for ii in range(il, iu):
    generate_xml(ii)
    generate_pbs(ii)
    if doGCM and ii > ic:
        if not waccmx:
            generate_tiegcm_namelist(ii)

if waccmx:
    print(f"All XML and PBS files for WACCM-X coupling written to: {xml_dir}")
else:
    print(f"All XML, PBS, and TIEGCM files written to: {xml_dir}")
