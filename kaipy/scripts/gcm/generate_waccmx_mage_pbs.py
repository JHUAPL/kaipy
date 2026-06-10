#!/usr/bin/env python

import os
from datetime import datetime, timedelta

# === CONFIGURATION ===
start_date = datetime(2024, 5, 10, 0, 0) # Start date of GRW run. GR spinup will be applied automatically if enabled.
end_date = datetime(2024, 5, 12, 0, 0) # End date of GRW run.
chunk_hours = 6

pbs_prefix = "jan2016_twoway"
job_base_name = "volt"
out_dir = "./"
project_code = "P28100045"
queue_name = "main"
walltime = "12:00:00"
dtRes = 1800 # Restart cadence in seconds for GR

doGR = True

# XML Run Parameters
start_nRes = 0
start_t = 122400 # is ignored if we have doGR

if doGR:
    start_nRes = 0
    start_t = 0

def write_pbs_script(chunk_index, run_id, rpointer_suffix, out_dir, project_code, pbs_prefix, queue_name, walltime, chunk_start, doGR, current_time, delta):
    waccmx_restart = ""
    if (chunk_index == chunk_start + 1) and not doGR:
        waccmx_restart = f"""\
sed -i 's/\\bstartup\\b/continue/g' nuopc.runconfig
ln -sf rpointer.ice.{rpointer_suffix} rpointer.ice
ln -sf rpointer.cpl.{rpointer_suffix} rpointer.cpl
"""
    elif not doGR:
        waccmx_restart = f"""\
ln -sf rpointer.ice.{rpointer_suffix} rpointer.ice
ln -sf rpointer.cpl.{rpointer_suffix} rpointer.cpl
"""

    pbs_filename = os.path.join(out_dir, f"runGWR-{chunk_index:03d}.pbs")
    if current_time + delta < end_date:
        nextqsub = f"qsub runVOLTRON-{chunk_index+1:03d}.pbs"
    else:
        nextqsub = ""

    if doGR:
        pbs_select = f"#PBS -l select=4:ncpus=128:mpiprocs=4:ompthreads=32+4:ncpus=128:mpiprocs=1:ompthreads=128"
        mpiexec = f"mpiexec -n 20 ${{KAIJUHOME}}/scripts/preproc/pinCpuCores.sh ./voltron_mpi.x ${{RUNID}}.xml > volt{chunk_index:03d}.${{PBS_JOBID}}.out"
    else:
        pbs_select = f"#PBS -l select=16:ncpus=128:mpiprocs=128:ompthreads=1:mem=235GB+4:ncpus=128:mpiprocs=4:ompthreads=32+4:ncpus=128:mpiprocs=1:ompthreads=128"
        mpiexec = f"mpiexec --label --line-buffer -n 2048 /glade/u/home/phamkh/scratch_de/mage_se_1deg/bld/cesm.exe : -n 20 ${{KAIJUHOME}}/scripts/preproc/pinCpuCores.sh ./voltron_mpi.x ${{RUNID}}.xml > volt{chunk_index:03d}.${{PBS_JOBID}}.out"

    script_content = f"""\
#Example Gamera PBS script
#PBS -A {project_code}
#PBS -N {pbs_prefix}-{run_id}
#PBS -j oe
#PBS -q {queue_name}
#PBS -l job_priority={queue_name}
#PBS -l walltime={walltime}
### Use four threads for each of the 128 CPUs
{pbs_select}

export TMPDIR=/glade/derecho/scratch/$USER/tmp
mkdir -p $TMPDIR

export EXE="./voltron_mpi.x"
export RUNID={run_id}

#Optional stuff to load an environment
source ~/.bashrc
module restore kaiju

export KMP_STACKSIZE=512M
export JNUM=${{PBS_ARRAY_INDEX:-0}}
export FI_CXI_RX_MATCH_MODE=hybrid
export FI_MR_CACHE_MONITOR=memhooks
export MPICH_MPIIO_HINTS=*:romio_cb_read=enable:romio_cb_write=enable:striping_factor=10:striping_unit=16777216
ulimit -s unlimited
export OMP_STACKSIZE=100M
export ESMF_RUNTIME_PROFILE=ON
export ESMF_RUNTIME_PROFILE_OUTPUT=SUMMARY

echo "Running waccm-x and voltron at the same time"

{waccmx_restart}

{mpiexec}

echo "waccm-x AND voltron Complete"
date
{nextqsub}
"""
    with open(pbs_filename, "w") as f:
        f.write(script_content)
    print(f"Created: {pbs_filename}")

def write_xml_script(pbs_prefix,chunk_index, tFin_mod, dtRes, nRes, out_dir,doGR):
    xml_filename = os.path.join(out_dir, f"volt-{chunk_index:03d}.xml")
    if doGR:
        doGCM="F"
    else:
        doGCM="F"
    script_content = f"""\
<!--  XML file for coupled GAMERA + RCM + ReMIX + CHIMP + WACCM-X -->
<?xml version="1.0"?>
<!-- Magnetosphere params, Voltron times in seconds -->
<Kaiju>
    <VOLTRON>
        <time tFin="{tFin_mod}.0"/>
        <output dtOut="60" dtCon="60" doTimer="T"/>
        <restart dtRes="{dtRes}.0"/>
        <threading NumTh="128"/>
        <coupling dtCouple="5.0" doGCM="{doGCM}" imType="RCM" doQkSquish="T" doDynDT="F" qkSquishStride="2" doAsyncCoupling="F"/>
        <helpers numHelpers="3" useHelpers="T" doSquishHelp="T"/>
    </VOLTRON>
    <Gamera>
        <sim runid="{pbs_prefix}" doH5g="T" H5Grid="lfmQ.h5" icType="user" pdmb="0.75" rmeth="7UP"/>
        <floors pFloor="1.0e-6" dFloor="1.0e-4" />
        <restart doRes="T" nRes="{nRes}" resID="{pbs_prefix}"/>
        <timestep doCPR="T" limCPR="0.20"/>
        <physics doMHD="T" doBoris="T" Ca="10.0"/>
        <ringknobs doVClean="T"/>
        <ring gid="lfm" doRing="T"/>
        <wind tsfile="bcwind.h5"/>
        <iPdir N="4" bcPeriodic="F"/>
        <jPdir N="4" bcPeriodic="F"/>
        <kPdir N="1" bcPeriodic="T"/>
        <source doSource="T" doWolfLim="T" doBounceDT="T" nBounce="1.0" doIngest="T"/>
        <threading NumTh="64"/>
        <coupling blockHalo="T"/>
    </Gamera>
    <REMIX>
        <conductance apply_cap="T" const_sigma="F" doStarlight="T" />
        <precipitation aurora_model_type="LINMRG" beta="0.2" doAuroralSmooth="F" />
    </REMIX>
    <CHIMP>
        <units uid="EARTHCODE"/>
        <fields grType="LFM"/>
        <tracer epsds="0.05"/>
        <domain dtype="MAGE"/>
    </CHIMP>
    <RCM>
        <rcmdomain domType="ELLIPSE" />
        <ellipse isDynamic="T" xSun="12.5" xTail="-15.0" yDD="15.0" />
        <grid HiLat="75.0" LowLat="30.0" />
        <plasmasphere doRefill="T" initKp="5" isDynamic="T" tAvg="60.0" />
    </RCM>
</Kaiju>
"""
    with open(xml_filename, "w") as f:
        f.write(script_content)
    print(f"Created: {xml_filename}")

def main(doGR):
    os.makedirs(out_dir, exist_ok=True)
    if doGR:
        delta = timedelta(hours=4)
        current_time = start_date - delta
        start_t_local = 0
    else:
        delta = timedelta(hours=chunk_hours)
        current_time = start_date
        start_t_local = start_t
    chunk_index = 0
    chunk_start = chunk_index

    while current_time < end_date:
        print(current_time, start_date)
        if (current_time >= start_date) and doGR:
            doGR = False
            chunk_start = chunk_index
            delta = timedelta(hours=chunk_hours)
        run_id = f"{job_base_name}-{chunk_index:03d}"
        date_str = current_time.strftime("%Y-%m-%d")
        seconds_of_day = current_time.hour * 3600 + current_time.minute * 60
        rpointer_suffix = f"{date_str}-{seconds_of_day:05d}"

        tFin = start_t_local + delta.total_seconds()
        tFin_mod = tFin + (7 if chunk_index == 0 else 2)

        write_pbs_script(
            chunk_index=chunk_index,
            run_id=run_id,
            rpointer_suffix=rpointer_suffix,
            out_dir=out_dir,
            project_code=project_code,
            pbs_prefix=pbs_prefix,
            queue_name=queue_name,
            walltime=walltime,
            chunk_start=chunk_start,
            doGR=doGR,
            current_time=current_time,
            delta=delta
        )

        write_xml_script(
            pbs_prefix=pbs_prefix,
            chunk_index=chunk_index,
            tFin_mod=tFin_mod,
            dtRes=dtRes,
            nRes=start_nRes,
            out_dir=out_dir,
            doGR=doGR
        )

        current_time += delta
        chunk_index += 1
        start_t_local = tFin

if __name__ == "__main__":
    main(doGR)
