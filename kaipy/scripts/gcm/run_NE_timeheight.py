
import argparse
import os
import numpy as np
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from kaipy.scripts.gcm import plotTGCM_NE_Profile as neprof
import netCDF4

DEFAULT_RUNPATH = '/glade/derecho/scratch/phamkh/May10_2024_denfix_gQtQrQ_r1.35_k3_z9/'
DEFAULT_RUNNAME = 'May10_2024_denfix_gQtQrQ_r1.35_k3_z9'
DEFAULT_OUTDIR = os.path.join(DEFAULT_RUNPATH, 'figs', 'NE_profiles')
DEFAULT_PICKLE = 'NE_timeheight_data.pkl'
DEFAULT_FIXED_LON = 145.0
DEFAULT_FIXED_LAT = -15.0
DEFAULT_LAT_WINDOW = 0.0
DEFAULT_THREADS = 20
DEFAULT_MAX_TIME_STEPS = None

def print_step_help():
    print("""
Step 1: Process NetCDF files and save arrays to pickle
    python run_NE_timeheight.py --step 1

Step 2: Plot NE time-height from pickle (optionally limit time steps)
    python run_NE_timeheight.py --step 2 [--max_time_steps N]

Step 3: Plot dNE/dt time-height from pickle
    python run_NE_timeheight.py --step 3

Step 4: Plot individual NE latitude-height frames for each timestep
    python run_NE_timeheight.py --step 4

Step 5: Plot lat vs time at a given altitude (interpolates along Z for each latitude at fixed longitude)
    python run_NE_timeheight.py --step 5 --target_alt_km <altitude>

You can override defaults with --runPath, --runName, --outdir, --pickle, --max_time_steps, --target_alt_km, etc.
""")


def main():
    parser = argparse.ArgumentParser(description='Stepwise NE time-height processing and plotting.')
    parser.add_argument('--step', type=int, choices=[1,2,3,4,5], required=True, help='Step to run: 1=process, 2=plot NE, 3=plot dNE/dt, 4=plot individual lat-height frames, 5=lat vs time at altitude')
    parser.add_argument('--target_alt_km', type=float, default=None, help='Target altitude (km) for Step 5 (lat vs time at altitude)')
    parser.add_argument('--runPath', type=str, default=DEFAULT_RUNPATH, help='Path to run directory')
    parser.add_argument('--runName', type=str, default=DEFAULT_RUNNAME, help='Run name')
    parser.add_argument('--outdir', type=str, default=DEFAULT_OUTDIR, help='Output directory for plots')
    parser.add_argument('--pickle', type=str, default=None, help='Pickle file for arrays (auto-named if not specified)')
    parser.add_argument('--fixed_lon_deg', type=float, default=DEFAULT_FIXED_LON, help='Fixed longitude (deg)')
    parser.add_argument('--fixed_lat_deg', type=float, default=DEFAULT_FIXED_LAT, help='Fixed latitude (deg)')
    parser.add_argument('--lat_window', type=float, default=DEFAULT_LAT_WINDOW, help='Latitude window')
    parser.add_argument('--threads', type=int, default=DEFAULT_THREADS, help='Number of processes for processing/plotting')
    parser.add_argument('--max_time_steps', type=int, default=DEFAULT_MAX_TIME_STEPS, help='Maximum number of time steps to plot in step 2 (default: all)')
    parser.add_argument('--var', type=str, default='NE', choices=['NE', 'N2', 'NO_COOL', 'O_N2'], help='Variable to process/plot (NE, N2, NO_COOL, O_N2)')
    args = parser.parse_args()

    print_step_help()

    if args.outdir is DEFAULT_OUTDIR:
        args.outdir = os.path.join(args.runPath, 'figs', f'{args.var}')

    if args.step == 1:
        fileList = sorted([
            f for f in os.listdir(args.runPath)
            if f.endswith('.nc') and args.runName in f and 'sech' in f
        ])
        fileList = [os.path.join(args.runPath, f) for f in fileList]
        print(f'Found {len(fileList)} files (including only files with "sech" in the name).')
        args_list, nLev, latitudes, longitudes = neprof.prepare_args_list(fileList, args.fixed_lon_deg, args.fixed_lat_deg, args.lat_window, args.var)
        if nLev is None and len(args_list) > 0:
            # Fallback: try to infer nLev from first file
            ds = netCDF4.Dataset(fileList[0])
            nLev = len(ds.variables['lev'][:])
            ds.close()
        # Use parallel executor with tqdm for progress
        total_steps = len(args_list)
        results = []
        with ProcessPoolExecutor(max_workers=args.threads) as executor:
            for result in tqdm(executor.map(neprof.process_time_step, args_list), total=total_steps, desc='Processing time steps'):
                if result is not None:
                    results.append(result)
        # Unpack results as in process_all_time_steps
        n_valid = len(results)
        if n_valid == 0:
            print("No valid results to process. Exiting.")
            return
        var_time_height_Z = np.zeros((n_valid, nLev))
        var_time_height = np.zeros((n_valid, nLev))
        timeRange = [None] * n_valid
        var_profiles = [None] * n_valid
        heights_profiles = [None] * n_valid
        lats_deg = None
        lon_idx = None
        for idx, result in enumerate(results):
            global_idx, dstr, Z_profile, var_sel, var_lat_height, Z_lat_height = result
            var_time_height_Z[idx, :] = Z_profile
            var_time_height[idx, :] = var_sel
            timeRange[idx] = dstr
            var_profiles[idx] = var_lat_height
            heights_profiles[idx] = Z_lat_height
            if lats_deg is None:
                lats_deg = args_list[0][4]
            if lon_idx is None:
                lon_idx = args_list[0][5]
        Z_edges, time_edges = neprof.compute_edges_and_times(var_time_height_Z, timeRange)
        # Pickle file name: auto-name if not specified
        if args.pickle is None:
            pickle_name = f'{args.var}_timeheight_data.pkl'
        else:
            pickle_name = args.pickle
        # Save all arrays needed for all steps
        neprof.save_processed_arrays(
            pickle_name,
            var_time_height,
            Z_edges,
            time_edges,
            timeRange,
            var_time_height_Z=var_time_height_Z,
            var_profiles=var_profiles,
            heights_profiles=heights_profiles,
            lats_deg=lats_deg,
            lon_idx=lon_idx
        )
        print(f'Arrays saved to {pickle_name}')

    elif args.step == 2:
        pickle_name = args.pickle if args.pickle is not None else f'{args.var}_timeheight_data.pkl'
        data = neprof.load_processed_arrays(pickle_name)
        os.makedirs(args.outdir, exist_ok=True)
        neprof.plot_time_height_NE(
            data['var_time_height'],
            data['var_time_height_Z'],
            data['timeRange'],
            args.outdir,
            args.fixed_lon_deg,
            args.fixed_lat_deg,
            max_time_steps=args.max_time_steps,
            varname=args.var
        )
        print(f'{args.var} time-height plot saved to {args.outdir}')

    elif args.step == 3:
        pickle_name = args.pickle if args.pickle is not None else f'{args.var}_timeheight_data.pkl'
        data = neprof.load_processed_arrays(pickle_name)
        os.makedirs(args.outdir, exist_ok=True)
        neprof.plot_time_height_dNEdt(data['var_time_height'], data['Z_edges'], data['time_edges'], args.outdir, args.fixed_lon_deg, args.fixed_lat_deg, varname=args.var)
        print(f'd{args.var}/dt time-height plot saved to {args.outdir}')

    elif args.step == 4:
        pickle_name = args.pickle if args.pickle is not None else f'{args.var}_timeheight_data.pkl'
        data = neprof.load_processed_arrays(pickle_name)
        # Store figures in figs/VAR_PROFILE/
        os.makedirs(args.outdir, exist_ok=True)
        var_profiles = data['var_profiles']  # list of (lev, lat) arrays
        timeRange = data['timeRange']
        heights_profiles = data.get('heights_profiles', None)  # list of (lev, lat)
        lats_deg = data.get('lats_deg', None)
        all_VAR = np.stack(var_profiles, axis=0)
        config = getattr(neprof, 'VARIABLE_CONFIG', {}).get(args.var, {'norm': 'log'})
        vmin_cfg = config.get('vmin', None)
        vmax_cfg = config.get('vmax', None)
        if config['norm'] == 'log':
            finite_vals = all_VAR[np.isfinite(all_VAR) & (all_VAR > 0)]
            vmin = vmin_cfg if vmin_cfg is not None else (np.nanpercentile(finite_vals, 1) if finite_vals.size > 0 else np.nan)
            vmax = vmax_cfg if vmax_cfg is not None else (np.nanpercentile(finite_vals, 99) if finite_vals.size > 0 else np.nan)
            if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin <= 0 or vmax <= 0:
                raise RuntimeError(f"Could not determine valid vmin/vmax for {args.var} (log scale). Data may be all-NaN or invalid.")
        else:
            finite_vals = all_VAR[np.isfinite(all_VAR)]
            vmin = vmin_cfg if vmin_cfg is not None else (np.nanpercentile(finite_vals, 1) if finite_vals.size > 0 else np.nan)
            vmax = vmax_cfg if vmax_cfg is not None else (np.nanpercentile(finite_vals, 99) if finite_vals.size > 0 else np.nan)
            if not np.isfinite(vmin) or not np.isfinite(vmax):
                raise RuntimeError(f"Could not determine valid vmin/vmax for {args.var}. Data may be all-NaN or invalid.")
        if heights_profiles is not None:
            ymin = np.nanmin([np.nanmin(h) for h in heights_profiles if h is not None])
            ymax = np.nanmax([np.nanmax(h) for h in heights_profiles if h is not None])
        else:
            ymin = 0
            ymax = all_VAR.shape[1] - 1
        ymax = min(ymax, 1500)
        from datetime import datetime
        args_list = [
            (t_idx, var_profiles[t_idx],
             datetime.strptime(t, '%Y-%m-%d %H:%M') if isinstance(t, str) else t,
             vmin, vmax, ymin, ymax, lats_deg, heights_profiles[t_idx] if heights_profiles is not None else None, args.fixed_lon_deg, args.outdir, args.var)
            for t_idx, t in enumerate(timeRange)
        ]
        with ProcessPoolExecutor(max_workers=args.threads) as executor:
            list(tqdm(executor.map(neprof.plot_lat_height_frame, args_list), total=len(args_list), desc='Plotting time loop (processes)'))
        print(f'Individual {args.var} latitude-height frames saved to {args.outdir}')

    elif args.step == 5:
        if args.target_alt_km is None:
            print("Error: --target_alt_km must be specified for step 5.")
            return
        pickle_name = args.pickle if args.pickle is not None else f'{args.var}_timeheight_data.pkl'
        data = neprof.load_processed_arrays(pickle_name)
        os.makedirs(args.outdir, exist_ok=True)
        neprof.plot_lat_vs_time_at_alt(
            data,
            args.target_alt_km,
            args.outdir,
            args.var,
            args.fixed_lon_deg
        )
        print(f"Lat vs time plot at {args.target_alt_km} km saved to {args.outdir}")

if __name__ == '__main__':
    main()
