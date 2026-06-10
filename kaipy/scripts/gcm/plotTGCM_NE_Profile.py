import os
import glob
import numpy as np
import datetime
import pickle
from netCDF4 import Dataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import SymLogNorm, LogNorm, Normalize
import tqdm
import gc

# Centralized variable configuration
VARIABLE_CONFIG = {
    'NE': {
        'nc_var': 'NE',
        'label': 'Electron Density',
        'cmap': 'viridis',
        'norm': 'log',
        'vmin': None,
        'vmax': None,
        'unit': '',
        'log_label': 'log10(NE)',
    },
    'N2': {
        'nc_var': 'N2',
        'label': 'N2 Density',
        'cmap': 'plasma',
        'norm': 'linear',
        'vmin': 0,
        'vmax': None,
        'unit': '',
        'log_label': 'N2',
    },
    'NO_COOL': {
        'nc_var': 'NO_COOL',
        'label': 'NO Cooling',
        'cmap': 'magma',
        'norm': 'log',
        'vmin': None,
        'vmax': None,
        'unit': '',
        'log_label': 'NO_COOL',
    },
    'O_N2': {
        'nc_var': None,  # Special case, ratio
        'label': 'O/N2 Ratio',
        'cmap': 'cividis',
        'norm': 'linear',
        'vmin': None,
        'vmax': None,
        'unit': '',
        'log_label': 'O/N2',
    },
}

def process_time_step(args):
    (f, i, years, times, lats_deg, lon_idx, lat_idxs, nLev, outdir, fixed_lon_deg, dstr, global_idx, varname) = args
    dataset = Dataset(f)
    try:
        Z = np.array(dataset.variables['Z'][i, :, :, :], dtype=np.float64)    # [lev, lat, lon]
        # Variable selection logic
        if varname == 'O_N2':
            try:
                O = np.array(dataset.variables['O'][i, :, :, :], dtype=np.float64)
                N2 = np.array(dataset.variables['N2'][i, :, :, :], dtype=np.float64)
            except KeyError as e:
                print(f"[ERROR] File '{f}' is missing variable {e}. Available variables: {list(dataset.variables.keys())}")
                return None
            VAR = O / np.where(N2 == 0, np.nan, N2)
        else:
            nc_var = VARIABLE_CONFIG[varname]['nc_var']
            try:
                VAR = np.array(dataset.variables[nc_var][i, :, :, :], dtype=np.float64)
            except KeyError as e:
                print(f"[ERROR] File '{f}' is missing variable {e}. Available variables: {list(dataset.variables.keys())}")
                return None
    finally:
        dataset.close()
    lat_idx = lat_idxs[0]
    Z_profile = Z[:, lat_idx, lon_idx] / 1e5  # shape: [lev], convert cm to km
    VAR_sel = VAR[:, lat_idx, lon_idx]    # shape: [lev]
    Z_lat_height = Z[:, :, lon_idx] / 1e5  # [lev, lat], convert cm to km
    VAR_lat_height = VAR[:, :, lon_idx]  # [lev, lat]
    return (global_idx, dstr, Z_profile, VAR_sel, VAR_lat_height, Z_lat_height)

def prepare_args_list(fileList, fixed_lon_deg, fixed_lat_deg, lat_window, varname):
    """Prepare argument list for processing time steps."""
    latitudes = None
    longitudes = None
    lats_deg = None
    lon_idx = None
    lat_idxs = None
    nLev = None
    args_list = []
    frame_idx = 0
    for f in fileList:
        dataset = Dataset(f)
        years = dataset.variables['year'][:]
        times = dataset.variables['mtime'][:]
        lev = dataset.variables['lev'][:]
        lons = dataset.variables['lon'][:] * np.pi / 180.0
        lats = dataset.variables['lat'][:] * np.pi / 180.0
        if latitudes is None:
            latitudes = lats
            longitudes = lons
            lats_deg = np.degrees(latitudes)
            lons_deg = np.degrees(longitudes)
            lon_idx = np.argmin(np.abs(lons_deg - fixed_lon_deg))
            lat_idx = np.argmin(np.abs(lats_deg - fixed_lat_deg))
            lat_idxs = np.array([lat_idx])
            nLev = len(lev)
        for i in range(len(years)):
            d = datetime.datetime(years[i], 1, 1) + datetime.timedelta(
                float(times[i][0] - 1.),
                float(times[i][1] * 60.0 * 60.0) + float(times[i][2] * 60.0)
            )
            dstr = d.strftime('%Y-%m-%d %H:%M')
            args_list.append((f, i, years, times, lats_deg, lon_idx, lat_idxs, nLev, None, fixed_lon_deg, dstr, frame_idx, varname))
            frame_idx += 1
        dataset.close()
    return args_list, nLev, latitudes, longitudes

def process_all_time_steps(args_list, nLev):
    """Sequentially process all time steps and return arrays."""
    total_steps = len(args_list)
    var_time_height_Z = np.zeros((total_steps, nLev))
    var_time_height = np.zeros((total_steps, nLev))
    timeRange = [None] * total_steps
    var_profiles = [None] * total_steps
    heights = None
    lats_deg = None
    lon_idx = None
    for idx, result in enumerate(map(process_time_step, args_list)):
        global_idx, dstr, Z_profile, var_sel, var_lat_height, Z_lat_height = result
        var_time_height_Z[global_idx, :] = Z_profile
        var_time_height[global_idx, :] = var_sel
        timeRange[global_idx] = dstr
        var_profiles[global_idx] = var_lat_height  # Only the slice needed for plotting
        if heights is None:
            heights = Z_lat_height
        if lats_deg is None:
            lats_deg = args_list[0][4]
        if lon_idx is None:
            lon_idx = args_list[0][5]
    return var_time_height_Z, var_time_height, timeRange, var_profiles, heights, lats_deg, lon_idx

def compute_edges_and_times(NE_time_height_Z, timeRange):
    total_steps, nLev = NE_time_height_Z.shape
    Z_mesh = NE_time_height_Z
    Z_edges = np.zeros((total_steps, nLev+1))
    Z_edges[:,1:-1] = 0.5 * (Z_mesh[:, :-1] + Z_mesh[:, 1:])
    Z_edges[:,0] = Z_mesh[:,0] - 0.5 * (Z_mesh[:,1] - Z_mesh[:,0])
    Z_edges[:,-1] = Z_mesh[:,-1] + 0.5 * (Z_mesh[:,-1] - Z_mesh[:,-2])
    try:
        times_dt = [datetime.datetime.strptime(t, '%Y-%m-%d %H:%M') for t in timeRange]
    except Exception:
        times_dt = timeRange
    import matplotlib.dates as mdates
    time_nums = mdates.date2num(times_dt)
    time_edges = np.zeros(total_steps+1)
    time_edges[1:-1] = 0.5 * (time_nums[:-1] + time_nums[1:])
    time_edges[0] = time_nums[0] - 0.5 * (time_nums[1] - time_nums[0]) if total_steps > 1 else time_nums[0] - 0.5
    time_edges[-1] = time_nums[-1] + 0.5 * (time_nums[-1] - time_nums[-2]) if total_steps > 1 else time_nums[-1] + 0.5
    return Z_edges, time_edges

def save_processed_arrays(filename, var_time_height, Z_edges, time_edges, timeRange, var_time_height_Z=None, var_profiles=None, heights=None, heights_profiles=None, lats_deg=None, lon_idx=None):
    data = {
        'var_time_height': var_time_height,
        'Z_edges': Z_edges,
        'time_edges': time_edges,
        'timeRange': timeRange
    }
    if var_time_height_Z is not None:
        data['var_time_height_Z'] = var_time_height_Z
    if var_profiles is not None:
        data['var_profiles'] = var_profiles
    if heights is not None:
        data['heights'] = heights
    if heights_profiles is not None:
        data['heights_profiles'] = heights_profiles
    if lats_deg is not None:
        data['lats_deg'] = lats_deg
    if lon_idx is not None:
        data['lon_idx'] = lon_idx
    with open(filename, 'wb') as f:
        pickle.dump(data, f)

def load_processed_arrays(filename):
    with open(filename, 'rb') as f:
        return pickle.load(f)

def plot_time_height_NE(NE_time_height_NE, NE_time_height_Z, timeRange, outdir, fixed_lon_deg, fixed_lat_deg, max_time_steps=None, varname='NE'):
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    # Guard: Ensure timeRange has at least two elements for diff
    if len(timeRange) < 2:
        print('Not enough time points for monotonicity check or plotting.')
        return

    # Convert timeRange to matplotlib date numbers
    if isinstance(timeRange[0], str):
        times_dt = [datetime.datetime.strptime(t, '%Y-%m-%d %H:%M') for t in timeRange]
    else:
        times_dt = timeRange
    time_nums = mdates.date2num(times_dt)

    # Remove duplicate times
    _, unique_indices = np.unique(time_nums, return_index=True)
    if len(unique_indices) < len(time_nums):
        print(f'Removing {len(time_nums) - len(unique_indices)} duplicate time entries.')
        unique_indices = np.sort(unique_indices)
        time_nums = time_nums[unique_indices]
        timeRange = [timeRange[i] for i in unique_indices]
        NE_time_height_NE = NE_time_height_NE[unique_indices, :]
        NE_time_height_Z = NE_time_height_Z[unique_indices, :]

    # Diagnostic: Check monotonicity of time and Z arrays
    print('Checking monotonicity of time array...')
    time_diffs = np.diff(time_nums)
    print('Min time diff:', np.min(time_diffs), 'Max time diff:', np.max(time_diffs))
    if not np.all(time_diffs > 0):
        print('WARNING: time array is not strictly increasing! Sorting arrays by time...')
        sort_idx = np.argsort(time_nums)
        time_nums = time_nums[sort_idx]
        timeRange = [timeRange[i] for i in sort_idx]
        NE_time_height_NE = NE_time_height_NE[sort_idx, :]
        NE_time_height_Z = NE_time_height_Z[sort_idx, :]
        # Recompute time_diffs after sorting
        time_diffs = np.diff(time_nums)
        print('After sorting, min time diff:', np.min(time_diffs), 'Max time diff:', np.max(time_diffs))
        if not np.all(time_diffs > 0):
            print('ERROR: Time array is still not strictly increasing after sorting!')
        else:
            print('Time array is now strictly increasing.')
    else:
        print('Time array is strictly increasing.')

    print('Checking monotonicity of Z array (first profile)...')
    z_diffs = np.diff(NE_time_height_Z[0, :])
    print('Min Z diff:', np.min(z_diffs), 'Max Z diff:', np.max(z_diffs))
    if not np.all(z_diffs > 0):
        print('WARNING: Z array (first profile) is not strictly increasing!')
    else:
        print('Z array (first profile) is strictly increasing.')

    # Optionally check all Z profiles
    nonmono_count = 0
    for i in range(NE_time_height_Z.shape[0]):
        if not np.all(np.diff(NE_time_height_Z[i, :]) > 0):
            nonmono_count += 1
    print(f'Number of non-monotonic Z profiles: {nonmono_count} out of {NE_time_height_Z.shape[0]}')

    # Print a sample of the timeRange for inspection
    print('First 5 timeRange entries:', timeRange[:5])
    print('Last 5 timeRange entries:', timeRange[-5:])

    # Print indices and values where time is not increasing
    bad_indices = np.where(time_diffs <= 0)[0]
    if len(bad_indices) > 0:
        print('Indices where time is not increasing:')
        for idx in bad_indices:
            print(f'  Index {idx}: {timeRange[idx]} -> {timeRange[idx+1]} (diff={time_diffs[idx]})')

    # Use centers directly; let pcolormesh infer edges (may warn, but works for visualization)
    if max_time_steps is not None:
        NE_time_height_NE = NE_time_height_NE[:max_time_steps, :]
        NE_time_height_Z = NE_time_height_Z[:max_time_steps, :]
        time_nums = time_nums[:max_time_steps]

    # Use the true 2D Z grid for y-coordinates
    # Compute edges for time and Z
    n_time, n_z = NE_time_height_NE.shape
    time_nums = np.array(time_nums)
    time_edges = np.zeros(n_time + 1)
    time_edges[1:-1] = 0.5 * (time_nums[:-1] + time_nums[1:])
    time_edges[0] = time_nums[0] - 0.5 * (time_nums[1] - time_nums[0]) if n_time > 1 else time_nums[0] - 0.5
    time_edges[-1] = time_nums[-1] + 0.5 * (time_nums[-1] - time_nums[-2]) if n_time > 1 else time_nums[-1] + 0.5
    # Z edges
    Z_edges = np.zeros((n_time, n_z + 1))
    Z_edges[:, 1:-1] = 0.5 * (NE_time_height_Z[:, :-1] + NE_time_height_Z[:, 1:])
    Z_edges[:, 0] = NE_time_height_Z[:, 0] - 0.5 * (NE_time_height_Z[:, 1] - NE_time_height_Z[:, 0])
    Z_edges[:, -1] = NE_time_height_Z[:, -1] + 0.5 * (NE_time_height_Z[:, -1] - NE_time_height_Z[:, -2])
    # Pad Z_edges to (n_time+1, n_z+1) if needed
    if Z_edges.shape[0] == n_time:
        Z_edges_plot = np.vstack([Z_edges, Z_edges[-1:, :]])
    else:
        Z_edges_plot = Z_edges[:n_time+1, :]
    Z_edges_plot = Z_edges_plot[:, :n_z+1]
    T_grid = np.tile(time_edges[:, None], (1, n_z+1))
    print(f"NE shape: {NE_time_height_NE.shape}")
    print(f"T_grid shape: {T_grid.shape}")
    print(f"Z_edges_plot shape: {Z_edges_plot.shape}")
    print(f"C for pcolormesh shape: {(n_time, n_z)}")
    # Get plotting config
    config = VARIABLE_CONFIG.get(varname, VARIABLE_CONFIG['NE'])
    cmap = config['cmap']
    norm_type = config['norm']
    vmin_cfg = config.get('vmin', None)
    vmax_cfg = config.get('vmax', None)
    label = config.get('log_label', varname)

    # Percentile-based scaling (1st/99th percentiles)
    finite_vals = NE_time_height_NE[np.isfinite(NE_time_height_NE)]
    if finite_vals.size > 0:
        vmin_pct = np.percentile(finite_vals, 1)
        vmax_pct = np.percentile(finite_vals, 99)
    else:
        vmin_pct = vmin_cfg if vmin_cfg is not None else 1e-2
        vmax_pct = vmax_cfg if vmax_cfg is not None else 1.0

    # Use config or percentile
    vmin = vmin_cfg if vmin_cfg is not None else vmin_pct
    vmax = vmax_cfg if vmax_cfg is not None else vmax_pct

    print(f"[plot_time_height_NE] Using vmin={vmin:.3g}, vmax={vmax:.3g} for color scaling (percentile-based if not set in config)")

    # Determine normalization
    if norm_type == 'log':
        # Avoid vmin <= 0 for LogNorm
        vmin_eff = max(vmin, 1e-6)
        norm = LogNorm(vmin=vmin_eff, vmax=vmax)
        C = NE_time_height_NE
    elif norm_type == 'symlog':
        linthresh = max(1, 0.01 * np.nanmax(np.abs(NE_time_height_NE)))
        norm = SymLogNorm(linthresh=linthresh, vmin=vmin, vmax=vmax, base=10)
        C = NE_time_height_NE
    else:
        norm = Normalize(vmin=vmin, vmax=vmax)
        C = NE_time_height_NE

    fig, ax = plt.subplots(figsize=(12, 6))
    mesh = ax.pcolormesh(
        T_grid,
        Z_edges_plot,
        C,
        shading='auto',
        cmap=cmap,
        norm=norm
    )
    ax.set_xlabel('Time (UTC)')
    ax.set_ylabel('Height (km)')
    ax.set_title(f'{label} at {fixed_lon_deg}°E, {fixed_lat_deg}°')
    locator = mdates.AutoDateLocator(minticks=6, maxticks=12)
    formatter = mdates.ConciseDateFormatter(locator)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)
    fig.autofmt_xdate()
    fig.colorbar(mesh, ax=ax, label=label)
    ax.set_ylim(np.nanmin(NE_time_height_Z), np.nanmax(NE_time_height_Z))
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f'{varname}_time_height_{fixed_lon_deg}E_{fixed_lat_deg}lat.png'), dpi=200)
    plt.close(fig)

def plot_time_height_dNEdt(NE_time_height_NE, Z_edges, time_edges, outdir, fixed_lon_deg, fixed_lat_deg, varname='NE'):
    # Warn about possible artifacts at duplicate-removed points
    print("WARNING: If you removed duplicate times, dNE/dt will be undefined at those points and may show artifacts or gaps in the plot.")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.colors import SymLogNorm
    dNE_dt = NE_time_height_NE[1:, :] - NE_time_height_NE[:-1, :]
    # Remove duplicate times BEFORE differencing
    time_nums = np.array(time_edges[:-1])  # Use centers for NE arrays
    _, unique_indices = np.unique(time_nums, return_index=True)
    if len(unique_indices) < len(time_nums):
        print(f'Removing {len(time_nums) - len(unique_indices)} duplicate time entries before dNE/dt calculation.')
        unique_indices = np.sort(unique_indices)
        NE_time_height_NE = NE_time_height_NE[unique_indices, :]
        Z_edges = Z_edges[unique_indices, :]
        time_nums = time_nums[unique_indices]
    # Now calculate dNE/dt
    dNE_dt = NE_time_height_NE[1:, :] - NE_time_height_NE[:-1, :]
    time_centers = time_nums[1:]
    n_dt = dNE_dt.shape[0]
    # Check monotonicity of time_centers
    time_diffs = np.diff(time_centers)
    print('dNE/dt plot: Min time diff:', np.min(time_diffs), 'Max time diff:', np.max(time_diffs))
    if not np.all(time_diffs > 0):
        print('WARNING: dNE/dt time array is not strictly increasing! Sorting arrays by time...')
        sort_idx = np.argsort(time_centers)
        sort_idx = sort_idx[sort_idx < dNE_dt.shape[0]]
        time_centers = time_centers[sort_idx]
        dNE_dt = dNE_dt[sort_idx, :]
        Z_edges = Z_edges[sort_idx, :]
        # Recompute time_diffs after sorting
        time_diffs = np.diff(time_centers)
        print('After sorting, min time diff:', np.min(time_diffs), 'Max time diff:', np.max(time_diffs))
        if not np.all(time_diffs > 0):
            print('ERROR: dNE/dt time array is still not strictly increasing after sorting!')
        else:
            print('dNE/dt time array is now strictly increasing.')
    else:
        print('dNE/dt time array is strictly increasing.')

    # Check monotonicity of Z_edges (first profile)
    z_diffs = np.diff(Z_edges[0, :])
    print('dNE/dt plot: Min Z diff:', np.min(z_diffs), 'Max Z diff:', np.max(z_diffs))
    if not np.all(z_diffs > 0):
        print('WARNING: dNE/dt Z array (first profile) is not strictly increasing!')
    else:
        print('dNE/dt Z array (first profile) is strictly increasing.')

    # Compute edges for time and Z
    n_time, n_zp1 = Z_edges.shape
    n_z = n_zp1 - 1
    n_dt = dNE_dt.shape[0]
    # time_centers is length n_dt, need edges of length n_dt+1
    time_edges = np.zeros(n_dt + 1)
    time_edges[1:-1] = 0.5 * (time_centers[:-1] + time_centers[1:])
    time_edges[0] = time_centers[0] - 0.5 * (time_centers[1] - time_centers[0]) if n_dt > 1 else time_centers[0] - 0.5
    time_edges[-1] = time_centers[-1] + 0.5 * (time_centers[-1] - time_centers[-2]) if n_dt > 1 else time_centers[-1] + 0.5
    # Z_edges is already (n_time, n_z+1), but we need to match dNE_dt shape (n_dt, n_z)
    # Ensure Z_edges_plot is (n_dt+1, n_z+1) by padding last row if needed
    if Z_edges.shape[0] == n_dt:
        # Pad one extra row by repeating the last row
        Z_edges_plot = np.vstack([Z_edges, Z_edges[-1:, :]])
    else:
        Z_edges_plot = Z_edges[:n_dt+1, :]
    Z_edges_plot = Z_edges_plot[:, :n_z+1]
    T_grid = np.tile(time_edges[:, None], (1, n_z+1))
    print(f"dNE_dt shape: {dNE_dt.shape}")
    print(f"T_grid shape: {T_grid.shape}")
    print(f"Z_edges_plot shape: {Z_edges_plot.shape}")
    print(f"C for pcolormesh shape: {(n_dt, n_z)}")
    fig, ax = plt.subplots(figsize=(12, 6))
    linthresh = max(1, 0.01 * np.nanmax(np.abs(dNE_dt)))
    norm = SymLogNorm(linthresh=linthresh, vmin=-np.nanmax(np.abs(dNE_dt)), vmax=np.nanmax(np.abs(dNE_dt)), base=10)
    mesh = ax.pcolormesh(
        T_grid,
        Z_edges_plot,
        dNE_dt,
        shading='auto',
        cmap='seismic',
        norm=norm
    )
    ax.set_xlabel('Time (UTC)')
    ax.set_ylabel('Height (km)')
    ax.set_title(f'd({varname})/dt ({varname}[t+1] - {varname}[t]) at {fixed_lon_deg}°E, {fixed_lat_deg}° (symlog)')
    locator = mdates.AutoDateLocator(minticks=6, maxticks=12)
    formatter = mdates.ConciseDateFormatter(locator)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)
    fig.autofmt_xdate()
    fig.colorbar(mesh, ax=ax, label=f'Δ{varname} (symlog)')
    ax.set_ylim(np.nanmin(Z_edges_plot), np.nanmax(Z_edges_plot))
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f'd{varname}dt_time_height_{fixed_lon_deg}E_{fixed_lat_deg}lat_symlog.png'), dpi=200)
    plt.close(fig)

def plot_lat_height_frame(args):
    # Unpack all needed arguments
    (t_idx, VAR, t, vmin, vmax, ymin, ymax, lats_deg, heights, fixed_lon_deg, outdir, varname) = args
    config = VARIABLE_CONFIG.get(varname, VARIABLE_CONFIG['NE'])
    cmap = config['cmap']
    norm_type = config['norm']
    vmin_cfg = config.get('vmin', None)
    vmax_cfg = config.get('vmax', None)
    label = config.get('log_label', varname)

    if norm_type == 'log':
        # Use LogNorm for positive data
        vmin_eff = vmin if vmin is not None else (vmin_cfg if vmin_cfg is not None else np.nanmax([1e-2, np.nanmin(VAR)]))
        vmax_eff = vmax if vmax is not None else (vmax_cfg if vmax_cfg is not None else np.nanmax(VAR))
        norm = LogNorm(vmin=vmin_eff, vmax=vmax_eff)
        C = VAR
    elif norm_type == 'symlog':
        linthresh = max(1, 0.01 * np.nanmax(np.abs(VAR)))
        vmin_eff = vmin if vmin is not None else (vmin_cfg if vmin_cfg is not None else -np.nanmax(np.abs(VAR)))
        vmax_eff = vmax if vmax is not None else (vmax_cfg if vmax_cfg is not None else np.nanmax(np.abs(VAR)))
        norm = SymLogNorm(linthresh=linthresh, vmin=vmin_eff, vmax=vmax_eff, base=10)
        C = VAR
    else:
        vmin_eff = vmin if vmin is not None else vmin_cfg
        vmax_eff = vmax if vmax is not None else vmax_cfg
        norm = Normalize(vmin=vmin_eff, vmax=vmax_eff)
        C = VAR

    fig, ax = plt.subplots(figsize=(10, 6))
    mesh = ax.pcolormesh(
        lats_deg,
        heights,
        C,
        shading='auto',
        cmap=cmap,
        norm=norm
    )
    ax.set_xlabel('Latitude (deg)')
    ax.set_ylabel('Height/Level')
    ax.set_ylim(ymin, ymax)
    ax.set_title(f'{label} at {fixed_lon_deg}°E, {t.strftime('%Y-%m-%d %H:%M')}')
    fig.colorbar(mesh, ax=ax, label=label)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f'{varname}_lat_height_{fixed_lon_deg}E_{t_idx:05d}.png'), dpi=200)
    plt.close(fig)
    gc.collect()

def plot_lat_vs_time_at_alt(data, target_alt_km, outdir, var, fixed_lon_deg):
    var_profiles = data['var_profiles']  # list of (lev, lat) arrays, shape: (nt, nlev, nlat)
    heights_profiles = data.get('heights_profiles', None)  # list of (lev, lat)
    timeRange = data['timeRange']
    lats_deg = data.get('lats_deg', None)
    if var_profiles is None or heights_profiles is None or lats_deg is None:
        print("Error: Pickle file missing required arrays for Step 5.")
        return
    # Stack to arrays: (nt, nlev, nlat)
    VAR = np.stack(var_profiles, axis=0)  # (nt, nlev, nlat)
    HEIGHTS = np.stack(heights_profiles, axis=0)  # (nt, nlev, nlat)
    nt, nlev, nlat = VAR.shape
    # Interpolate along Z for each (time, lat)
    VAR_at_alt = np.full((nt, nlat), np.nan)
    for t in range(nt):
        for j in range(nlat):
            z_profile = HEIGHTS[t, :, j]
            v_profile = VAR[t, :, j]
            mask = np.isfinite(z_profile) & np.isfinite(v_profile)
            if np.sum(mask) >= 2 and (np.nanmin(z_profile[mask]) <= target_alt_km <= np.nanmax(z_profile[mask])):
                try:
                    VAR_at_alt[t, j] = np.interp(target_alt_km, z_profile[mask], v_profile[mask])
                except Exception:
                    VAR_at_alt[t, j] = np.nan
    # Plot lat vs time
    # Convert timeRange to matplotlib date numbers
    if isinstance(timeRange[0], str):
        times_dt = [datetime.datetime.strptime(t, '%Y-%m-%d %H:%M') for t in timeRange]
    else:
        times_dt = timeRange
    time_nums = mdates.date2num(times_dt)
    T_grid, L_grid = np.meshgrid(time_nums, lats_deg, indexing='ij')
    # Choose normalization
    config = VARIABLE_CONFIG.get(var, {'norm': 'log'})
    norm_type = config.get('norm', 'log')
    # Handle vmin/vmax robustly: if percentile fails or is nan, fallback to min/max
    finite_vals = VAR_at_alt[np.isfinite(VAR_at_alt)]
    vmin = np.nanpercentile(VAR_at_alt, 1)
    vmax = np.nanpercentile(VAR_at_alt, 99)
    if not np.isfinite(vmin) or not np.isfinite(vmax):
        raise RuntimeError(f"Invalid data for determining vmin/vmax: VAR_at_alt contains no finite values for {var} at {target_alt_km} km.")
    if norm_type == 'log':
        norm = LogNorm(vmin=max(vmin, 1e-6), vmax=vmax)
    else:
        norm = Normalize(vmin=vmin, vmax=vmax)
    fig, ax = plt.subplots(figsize=(12, 6))
    mesh = ax.pcolormesh(T_grid, L_grid, VAR_at_alt, shading='auto', cmap=config.get('cmap', 'viridis'), norm=norm)
    ax.set_xlabel('Time (UTC)')
    ax.set_ylabel('Latitude (deg)')
    ax.set_title(f"{var} at {target_alt_km} km, lon={fixed_lon_deg}°E")
    locator = mdates.AutoDateLocator(minticks=6, maxticks=12)
    formatter = mdates.ConciseDateFormatter(locator)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)
    fig.autofmt_xdate()
    fig.colorbar(mesh, ax=ax, label=var)
    plt.tight_layout()
    # Store figures in figs/VAR_PROFILE/
    figs_dir = os.path.join(os.path.dirname(outdir), f'{var}_PROFILE')
    os.makedirs(figs_dir, exist_ok=True)
    outname = os.path.join(figs_dir, f"{var}_lat_time_{target_alt_km:.0f}km_{fixed_lon_deg}E.png")
    plt.savefig(outname, dpi=200)
    plt.close(fig)
