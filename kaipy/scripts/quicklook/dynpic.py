#!/usr/bin/env python

"""Create north and south ionospheric potential/FAC plots from smitehist data.

Author
------
Generated from mixpic.py template for smitehist ionospheric data.

Example PBS script to use multiprocessing to make a video on Lou Data Analysis Nodes:

#!/bin/bash
#PBS -N smiteVid
#PBS -j oe
#PBS -lselect=1:ncpus=36:mem=750GB
#PBS -lwalltime=2:00:00
#PBS -q ldan
#PBS -W group_list=s2521
export DATA_DIR="/glade/u/home/phamkh/scratch_de/Oct22_2022_gQtQrQsQ_z7/"
source ~/.bashrc
setPy
cd $PBS_O_WORKDIR
smitepic.py --data-dir $DATA_DIR --var pot --vid --ncpus 36

"""

# Import standard modules
import argparse
import sys
import os
import glob
import tempfile
import gc

# Import supplemental modules
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib import colors, animation
import numpy as np
import xarray as xr
import netCDF4 as nc4
from psutil import cpu_count
from alive_progress import alive_it
from multiprocessing import Pool
import multiprocessing.pool as mpp
import tqdm

# Import cartopy for map projections
import cartopy.crs as ccrs
from cartopy.util import add_cyclic_point

# Import project-specific modules
import kaipy.kaiTools as ktools
import kaipy.kaiViz as kv
import kaipy.kdefs as kd


# Program constants and defaults
description = """Creates multi-panel ionospheric figures from smitehist data.
Shows multiple variables (e.g., potential, FAC) in north polar stereographic projections.
Supports single snapshots or batch video frame generation with parallel processing.
"""

default_data_dir = "./"
default_file_glob = "dynhist*.nc"
default_var = "pot"
default_group = "P"
default_proj = "polar"  # 'flat' or 'polar'

DEFAULT_PLOT_VARS = ["fac", "zigP", "pot"]

# Variable fallback names to handle datasets with alternate naming.
VAR_ALIASES = {
    "fac": ["fac_hl_in", "fac_hl"],
    "fac_hl_in": ["fac", "fac_hl"],
    "zigP": ["zigP_p", "sigmap", "sigma_p", "SigmaP"],
    "pot": ["phi", "potential"],
}

VAR_LABELS = {
    "fac": "FAC",
    "fac_hl_in": "FAC",
    "zigP": "Pedersen Conductance",
    "pot": "Potential",
}


# Global worker context used by multiprocessing workers.
WORKER_CTX = {}


# ============================================================================
# Helper functions
# ============================================================================

def pick_name(names, candidates):
    """Find first matching name from candidates in names."""
    for name in candidates:
        if name in names:
            return name
    raise KeyError(f"Could not find any of {candidates} in {list(names)}")


def get_time_label(da, time_name, i):
    """Get formatted time label for a given timestep."""
    value = da[time_name].isel({time_name: i}).values
    try:
        return np.datetime_as_string(np.asarray(value).astype("datetime64[ns]"), unit="s")
    except Exception:
        return str(value)


def prepare_da(ds, var_name, subtract_global_mean=False):
    """Prepare a data array from dataset with proper dimension ordering.
    
    Parameters
    ----------
    ds : xr.Dataset
        Input dataset
    var_name : str
        Variable name to extract
    subtract_global_mean : bool
        If True, subtract area-weighted global mean (for potential)
        
    Returns
    -------
    da : xr.DataArray
        Prepared data array with dims (time, lat, lon)
    time_name : str
        Name of time dimension
    lat_name : str
        Name of latitude dimension
    lon_name : str
        Name of longitude dimension
    """
    all_names = set(ds.coords) | set(ds.dims) | set(ds.variables)

    lat_name = pick_name(all_names, ["lat", "latitude", "LAT", "Latitude"])
    lon_name = pick_name(all_names, ["lon", "longitude", "LON", "Longitude"])
    time_name = pick_name(all_names, ["time", "Time", "TIME"])

    da = ds[var_name].squeeze(drop=True)

    needed = [time_name, lat_name, lon_name]
    missing = [d for d in needed if d not in da.dims]
    if missing:
        raise ValueError(f"{var_name} is missing required dims {missing}. Found dims: {da.dims}")

    da = da.transpose(time_name, lat_name, lon_name)

    # Handle longitude wrapping
    lon = da[lon_name]
    if np.nanmax(lon.values) > 180:
        new_lon = ((lon + 180) % 360) - 180
        da = da.assign_coords({lon_name: new_lon}).sortby(lon_name)

    # Subtract global mean if requested
    if subtract_global_mean and var_name == "pot":
        weights = xr.DataArray(
            np.cos(np.deg2rad(da[lat_name].values)),
            dims=[lat_name],
            coords={lat_name: da[lat_name]},
        )
        gm = da.weighted(weights).mean(dim=(lat_name, lon_name))
        da = da - gm

    return da, time_name, lat_name, lon_name


def _time_to_numeric(tvals):
    """Convert time coordinates to numeric values for monotonic filtering."""
    arr = np.asarray(tvals)
    try:
        return arr.astype("datetime64[ns]").astype(np.int64)
    except Exception:
        return arr.astype(float)


def format_time_value(value):
    """Format a scalar time coordinate for plot titles."""
    try:
        return np.datetime_as_string(np.asarray(value).astype("datetime64[ns]"), unit="s")
    except Exception:
        return str(value)


def get_ut_hours(time_value):
    """Extract UT hours [0,24) from supported time value formats."""
    arr = np.asarray(time_value)

    # Datetime coordinates (preferred path).
    if np.issubdtype(arr.dtype, np.datetime64):
        t_sec = arr.astype("datetime64[s]").astype(np.int64)
        return float((t_sec % 86400) / 3600.0)

    # Numeric fallback: try to infer units.
    try:
        val = float(arr)
    except Exception:
        return 0.0

    # Likely MJD/JD-like day count with fractional day.
    if abs(val) > 1e4:
        frac_day = val - np.floor(val)
        return float((frac_day * 24.0) % 24.0)

    # Likely hours already.
    if abs(val) <= 48.0:
        return float(val % 24.0)

    # Likely seconds-like value.
    return float(((val % 86400.0) / 3600.0) % 24.0)


def apex_lon_to_mlt_hours(lon_deg, ut_hours):
    """Approximate MLT hours from APEX longitude and UT.

    Uses LT-like relation: MLT ~= (UT + lon/15) mod 24.
    """
    return (np.asarray(lon_deg) / 15.0 + ut_hours) % 24.0


def summarize_index_diagnostics(diag):
    """Build a readable summary for frame-index failures."""
    lines = []
    lines.append(
        "Index summary: "
        f"files_total={diag['files_total']}, "
        f"files_opened={diag['files_opened']}, "
        f"files_with_frames={diag['files_with_frames']}, "
        f"frames_indexed={diag['frames_indexed']}"
    )

    if diag["open_errors"]:
        lines.append("Open/group errors (sample):")
        for path, err in diag["open_errors"][:5]:
            lines.append(f"  - {path}: {err}")

    if diag["missing_vars"]:
        lines.append("Files missing requested variables (sample):")
        for path, missing in diag["missing_vars"][:8]:
            lines.append(f"  - {path}: missing {','.join(missing)}")

    if diag["empty_time"]:
        lines.append("Files with empty time coordinate (sample):")
        for path in diag["empty_time"][:5]:
            lines.append(f"  - {path}")

    return "\n".join(lines)


def resolve_variable_name(ds, requested):
    """Return best available variable name from dataset for requested field."""
    candidates = [requested] + VAR_ALIASES.get(requested, [])
    for cand in candidates:
        if cand in ds.variables:
            return cand
    return None


def extract_hemisphere_slice(da_t, hemisphere, lat_name):
    """Extract NORTH or SOUTH subset from a single-timestep DataArray."""
    hemi_upper = hemisphere.upper()

    hemi_dim = None
    for dim in da_t.dims:
        if "hemi" in dim.lower():
            hemi_dim = dim
            break

    if hemi_dim is not None:
        if hemi_dim in da_t.coords:
            coord_vals = da_t[hemi_dim].values
            chosen = None
            for val in coord_vals:
                sval = str(val).upper()
                if hemi_upper.startswith("N") and sval.startswith("N"):
                    chosen = val
                    break
                if hemi_upper.startswith("S") and sval.startswith("S"):
                    chosen = val
                    break
            if chosen is None:
                idx = 0 if hemi_upper.startswith("N") else min(1, len(coord_vals) - 1)
                chosen = coord_vals[idx]
            da_h = da_t.sel({hemi_dim: chosen})
        else:
            idx = 0 if hemi_upper.startswith("N") else min(1, da_t.sizes[hemi_dim] - 1)
            da_h = da_t.isel({hemi_dim: idx})
    else:
        da_h = da_t
        lat_vals = np.asarray(da_h[lat_name].values)
        if np.any(lat_vals < 0) and np.any(lat_vals > 0):
            if hemi_upper.startswith("N"):
                keep = lat_vals >= 0
            else:
                keep = lat_vals <= 0
            da_h = da_h.isel({lat_name: np.where(keep)[0]})

    return da_h


def build_frame_index(files, group, var_names, verbose=False, require_all_vars=True):
    """Build mapping of global frame index -> (file path, local time index)."""
    frame_index = []
    time_name = None
    lat_name = None
    lon_name = None
    lon = None
    lat = None
    diag = {
        "files_total": len(files),
        "files_opened": 0,
        "files_with_frames": 0,
        "frames_indexed": 0,
        "open_errors": [],
        "missing_vars": [],
        "empty_time": [],
    }

    for path in files:
        try:
            with xr.open_dataset(path, group=group, engine="netcdf4") as ds:
                diag["files_opened"] += 1
                all_names = set(ds.coords) | set(ds.dims) | set(ds.variables)
                if time_name is None:
                    lat_name = pick_name(all_names, ["lat", "latitude", "LAT", "Latitude"])
                    lon_name = pick_name(all_names, ["lon", "longitude", "LON", "Longitude"])
                    time_name = pick_name(all_names, ["time", "Time", "TIME"])
                    lon = np.asarray(ds[lon_name].values)
                    lat = np.asarray(ds[lat_name].values)

                missing = [v for v in var_names if resolve_variable_name(ds, v) is None]
                if missing and require_all_vars:
                    diag["missing_vars"].append((path, missing))
                    continue

                tvals = np.asarray(ds[time_name].values)
                if tvals.size == 0:
                    diag["empty_time"].append(path)
                    continue

                tnum = _time_to_numeric(tvals)
                keep_local = [0]
                running_max = tnum[0]
                for idx in range(1, len(tnum)):
                    if tnum[idx] > running_max:
                        keep_local.append(idx)
                        running_max = tnum[idx]

                for local_idx in keep_local:
                    frame_index.append(
                        {
                            "file": path,
                            "local_idx": int(local_idx),
                            "time_value": tvals[local_idx],
                        }
                    )
                if keep_local:
                    diag["files_with_frames"] += 1
        except Exception as exc:
            diag["open_errors"].append((path, str(exc)))
            if verbose:
                print(f"Warning: skipping {path}: {exc}")

    if time_name is None or lon is None or lat is None:
        raise ValueError("Could not discover coordinate names from input files.")

    lon_sort_idx = None
    lon_processed = lon.copy()
    if np.nanmax(lon_processed) > 180:
        lon_processed = ((lon_processed + 180) % 360) - 180
        lon_sort_idx = np.argsort(lon_processed)
        lon_processed = lon_processed[lon_sort_idx]

    lon_cyc = np.concatenate((lon_processed, [lon_processed[0] + 360.0]))

    north_idx = None
    south_idx = None
    if np.any(lat > 0) and np.any(lat < 0):
        north_idx = np.where(lat >= 0)[0]
        south_idx = np.where(lat <= 0)[0]

    metadata = {
        "time_name": time_name,
        "lat_name": lat_name,
        "lon_name": lon_name,
        "lat": lat,
        "lon_sort_idx": lon_sort_idx,
        "lon_cyc": lon_cyc,
        "north_idx": north_idx,
        "south_idx": south_idx,
    }
    diag["frames_indexed"] = len(frame_index)
    return frame_index, metadata, diag


def init_worker(frame_index, metadata):
    """Initialize per-process shared metadata; workers open only needed file per frame."""
    global WORKER_CTX
    WORKER_CTX = {
        "frame_index": frame_index,
        "metadata": metadata,
        "current_file": None,
        "current_ds": None,
    }


def get_worker_dataset(path, group):
    """Reuse one open dataset handle per worker to reduce open/close overhead."""
    global WORKER_CTX
    cur_path = WORKER_CTX.get("current_file")
    cur_ds = WORKER_CTX.get("current_ds")
    if cur_ds is not None and cur_path == path:
        return cur_ds

    if cur_ds is not None:
        try:
            cur_ds.close()
        except Exception:
            pass
        # Force dereference to trigger cleanup
        WORKER_CTX["current_ds"] = None
        del cur_ds
        gc.collect()

    ds = xr.open_dataset(path, group=group, engine="netcdf4")
    WORKER_CTX["current_file"] = path
    WORKER_CTX["current_ds"] = ds
    return ds


def compute_color_limits(frame_index, metadata, group, var_name, scale=1.0, percentile=98):
    """Compute symmetric color limits from sampled frame slices."""
    if not frame_index:
        return -1.0, 1.0

    time_name = metadata["time_name"]
    lat_name = metadata["lat_name"]
    lon_name = metadata["lon_name"]
    lon_sort_idx = metadata["lon_sort_idx"]

    sample_ids = np.unique(np.linspace(0, len(frame_index) - 1, min(10, len(frame_index)), dtype=int))
    chunks = []

    for sid in sample_ids:
        item = frame_index[int(sid)]
        with xr.open_dataset(item["file"], group=group, engine="netcdf4") as ds:
            resolved = resolve_variable_name(ds, var_name)
            if resolved is None:
                continue
            da = ds[resolved].squeeze(drop=True)
            da_t = da.isel({time_name: item["local_idx"]}).transpose(lat_name, lon_name)
            z = np.asarray(da_t.values)
            if lon_sort_idx is not None:
                z = z[:, lon_sort_idx]
            z = (z * scale)[::2, ::2]
            good = np.isfinite(z)
            if np.any(good):
                chunks.append(np.abs(z[good]).ravel())

    if not chunks:
        return -1.0, 1.0

    sample = np.concatenate(chunks)
    limit = np.nanpercentile(sample, percentile)
    if not np.isfinite(limit) or np.isclose(limit, 0):
        limit = np.nanmax(sample)
    if not np.isfinite(limit) or np.isclose(limit, 0):
        limit = 1.0
    return -float(limit), float(limit)


def frame_arrays(da_t, lat_name, lon_name):
    """Extract and prepare arrays for plotting with cyclic longitude.
    
    Parameters
    ----------
    da_t : xr.DataArray
        Data array for single timestep
    lat_name : str
        Name of latitude dimension
    lon_name : str
        Name of longitude dimension
        
    Returns
    -------
    lon_cyc : ndarray
        Longitude values with cyclic point
    lat : ndarray
        Latitude values
    z_cyc : ndarray
        Data values with cyclic point
    """
    da_t = da_t.transpose(lat_name, lon_name)
    z = da_t.values
    lon = da_t[lon_name].values
    lat = da_t[lat_name].values
    z_cyc, lon_cyc = add_cyclic_point(z, coord=lon, axis=-1)
    return lon_cyc, lat, z_cyc


def style_polar_grid(ax, lat_ticks, lon_ticks, draw_labels=True):
    """Style gridlines for polar stereographic projection."""
    gl = ax.gridlines(
        draw_labels=draw_labels,
        linewidth=0.8,
        color="0.25",
        alpha=0.85,
        linestyle="-",
    )
    gl.xlocator = mticker.FixedLocator(lon_ticks)
    gl.ylocator = mticker.FixedLocator(lat_ticks)
    gl.xlabel_style = {"size": 10, "color": "0.15"}
    gl.ylabel_style = {"size": 10, "color": "0.15"}
    gl.rotate_labels = False
    gl.top_labels = False
    gl.bottom_labels = False
    gl.left_labels = draw_labels
    gl.right_labels = False
    return gl


def add_polar_contours(ax, lon2, lat, z, level_step=10.0):
    """Add contour lines to polar plot."""
    max_abs = float(np.nanmax(np.abs(z)))
    if not np.isfinite(max_abs) or np.isclose(max_abs, 0):
        return

    start = np.floor(-max_abs / level_step) * level_step
    stop = np.ceil(max_abs / level_step) * level_step
    levels = np.arange(start, stop + level_step, level_step)

    neg_levels = levels[levels < 0]
    pos_levels = levels[levels > 0]

    if len(neg_levels):
        ax.contour(
            lon2,
            lat,
            z,
            levels=neg_levels,
            colors="0.15",
            linestyles="dashed",
            linewidths=0.8,
            transform=ccrs.PlateCarree(),
        )


def to_native_polar_coords(lon_deg, lat_deg, hemisphere, use_mlt=False, ut_hours=0.0):
    """Convert lon/lat arrays to native polar-axis coordinates.

    If use_mlt=True, longitude is converted to MLT-based angle before plotting.
    """
    lon_arr = np.asarray(lon_deg)
    if use_mlt:
        # +90 deg phase: noon at top, dawn right, dusk left (CCW convention).
        theta = np.deg2rad(lon_arr + ut_hours * 15.0 + 90.0)
        theta = np.unwrap(theta)
        theta = theta - np.floor(theta[0] / (2.0 * np.pi)) * (2.0 * np.pi)
    else:
        theta = np.deg2rad(lon_arr)
    lat_arr = np.asarray(lat_deg)
    if hemisphere.upper().startswith("N"):
        r = 90.0 - lat_arr
    else:
        r = 90.0 + lat_arr
    return theta, r


def style_native_polar_axis(ax, hemisphere, draw_labels=True):
    """Style a matplotlib polar axis for north/south hemisphere plotting."""
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(1)   # counterclockwise: noon top, dawn right, dusk left
    ax.set_rlim(0.0, 40.0)

    if draw_labels:
        ax.set_thetagrids(np.arange(0, 360, 60), labels=[""] * 6)
        if hemisphere.upper().startswith("N"):
            ax.set_rgrids([10, 20, 30, 40], labels=["80", "70", "60", "50"], angle=22)
        else:
            ax.set_rgrids([10, 20, 30, 40], labels=["-80", "-70", "-60", "-50"], angle=22)
        ax.grid(True, color="0.4", alpha=0.5, linewidth=0.6)
    else:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(True, color="0.6", alpha=0.35, linewidth=0.5)


def add_native_polar_contours(ax, theta, r, z, level_step=10.0):
    """Add contour lines on a native matplotlib polar axis."""
    max_abs = float(np.nanmax(np.abs(z)))
    if not np.isfinite(max_abs) or np.isclose(max_abs, 0):
        return

    start = np.floor(-max_abs / level_step) * level_step
    stop = np.ceil(max_abs / level_step) * level_step
    levels = np.arange(start, stop + level_step, level_step)
    neg_levels = levels[levels < 0]
    pos_levels = levels[levels > 0]

    tt, rr = np.meshgrid(theta, r)
    if len(neg_levels):
        ax.contour(tt, rr, z, levels=neg_levels, colors="0.15", linestyles="dashed", linewidths=0.8)
    if len(pos_levels):
        ax.contour(tt, rr, z, levels=pos_levels, colors="0.15", linestyles="solid", linewidths=0.8)


def plot_panel_polar(ax, ax_n, ax_s, da_t, lat_name, lon_name, vmin, vmax, cmap, scale=1.0, title=""):
    """Plot single variable on north/south polar axes, return colorbar mappable."""
    lon2, lat, z = frame_arrays(da_t, lat_name, lon_name)
    z = z * scale

    # North
    m_n = ax_n.pcolormesh(
        lon2, lat, z,
        transform=ccrs.PlateCarree(),
        shading="auto",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    ax_n.set_extent([-180, 180, 50, 90], ccrs.PlateCarree())
    style_polar_grid(ax_n, lat_ticks=np.arange(50, 91, 10), lon_ticks=np.arange(-180, 181, 60))
    add_polar_contours(ax_n, lon2, lat, z, level_step=10.0)
    ax_n.set_title(title, fontsize=10, fontweight='bold')

    # South
    m_s = ax_s.pcolormesh(
        lon2, lat, z,
        transform=ccrs.PlateCarree(),
        shading="auto",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    ax_s.set_extent([-180, 180, -90, -50], ccrs.PlateCarree())
    style_polar_grid(ax_s, lat_ticks=np.arange(-90, -49, 10), lon_ticks=np.arange(-180, 181, 60))
    add_polar_contours(ax_s, lon2, lat, z, level_step=10.0)
    ax_s.set_title(title, fontsize=10, fontweight='bold')

    return m_n, m_s


# ============================================================================
# Main plotting function
# ============================================================================

def makePlot(i, nStp, args, varDict):
    """Generate a single frame with multiple variable panels and save to disk.
    
    Parameters
    ----------
    i : int
        Frame index
    nStp : int
        Timestep index
    args : argparse.Namespace
        Command-line arguments
    varDict : dict
        Dictionary with plotting configuration
    """
    debug = args.debug
    do_vid = args.vid
    do_overwrite = args.overwrite

    # Extract variables from varDict
    n_pad = varDict.get('n_pad', 6)
    outDir = varDict.get('outDir', 'smiteVid')
    var_names = varDict.get('var_names', [])
    scales = varDict.get('scales', {})
    units_dict = varDict.get('units_dict', {})
    cmaps = varDict.get('cmaps', {})
    vlims = varDict.get('vlims', {})
    fast = varDict.get('fast', True)
    do_contours = varDict.get('contours', False)
    do_grid_labels = varDict.get('grid_labels', False)
    do_sync_writes = varDict.get('sync_writes', False)
    subtract_global_mean = varDict.get('subtract_global_mean', False)
    use_mlt = varDict.get('use_mlt', True)

    if not var_names:
        raise ValueError("No variables to plot!")

    # Resolve frame index and metadata from per-process context.
    frame_index = WORKER_CTX.get("frame_index", [])
    metadata = WORKER_CTX.get("metadata")
    if not frame_index or metadata is None:
        raise RuntimeError("Worker context is not initialized. Call init_worker() first.")

    time_name = metadata["time_name"]
    lat_name = metadata["lat_name"]
    lon_name = metadata["lon_name"]
    lon_sort_idx = metadata["lon_sort_idx"]
    lon2 = metadata["lon_cyc"]
    lat = metadata["lat"]
    north_idx = metadata.get("north_idx")
    south_idx = metadata.get("south_idx")

    if nStp < 0 or nStp >= len(frame_index):
        raise IndexError(f"Frame index {nStp} out of bounds for {len(frame_index)} available frames")

    frame_item = frame_index[nStp]
    source_file = frame_item["file"]
    local_idx = frame_item["local_idx"]
    ut_hours = get_ut_hours(frame_item["time_value"])

    # Get time label for this specific frame.
    time_label = format_time_value(frame_item["time_value"])

    if debug:
        print(f"Frame {i}: step {nStp}, time {time_label}, vars {var_names}")

    # Determine output path
    if do_vid:
        filename = "ionosphere.{:0>{n}d}.png".format(i, n=n_pad)
        outPath = os.path.join(outDir, filename)
        if not do_overwrite and os.path.exists(outPath):
            return
    else:
        outPath = "ionosphere.png"

    # Create figure with mixpic-like layout: top row NORTH, bottom row SOUTH.
    n_cols = max(1, len(var_names))
    fig = plt.figure(figsize=(12, 7.5), facecolor='white')
    fig.patch.set_facecolor('white')
    fig.patch.set_edgecolor('white')

    # Add a compact time title only.
    fig.suptitle(time_label, fontsize=16, fontweight='bold', y=0.95)

    # Create axes for each variable in a grid
    gs = mpl.gridspec.GridSpec(
        2, n_cols, figure=fig,
        left=0.035, right=0.985, top=0.84, bottom=0.06,
        hspace=0.14, wspace=0.05
    )

    north_axes = []
    south_axes = []

    ds = get_worker_dataset(source_file, args.group)
    for panel_idx, var_name in enumerate(var_names):
        if var_name not in ds.variables:
            resolved = resolve_variable_name(ds, var_name)
        else:
            resolved = var_name
        if resolved is None:
            continue

        da = ds[resolved].squeeze(drop=True)
        da_t = da.isel({time_name: local_idx}).transpose(lat_name, lon_name).load()
        z_full = np.asarray(da_t.values)
        lat_full = np.asarray(da_t[lat_name].values)

        scale = scales.get(var_name, 1.0)
        units = units_dict.get(var_name, '')
        cmap = cmaps.get(var_name, 'bwr')
        vmin, vmax = vlims.get(var_name, (-1.0, 1.0))

        label = VAR_LABELS.get(var_name, var_name.upper())
        cb_label = f"{label} ({units})" if units else label

        # Apply potential de-meaning on a single frame using fast NumPy weighting.
        if subtract_global_mean and var_name == 'pot':
            w = np.cos(np.deg2rad(lat_full))[:, None]
            valid = np.isfinite(z_full)
            denom = np.sum(w * valid)
            if denom > 0:
                gm = np.sum(z_full * w * valid) / denom
                z_full = z_full - gm

        if lon_sort_idx is not None:
            z_full = z_full[:, lon_sort_idx]

        # Determine hemisphere slices once per variable.
        if north_idx is not None and south_idx is not None and len(lat_full) == len(lat):
            hemi_slices = {
                "NORTH": (lat_full[north_idx], z_full[north_idx, :]),
                "SOUTH": (lat_full[south_idx], z_full[south_idx, :]),
            }
        else:
            da_fast = xr.DataArray(z_full, dims=[lat_name, lon_name], coords={lat_name: lat_full})
            da_n = extract_hemisphere_slice(da_fast, "NORTH", lat_name)
            da_s = extract_hemisphere_slice(da_fast, "SOUTH", lat_name)
            hemi_slices = {
                "NORTH": (np.asarray(da_n[lat_name].values), np.asarray(da_n.values)),
                "SOUTH": (np.asarray(da_s[lat_name].values), np.asarray(da_s.values)),
            }

        for row_idx, hemi in enumerate(("NORTH", "SOUTH")):
            ax = fig.add_subplot(gs[row_idx, panel_idx], projection='polar')
            ax.set_facecolor('white')
            if hemi == "NORTH":
                north_axes.append(ax)
            else:
                south_axes.append(ax)

            lat_h, z_h = hemi_slices[hemi]
            # Keep ionospheric cap view (|lat| >= 50) to match prior extent behavior.
            if hemi == "NORTH":
                keep = lat_h >= 50.0
            else:
                keep = lat_h <= -50.0
            if not np.any(keep):
                continue

            lat_plot = lat_h[keep]
            z_core = z_h[keep, :] * scale
            z = np.concatenate((z_core, z_core[:, :1]), axis=-1)

            theta, r = to_native_polar_coords(
                lon2,
                lat_plot,
                hemi,
                use_mlt=use_mlt,
                ut_hours=ut_hours,
            )
            tt, rr = np.meshgrid(theta, r)

            m = ax.pcolormesh(
                tt, rr, z,
                shading="auto",
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                rasterized=True,
            )

            style_native_polar_axis(ax, hemi, draw_labels=do_grid_labels)

            # Always draw 10 kV potential contours on potential panels.
            if var_name == 'pot':
                add_native_polar_contours(ax, theta, r, z, level_step=10.0)
            elif do_contours:
                add_native_polar_contours(ax, theta, r, z, level_step=10.0)

            # Add per-panel min/max annotations in bottom corners.
            if np.any(np.isfinite(z_core)):
                zmin = float(np.nanmin(z_core))
                zmax = float(np.nanmax(z_core))
                ax.text(
                    0.01, 0.015, f"min: {zmin:.2f}",
                    transform=ax.transAxes, ha='left', va='bottom',
                    fontsize=7, color='0.15'
                )
                ax.text(
                    0.99, 0.015, f"max: {zmax:.2f}",
                    transform=ax.transAxes, ha='right', va='bottom',
                    fontsize=7, color='0.15'
                )

            cbar = fig.colorbar(
                m,
                ax=ax,
                orientation='horizontal',
                pad=0.02,
                aspect=24,
                shrink=0.86,
            )
            cbar.set_label(cb_label, fontsize=8)
            cbar.ax.tick_params(labelsize=7)

    # Place row labels centered on each hemisphere row.
    if north_axes:
        y_north = 0.5 * (
            min(a.get_position().y0 for a in north_axes) +
            max(a.get_position().y1 for a in north_axes)
        )
        fig.text(
            0.018, y_north, "NORTH",
            rotation=90, va='center', ha='center',
            fontsize=14, fontweight='bold'
        )

    if south_axes:
        y_south = 0.5 * (
            min(a.get_position().y0 for a in south_axes) +
            max(a.get_position().y1 for a in south_axes)
        )
        fig.text(
            0.018, y_south, "SOUTH",
            rotation=90, va='center', ha='center',
            fontsize=14, fontweight='bold'
        )

    # Save figure
    kv.savePic(outPath, bLenX=4, bLenY=4)
    if do_sync_writes:
        fd = os.open(outPath, os.O_WRONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    plt.close(fig)
    # Clear matplotlib's backend to prevent state accumulation
    plt.close("all")
    # Force garbage collection to release arrays and file handles
    gc.collect()
    return 1


def makePlot_wrapper(args_tuple):
    """Wrapper for multiprocessing."""
    i, step_idx, args, varDict = args_tuple
    return makePlot(i, step_idx, args, varDict)


# ============================================================================
# Command-line argument parsing
# ============================================================================

def create_command_line_parser():
    """Create and return command-line argument parser."""
    parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--debug", action="store_true", default=False,
        help="Print debugging output (default: %(default)s)."
    )
    parser.add_argument(
        "--data-dir", type=str, metavar="DIR", default=default_data_dir,
        help="Directory containing smitehist netCDF files (default: %(default)s)"
    )
    parser.add_argument(
        "--file-glob", type=str, metavar="GLOB", default=default_file_glob,
        help="File glob pattern (default: %(default)s)"
    )
    parser.add_argument(
        "--group", type=str, metavar="GROUP", default=default_group,
        help="NetCDF group name (default: %(default)s)"
    )
    parser.add_argument(
        "--vars", type=str, metavar="VAR1,VAR2,...", default=",".join(DEFAULT_PLOT_VARS),
        help="Comma-separated list of variables to plot (default: %(default)s)"
    )
    parser.add_argument(
        "--no-global-mean", action="store_true", default=False,
        help="Don't subtract global mean from potential (default: %(default)s)"
    )
    parser.add_argument(
        "--cmap", type=str, metavar="CMAP", default="bwr",
        help="Colormap name (default: %(default)s)"
    )
    parser.add_argument(
        "-n", type=int, metavar="STEP", default=-1,
        help="Time slice to plot (default: -1 for last step)"
    )
    parser.add_argument(
        "--list-steps", action="store_true", default=False,
        help="Print all available timesteps and exit (default: %(default)s)"
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", default=False,
        help="Print verbose output (default: %(default)s)."
    )
    parser.add_argument(
        "--vid", action="store_true", default=False,
        help="Make a video and store frames in outDir (default: %(default)s)"
    )
    parser.add_argument(
        "--out-dir", type=str, metavar="DIR", default="smiteVid",
        help="Output directory for video frames (default: %(default)s)"
    )
    parser.add_argument(
        "--overwrite", action="store_true", default=False,
        help="Overwrite existing output files (default: %(default)s)"
    )
    parser.add_argument(
        "--ncpus", type=int, metavar="NCPUS", default=1,
        help="Number of parallel processes (default: %(default)s)"
    )
    parser.add_argument(
        "--stride", type=int, metavar="STRIDE", default=1,
        help="Time step stride for video frames (default: %(default)s)"
    )
    parser.add_argument(
        "--percentile", type=float, metavar="PCT", default=98,
        help="Percentile for color limit calculation (default: %(default)s)"
    )
    parser.add_argument(
        "--full-quality", action="store_true", default=False,
        help="Use slower full-quality rendering (grid labels and contours)."
    )
    parser.add_argument(
        "--sync-writes", action="store_true", default=False,
        help="Force fsync after each frame write (slower, safer on unstable filesystems)."
    )
    parser.add_argument(
        "--use-mlt", action="store_true", default=True,
        help="Convert APEX longitude to MLT angle for plotting (default: %(default)s)."
    )
    parser.add_argument(
        "--use-apex-lon", action="store_true", default=False,
        help="Plot using raw APEX longitude angle instead of MLT conversion."
    )
    return parser


# ============================================================================
# Main function
# ============================================================================

def main():
    """Main entry point."""
    global WORKER_CTX

    # Parse arguments
    parser = create_command_line_parser()
    args = parser.parse_args()

    debug = args.debug
    data_dir = args.data_dir
    file_glob = args.file_glob
    group = args.group
    vars_str = args.vars
    subtract_global_mean = not args.no_global_mean
    cmap = args.cmap
    nStp = args.n
    do_list_steps = args.list_steps
    verbose = args.verbose
    do_vid = args.vid
    outDir = args.out_dir
    do_overwrite = args.overwrite
    ncpus = args.ncpus
    stride = args.stride
    percentile = args.percentile
    full_quality = args.full_quality
    sync_writes = args.sync_writes
    use_mlt = args.use_mlt and not args.use_apex_lon

    fast = not full_quality

    # Parse variable names
    var_names = [v.strip() for v in vars_str.split(',')]
    if debug:
        print(f"Variables to plot: {var_names}")

    # Configure display parameters for each variable
    var_config = {
        'pot': {'scale': 1e-3, 'units': 'kV', 'cmap': 'bwr', 'vmin': -100.0, 'vmax': 100.0},
        'fac_hl_in': {'scale': 1e-6, 'units': 'μA/m²', 'cmap': 'bwr', 'vmin': -1.0, 'vmax': 1.0},
        'fac': {'scale': 1e6, 'units': 'μA/m²', 'cmap': 'bwr', 'vmin': -1.0, 'vmax': 1.0},
        'zigP': {'scale': 1.0, 'units': 'S', 'cmap': 'viridis', 'vmin': 0.0, 'vmax': 20.0},
        'current': {'scale': 1.0, 'units': 'A', 'cmap': 'viridis'},
        'eflux': {'scale': 1.0, 'units': 'mW/m²', 'cmap': 'hot'},
        'energy': {'scale': 1.0, 'units': 'keV', 'cmap': 'hot'},
    }

    if debug:
        print(f"Args: {args}")

    # Find files
    pattern = os.path.join(data_dir, file_glob)
    files = sorted(glob.glob(pattern))

    if not files:
        raise FileNotFoundError(f"No files matched: {pattern}")

    if verbose:
        print(f"Found {len(files)} files")

    # Filter readable files
    valid_files = []
    skipped_files = []
    for path in files:
        try:
            with nc4.Dataset(path, "r"):
                pass
            valid_files.append(path)
        except Exception as exc:
            skipped_files.append((path, str(exc)))

    files = valid_files
    if skipped_files:
        print("Skipped unreadable files:")
        for path, reason in skipped_files:
            print(f"  {os.path.basename(path)}: {reason}")

    if not files:
        raise ValueError("No readable files found!")

    if verbose:
        print(f"Building frame index from {len(files)} files...")
    frame_index, metadata, index_diag = build_frame_index(
        files,
        group,
        var_names,
        verbose=verbose,
        require_all_vars=True,
    )
    if not frame_index:
        diag_txt = summarize_index_diagnostics(index_diag)
        raise ValueError(
            "No valid frames found in input files.\n"
            f"Requested vars: {','.join(var_names)}\n"
            f"Group: {group}\n"
            f"{diag_txt}"
        )

    if verbose and (index_diag["missing_vars"] or index_diag["open_errors"]):
        print(summarize_index_diagnostics(index_diag))

    time_name = metadata["time_name"]
    lat_name = metadata["lat_name"]
    lon_name = metadata["lon_name"]

    # Set up matplotlib
    mpl.use('Agg')
    mpl.rc('mathtext', fontset='stixsans', default='regular')
    mpl.rc('font', size=10)
    mpl.rcParams['path.simplify'] = True
    mpl.rcParams['agg.path.chunksize'] = 10000

    if fast:
        if verbose:
            print("Fast mode enabled: keeping grid labels, skipping non-pot contours for speed.")
        contours = False
        grid_labels = True
    else:
        contours = True
        grid_labels = True

    # Compute color limits for each variable
    scales = {}
    units_dict = {}
    cmaps = {}
    vlims = {}

    for var_name in var_names:
        config = var_config.get(var_name, {'scale': 1.0, 'units': '', 'cmap': cmap})
        scale = config['scale']
        units = config['units']
        var_cmap = config['cmap']

        if 'vmin' in config and 'vmax' in config:
            vmin, vmax = float(config['vmin']), float(config['vmax'])
        else:
            vmin, vmax = compute_color_limits(
                frame_index,
                metadata,
                group,
                var_name,
                scale=scale,
                percentile=percentile,
            )

        scales[var_name] = scale
        units_dict[var_name] = units
        cmaps[var_name] = var_cmap
        vlims[var_name] = (vmin, vmax)

        if verbose:
            print(f"{var_name}: scale={scale}, units={units}, limits=[{vmin:.4g}, {vmax:.4g}]")

    # Get available timesteps
    nsteps = len(frame_index)
    available_steps = list(range(nsteps))

    if verbose:
        print(f"Total timesteps: {nsteps}")

    # Handle list request
    if do_list_steps:
        for i in available_steps:
            label = format_time_value(frame_index[i]["time_value"])
            print(f"Step #{i:06d}: {label}")
        sys.exit(0)

    # Handle single plot
    if not do_vid:
        # Determine which step to plot
        if nStp == -1:
            nStp = available_steps[-1]
        if nStp not in available_steps:
            raise ValueError(f"Step {nStp} not found in available steps 0-{nsteps-1}")

        if verbose:
            print(f"Creating single frame for step {nStp}")

        varDict = {
            'n_pad': 0,
            'outDir': '.',
            'var_names': list(var_names),
            'scales': scales,
            'units_dict': units_dict,
            'cmaps': cmaps,
            'vlims': vlims,
            'fast': fast,
            'contours': contours,
            'grid_labels': grid_labels,
            'sync_writes': sync_writes,
            'subtract_global_mean': subtract_global_mean,
            'use_mlt': use_mlt,
        }
        WORKER_CTX = {
            "frame_index": frame_index,
            "metadata": metadata,
        }
        makePlot(0, nStp, args, varDict)

    # Handle video creation
    else:
        if verbose:
            print(f"Creating video frames in {outDir}")

        # Create output directory
        os.makedirs(outDir, exist_ok=True)

        # Get stride indices
        frame_steps = list(range(0, nsteps, stride))
        if not frame_steps:
            frame_steps = [nsteps - 1]

        # Calculate padding for filenames
        n_pad = int(np.log10(len(frame_steps))) + 1 if len(frame_steps) > 1 else 1

        varDict = {
            'n_pad': n_pad,
            'outDir': outDir,
            'var_names': list(var_names),
            'scales': scales,
            'units_dict': units_dict,
            'cmaps': cmaps,
            'vlims': vlims,
            'fast': fast,
            'contours': contours,
            'grid_labels': grid_labels,
            'sync_writes': sync_writes,
            'subtract_global_mean': subtract_global_mean,
            'use_mlt': use_mlt,
        }

        if ncpus == 1:
            # Single-threaded
            WORKER_CTX = {
                "frame_index": frame_index,
                "metadata": metadata,
            }
            for frame_idx, step_idx in enumerate(alive_it(frame_steps, length=kd.barLen, bar=kd.barDef)):
                makePlot(frame_idx, step_idx, args, varDict)

        else:
            # Multi-threaded
            args_list = [
                (frame_idx, step_idx, args, varDict)
                for frame_idx, step_idx in enumerate(frame_steps)
            ]

            ncpus = min(int(ncpus), cpu_count(logical=False))
            if verbose:
                print(f"Using {ncpus} threads")

            with Pool(
                processes=ncpus,
                initializer=init_worker,
                initargs=(frame_index, metadata),
            ) as pool:
                try:
                    for _ in tqdm.tqdm(
                        pool.imap_unordered(makePlot_wrapper, args_list, chunksize=1),
                        total=len(args_list)
                    ):
                        pass
                except Exception as e:
                    print(f"Error in worker process: {e}")
                    pool.terminate()
                    raise

        if verbose:
            print(f"Done! {len(frame_steps)} frames saved to {outDir}")


if __name__ == "__main__":
    main()
