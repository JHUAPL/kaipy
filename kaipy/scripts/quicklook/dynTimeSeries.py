#!/usr/bin/env python
"""
Compute smite ionospheric time series summary.

This script mirrors the output style of remixTimeSeries.py for smite analysis.
It currently reads dynhist files (temporary compatibility), computes CPCP from
potential, computes FAC integrals, and computes hemispheric Joule heating from
Sigma_P * |E|^2 where E is derived from potential gradients.
"""

import argparse
import glob
import os
import pickle

import h5py
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.lines import Line2D
from tqdm import tqdm

import kaipy.kaiViz as kv


def create_command_line_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Create smite ionospheric time-series summary. "
            "Computes CPCP, FAC integrals, and Joule heating for NORTH/SOUTH and writes PNG/PKL/HDF5 outputs."
        )
    )
    parser.add_argument(
        "--data-dir", type=str, default=".",
        help="Directory containing smite/dynhist netCDF files (default: %(default)s)"
    )
    parser.add_argument(
        "--file-glob", type=str, default="dynhist*.nc",
        help="File glob pattern (default: %(default)s)"
    )
    parser.add_argument(
        "--group", type=str, default="P",
        help="NetCDF group name (default: %(default)s)"
    )
    parser.add_argument(
        "--var", type=str, default="pot",
        help="Potential variable name used for CPCP (default: %(default)s)"
    )
    parser.add_argument(
        "--pot-scale", type=float, default=1e-3,
        help="Scale factor applied to pot before CPCP (default: %(default)s, V->kV)"
    )
    parser.add_argument(
        "--min-abs-lat", type=float, default=15.0,
        help="Minimum absolute latitude in degrees used for hemisphere integrations (default: %(default)s)"
    )
    parser.add_argument(
        "--out-prefix", type=str, default="smiteTimeSeries",
        help="Output prefix for png/pkl/h5 (default: %(default)s)"
    )
    parser.add_argument(
        "--fac-var", type=str, default="fac_hl_in",
        help="FAC variable name (default: %(default)s)"
    )
    parser.add_argument(
        "--fac-scale", type=float, default=1e-6,
        help="Scale applied to sum(fac*area) to convert to MA (default: %(default)s, assumes fac in A/m²)"
    )
    parser.add_argument(
        "--sigp-var", type=str, default="zigP",
        help="Pedersen conductance variable name for Joule heating (default: %(default)s)"
    )
    parser.add_argument(
        "--jh-pot-var", type=str, default="pot",
        help="Potential variable name used to compute E for Joule heating (default: %(default)s)"
    )
    parser.add_argument(
        "--jh-scale", type=float, default=1e-9,
        help="Scale applied to sum(SigmaP*E^2*area) to convert W to GW (default: %(default)s)"
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", default=False,
        help="Verbose output"
    )
    return parser


def pick_name(names, candidates):
    for name in candidates:
        if name in names:
            return name
    raise KeyError(f"Could not find any of {candidates} in {list(names)}")


def get_meta(path, group):
    with xr.open_dataset(path, group=group, engine="netcdf4") as ds:
        all_names = set(ds.coords) | set(ds.dims) | set(ds.variables)
        time_name = pick_name(all_names, ["time", "Time", "TIME"])
        lat_name = pick_name(all_names, ["lat", "latitude", "LAT", "Latitude"])
        lon_name = pick_name(all_names, ["lon", "longitude", "LON", "Longitude"])
    return time_name, lat_name, lon_name


def keep_monotonic_indices(time_values):
    arr = np.asarray(time_values)
    if np.issubdtype(arr.dtype, np.datetime64):
        tnum = arr.astype("datetime64[ns]").astype(np.int64)
    else:
        tnum = arr.astype(float)

    keep = [0] if len(tnum) else []
    if not keep:
        return keep

    running_max = tnum[0]
    for i in range(1, len(tnum)):
        if tnum[i] > running_max:
            keep.append(i)
            running_max = tnum[i]
    return keep


def split_hemispheres(da_t, lat_name, min_abs_lat=15.0):
    """Return north and south slices for a single-time DataArray."""
    lat_vals = np.asarray(da_t[lat_name].values)

    def select_lat_band(arr, is_north):
        vals = np.asarray(arr[lat_name].values)
        if is_north:
            idx = np.where(vals >= min_abs_lat)[0]
        else:
            idx = np.where(vals <= -min_abs_lat)[0]

        # Some grids may already be hemisphere-only with unsigned latitudes.
        if len(idx) == 0:
            idx = np.where(np.abs(vals) >= min_abs_lat)[0]

        if len(idx) == 0:
            return arr
        return arr.isel({lat_name: idx})

    hemi_dim = None
    for d in da_t.dims:
        if "hemi" in d.lower():
            hemi_dim = d
            break

    if hemi_dim is not None:
        if hemi_dim in da_t.coords:
            vals = da_t[hemi_dim].values

            def pick_hemi(prefix, default_idx):
                for v in vals:
                    if str(v).upper().startswith(prefix):
                        return da_t.sel({hemi_dim: v})
                return da_t.isel({hemi_dim: default_idx})

            north = select_lat_band(pick_hemi("N", 0), is_north=True)
            south = select_lat_band(pick_hemi("S", min(1, len(vals) - 1)), is_north=False)
            return north, south

        north = select_lat_band(da_t.isel({hemi_dim: 0}), is_north=True)
        south = select_lat_band(da_t.isel({hemi_dim: min(1, da_t.sizes[hemi_dim] - 1)}), is_north=False)
        return north, south

    if np.any(lat_vals >= 0) and np.any(lat_vals <= 0):
        north_idx = np.where(lat_vals >= min_abs_lat)[0]
        south_idx = np.where(lat_vals <= -min_abs_lat)[0]

        if len(north_idx) == 0:
            north_idx = np.where(lat_vals >= 0)[0]
        if len(south_idx) == 0:
            south_idx = np.where(lat_vals <= 0)[0]

        north = da_t.isel({lat_name: north_idx})
        south = da_t.isel({lat_name: south_idx})
        return north, south

    # Fallback: if we cannot split by sign, apply absolute-lat cutoff to both.
    idx = np.where(np.abs(lat_vals) >= min_abs_lat)[0]
    if len(idx) == 0:
        return da_t, da_t
    band = da_t.isel({lat_name: idx})
    return band, band


def cpcp_from_array(arr):
    good = np.isfinite(arr)
    if not np.any(good):
        return np.nan
    vals = arr[good]
    return float(np.nanmax(vals) - np.nanmin(vals))


def compute_cell_areas(lat_vals, lon_vals, R_m=6.371e6):
    """Compute cell areas (m²) for a lat/lon grid with possibly non-uniform spacing."""
    lat_rad = np.deg2rad(lat_vals)
    lon_rad = np.deg2rad(lon_vals)
    dlat = np.abs(np.gradient(lat_rad))
    dlon = np.abs(np.gradient(lon_rad))
    cos_lat = np.abs(np.cos(lat_rad))
    return R_m ** 2 * np.outer(cos_lat * dlat, dlon)


def fac_integrals(fac_arr, areas, scale):
    """Integrate FAC over a hemisphere, returning positive and negative parts."""
    valid = np.isfinite(fac_arr)
    pos_mask = valid & (fac_arr > 0)
    neg_mask = valid & (fac_arr < 0)
    pos = float(np.sum(fac_arr[pos_mask] * areas[pos_mask])) * scale
    neg = float(np.sum(fac_arr[neg_mask] * areas[neg_mask])) * scale
    return pos, neg


def electric_field_squared_from_potential(phi, lat_vals, lon_vals, R_m=6.371e6):
    """Compute |E|^2 from potential on a sphere using coordinate-aware gradients.

    phi is 2-D with dims (lat, lon), lat/lon are 1-D degree arrays. Spacing may be
    non-uniform in space but is assumed constant in time.
    """
    lat_rad = np.deg2rad(lat_vals)
    lon_rad = np.deg2rad(lon_vals)

    dphi_dlat = np.gradient(phi, lat_rad, axis=0)
    dphi_dlon = np.gradient(phi, lon_rad, axis=1)

    cos_lat = np.cos(lat_rad)
    cos_lat = np.where(np.abs(cos_lat) < 1e-6, np.nan, cos_lat)

    e_lat = -(1.0 / R_m) * dphi_dlat
    e_lon = -(1.0 / (R_m * cos_lat[:, None])) * dphi_dlon
    return e_lat ** 2 + e_lon ** 2


def integrate_joule_heating(sigp, e2, areas, scale):
    """Integrate Sigma_P * |E|^2 over area and scale (default W->GW)."""
    q = sigp * e2
    valid = np.isfinite(q) & np.isfinite(areas)
    if not np.any(valid):
        return np.nan
    return float(np.sum(q[valid] * areas[valid])) * scale


def resolve_first_available(ds, candidates):
    for cand in candidates:
        if cand in ds.variables:
            return cand
    return None


def main():
    parser = create_command_line_parser()
    args = parser.parse_args()

    pattern = os.path.join(args.data_dir, args.file_glob)
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matched: {pattern}")

    time_name, lat_name, lon_name = get_meta(files[0], args.group)

    with xr.open_dataset(files[0], group=args.group, engine="netcdf4") as ds0:
        lat_all = np.asarray(ds0[lat_name].values)
        lon_all = np.asarray(ds0[lon_name].values)

        fac_fallbacks = [args.fac_var, "fac_hl_in", "fac_hl_out", "fac"]
        fac_var_resolved = resolve_first_available(ds0, fac_fallbacks)

        sigp_fallbacks = [args.sigp_var, "zigP", "sigP", "SigmaP", "sigma_p"]
        sigp_var_resolved = resolve_first_available(ds0, sigp_fallbacks)

        jh_pot_fallbacks = [args.jh_pot_var, "pot", "phi", "potential"]
        jh_pot_var_resolved = resolve_first_available(ds0, jh_pot_fallbacks)

    north_lat_idx = np.where(lat_all >= args.min_abs_lat)[0]
    south_lat_idx = np.where(lat_all <= -args.min_abs_lat)[0]
    if len(north_lat_idx) == 0:
        north_lat_idx = np.where(lat_all >= 0)[0]
    if len(south_lat_idx) == 0:
        south_lat_idx = np.where(lat_all <= 0)[0]

    areas_north = compute_cell_areas(lat_all[north_lat_idx], lon_all)
    areas_south = compute_cell_areas(lat_all[south_lat_idx], lon_all)

    if args.verbose:
        print(f"North area cells: {areas_north.shape}, total = {areas_north.sum():.3e} m²")
        print(f"South area cells: {areas_south.shape}, total = {areas_south.sum():.3e} m²")
        print(f"FAC variable: {fac_var_resolved}")
        print(f"SigmaP variable: {sigp_var_resolved}")
        print(f"JH potential variable: {jh_pot_var_resolved}")

    if fac_var_resolved is None:
        print(f"Warning: FAC variable not found ({fac_fallbacks}). FAC will be NaN.")
    if sigp_var_resolved is None or jh_pot_var_resolved is None:
        print("Warning: Missing SigmaP or potential variable for Joule heating. JH will be NaN.")

    times = []
    cpcp_n = []
    cpcp_s = []
    ifac_pos_n = []
    ifac_neg_n = []
    ifac_pos_s = []
    ifac_neg_s = []
    jh_n = []
    jh_s = []

    for path in tqdm(files, desc="Files"):
        with xr.open_dataset(path, group=args.group, engine="netcdf4") as ds:
            if args.var not in ds.variables:
                if args.verbose:
                    print(f"Skipping {path}: missing variable {args.var}")
                continue

            tvals = np.asarray(ds[time_name].values)
            keep_idx = keep_monotonic_indices(tvals)
            if not keep_idx:
                continue

            da = ds[args.var].squeeze(drop=True)
            needed = [time_name, lat_name, lon_name]
            missing = [d for d in needed if d not in da.dims]
            if missing:
                if args.verbose:
                    print(f"Skipping {path}: {args.var} missing dims {missing}")
                continue

            da_fac = None
            if fac_var_resolved and fac_var_resolved in ds.variables:
                da_fac = ds[fac_var_resolved].squeeze(drop=True)
                if any(d not in da_fac.dims for d in [time_name, lat_name, lon_name]):
                    da_fac = None

            da_sigp = None
            if sigp_var_resolved and sigp_var_resolved in ds.variables:
                da_sigp = ds[sigp_var_resolved].squeeze(drop=True)
                if any(d not in da_sigp.dims for d in [time_name, lat_name, lon_name]):
                    da_sigp = None

            da_pot_jh = None
            if jh_pot_var_resolved and jh_pot_var_resolved in ds.variables:
                if jh_pot_var_resolved == args.var:
                    da_pot_jh = da
                else:
                    da_pot_jh = ds[jh_pot_var_resolved].squeeze(drop=True)
                if any(d not in da_pot_jh.dims for d in [time_name, lat_name, lon_name]):
                    da_pot_jh = None

            for local_idx in keep_idx:
                da_t = da.isel({time_name: local_idx}).transpose(lat_name, lon_name)
                north, south = split_hemispheres(da_t, lat_name, min_abs_lat=args.min_abs_lat)

                n_arr = np.asarray(north.values) * args.pot_scale
                s_arr = np.asarray(south.values) * args.pot_scale

                times.append(tvals[local_idx])
                cpcp_n.append(cpcp_from_array(n_arr))
                cpcp_s.append(cpcp_from_array(s_arr))

                if da_fac is not None:
                    fac_t = np.asarray(da_fac.isel({time_name: local_idx}).transpose(lat_name, lon_name).values)
                    fac_n = fac_t[north_lat_idx, :]
                    fac_s = fac_t[south_lat_idx, :]
                    pos_n, neg_n = fac_integrals(fac_n, areas_north, args.fac_scale)
                    pos_s, neg_s = fac_integrals(fac_s, areas_south, args.fac_scale)
                else:
                    pos_n = neg_n = pos_s = neg_s = np.nan

                if da_sigp is not None and da_pot_jh is not None:
                    sigp_t = np.asarray(da_sigp.isel({time_name: local_idx}).transpose(lat_name, lon_name).values)
                    pot_t = np.asarray(da_pot_jh.isel({time_name: local_idx}).transpose(lat_name, lon_name).values)
                    e2_t = electric_field_squared_from_potential(pot_t, lat_all, lon_all)
                    jh_n_val = integrate_joule_heating(sigp_t[north_lat_idx, :], e2_t[north_lat_idx, :], areas_north, args.jh_scale)
                    jh_s_val = integrate_joule_heating(sigp_t[south_lat_idx, :], e2_t[south_lat_idx, :], areas_south, args.jh_scale)
                else:
                    jh_n_val = np.nan
                    jh_s_val = np.nan

                ifac_pos_n.append(pos_n)
                ifac_neg_n.append(neg_n)
                ifac_pos_s.append(pos_s)
                ifac_neg_s.append(neg_s)
                jh_n.append(jh_n_val)
                jh_s.append(jh_s_val)

    if not times:
        raise ValueError("No valid timesteps found to compute CPCP.")

    times_np = np.asarray(times)
    order = np.argsort(times_np)
    times_np = times_np[order]
    cpcp_n = np.asarray(cpcp_n)[order]
    cpcp_s = np.asarray(cpcp_s)[order]
    ifac_pos_n = np.asarray(ifac_pos_n)[order]
    ifac_neg_n = -np.asarray(ifac_neg_n)[order]
    ifac_pos_s = np.asarray(ifac_pos_s)[order]
    ifac_neg_s = -np.asarray(ifac_neg_s)[order]
    jh_n = np.asarray(jh_n)[order]
    jh_s = np.asarray(jh_s)[order]

    cpcp = {
        "NORTH": cpcp_n,
        "SOUTH": cpcp_s,
        "units": "kV",
        "name": r"$\Phi$",
    }
    ipfac = {
        "NORTH": ifac_pos_n,
        "SOUTH": ifac_pos_s,
        "NORTH_pos": ifac_pos_n,
        "NORTH_neg": ifac_neg_n,
        "SOUTH_pos": ifac_pos_s,
        "SOUTH_neg": ifac_neg_s,
        "units": "MA",
        "name": "FAC",
    }
    hp = {
        "NORTH": jh_n,
        "SOUTH": jh_s,
        "units": "GW",
        "name": "Joule Heating",
    }

    fig = plt.figure(figsize=(10, 10), facecolor="white")
    gs = fig.add_gridspec(3, 1)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
    ax3 = fig.add_subplot(gs[2, 0], sharex=ax1)
    ax1.set_facecolor("white")
    ax2.set_facecolor("white")
    ax3.set_facecolor("white")

    ax1.plot(times_np, cpcp["NORTH"], label="NORTH")
    ax1.plot(times_np, cpcp["SOUTH"], label="SOUTH")
    kv.SetAxLabs(ax1, None, cpcp["name"] + " [" + cpcp["units"] + "]")
    ax1.legend(loc="best")

    fac_has_data = np.any(np.isfinite(ipfac["NORTH"])) or np.any(np.isfinite(ipfac["SOUTH"]))
    if fac_has_data:
        ln_n = ax2.plot(times_np, ipfac["NORTH_pos"])
        ln_s = ax2.plot(times_np, ipfac["SOUTH_pos"])
        ax2.plot(times_np, ipfac["NORTH_neg"], linestyle="--", color=ln_n[0].get_color())
        ax2.plot(times_np, ipfac["SOUTH_neg"], linestyle="--", color=ln_s[0].get_color())
        ax2.axhline(0, color="0.6", linewidth=0.7, linestyle=":")
        ax2.legend(
            handles=[Line2D([0], [0], color="k", linestyle="-", label="+"),
                     Line2D([0], [0], color="k", linestyle="--", label="\u2212")],
            loc="best", fontsize=8,
        )
    else:
        ax2.text(0.5, 0.5, "FAC not found in files", transform=ax2.transAxes,
                 ha="center", va="center", fontsize=10, color="0.35")
    kv.SetAxLabs(ax2, None, ipfac["name"] + " [" + ipfac["units"] + "]", doLeft=False)

    jh_has_data = np.any(np.isfinite(hp["NORTH"])) or np.any(np.isfinite(hp["SOUTH"]))
    if jh_has_data:
        ax3.plot(times_np, hp["NORTH"], label="NORTH")
        ax3.plot(times_np, hp["SOUTH"], label="SOUTH")
    else:
        ax3.text(0.5, 0.5, "Joule heating not available", transform=ax3.transAxes,
                 ha="center", va="center", fontsize=10, color="0.35")
    kv.SetAxLabs(ax3, "UT", hp["name"] + " [" + hp["units"] + "]")
    kv.SetAxDate(ax3)

    ax1.set_title(f"smite CPCP/FAC/Joule summary from dynhist ({args.var})")
    fig.tight_layout(pad=1.0)

    png_path = os.path.join(args.data_dir, args.out_prefix + ".png")
    pkl_path = os.path.join(args.data_dir, args.out_prefix + ".pkl")
    h5_path = os.path.join(args.data_dir, args.out_prefix + ".h5")

    fig.savefig(
        png_path,
        dpi=300,
        facecolor="white",
        edgecolor="white",
        bbox_inches="tight",
        pad_inches=0.06,
    )

    with open(pkl_path, "wb") as fh:
        pickle.dump([cpcp, ipfac, hp, times_np], fh)

    with h5py.File(h5_path, "w") as f:
        if np.issubdtype(times_np.dtype, np.datetime64):
            t_store = times_np.astype("datetime64[ns]").astype(np.int64)
            dset = f.create_dataset("time_ns", data=t_store)
            dset.attrs["units"] = "ns since 1970-01-01"
        else:
            dset = f.create_dataset("time", data=times_np.astype(float))
            dset.attrs["units"] = "native"

        for hemi in ("NORTH", "SOUTH"):
            d = f.create_dataset("cpcp" + hemi, data=cpcp[hemi])
            d.attrs["units"] = cpcp["units"]
            d.attrs["name"] = cpcp["name"]

            d = f.create_dataset("ipfac" + hemi, data=ipfac[hemi])
            d.attrs["units"] = ipfac["units"]
            d.attrs["name"] = ipfac["name"]
            d.attrs["description"] = "Integral of positive FAC over hemisphere"

            d = f.create_dataset("ipfac" + hemi + "_pos", data=ipfac[hemi + "_pos"])
            d.attrs["units"] = ipfac["units"]
            d.attrs["description"] = "Integral of positive (inward) FAC"

            d = f.create_dataset("ipfac" + hemi + "_neg", data=ipfac[hemi + "_neg"])
            d.attrs["units"] = ipfac["units"]
            d.attrs["description"] = "Integral of negative (outward) FAC, sign flipped positive in output"

            d = f.create_dataset("hp" + hemi, data=hp[hemi])
            d.attrs["units"] = hp["units"]
            d.attrs["name"] = hp["name"]
            d.attrs["description"] = "Hemispherically integrated Joule heating: sum(SigmaP*|E|^2*dA)"


if __name__ == "__main__":
    main()
