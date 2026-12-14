#!/usr/bin/env python
"""
Compare REMIX time series from multiple runs.

Loads remixTimeSeries.pkl (written by remixTimeSeries) from each run directory and plots them together with two panels:
- Top: Northern hemisphere
- Bottom: Southern hemisphere

Each panel shows all runs overlaid for the selected variable.
"""

import argparse
import os
import pickle
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
import kaipy.kaiViz as kv

# Pickle written by remixTimeSeries into each run directory
PKL_NAME = "remixTimeSeries.pkl"


def load_pickle(pkl_path):
    """Load pickle file containing [cpcp, ipfac, hp, times, jh]."""
    with open(pkl_path, "rb") as fh:
        data = pickle.load(fh)
    return data


def normalize_times(times):
    """Convert time array to numeric format for comparison."""
    times = np.asarray(times)
    if np.issubdtype(times.dtype, np.datetime64):
        # Convert datetime64 to numeric (nanoseconds since epoch)
        return times.astype("datetime64[ns]").astype(np.int64)
    elif isinstance(times[0], datetime):
        # Convert datetime.datetime to numeric timestamp
        return np.array([t.timestamp() for t in times])
    else:
        # Already numeric
        return times.astype(float)


def create_command_line_parser():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description=(
            "Compare multiple runs by plotting their time series on the same panels. "
            f"Loads the {PKL_NAME} written by remixTimeSeries from each run directory."
        )
    )
    parser.add_argument(
        "-d", type=str, nargs="+", metavar="directory", default=[os.getcwd()],
        help=f"Space-separated list of run directories containing {PKL_NAME} (default: current directory)"
    )
    parser.add_argument(
        "--labels", type=str, nargs="+", metavar="label", default=None,
        help="Labels matching each directory order. If omitted, directory names are used."
    )
    parser.add_argument(
        "--var", type=str, default="cpcp",
        choices=["cpcp", "ipfac", "hp", "jh"],
        help="Variable to plot (default: %(default)s)"
    )
    parser.add_argument(
        "--trange", type=str, nargs="+", default=["common"], metavar="TRANGE",
        help="Time range to plot, one of:\n"
             "  common     : truncate to the span where all runs have data (default)\n"
             "  full       : earliest start to latest end of any run\n"
             "  START END  : user-specified UT range in ISO format, e.g.\n"
             "               2024-05-10T12:00 2024-05-11T06:00"
    )
    parser.add_argument(
        "--out-prefix", type=str, default="comparison",
        help="Output prefix for PNG, saved as <prefix>_<var>.png (default: %(default)s)"
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", default=False,
        help="Verbose output"
    )
    return parser


def parse_trange(parser, trange):
    """Validate --trange, returning 'common', 'full', or a (start, end) datetime tuple."""
    if len(trange) == 1 and trange[0] in ("common", "full"):
        return trange[0]
    if len(trange) == 2:
        try:
            tstart, tend = (datetime.fromisoformat(t) for t in trange)
        except ValueError as e:
            parser.error(f"--trange: could not parse time ({e}), use ISO format e.g. 2024-05-10T12:00")
        if tstart >= tend:
            parser.error(f"--trange: START ({tstart}) must be before END ({tend})")
        return (tstart, tend)
    parser.error("--trange expects 'common', 'full', or two times START END")


def main():
    parser = create_command_line_parser()
    args = parser.parse_args()
    trange = parse_trange(parser, args.trange)

    dirs = args.d
    labels = args.labels

    # Auto-generate labels from directory basenames if none or mismatched count are provided
    if labels is None or len(labels) != len(dirs):
        if labels is not None:
            print(f"WARNING: Got {len(labels)} labels for {len(dirs)} directories, using directory names instead.")
        labels = [os.path.basename(os.path.normpath(d)) for d in dirs]

    # Pickle layout: [cpcp, ipfac, hp, times, jh], jh only present in newer remixTimeSeries output
    var_index = {"cpcp": 0, "ipfac": 1, "hp": 2, "jh": 4}[args.var]

    # Load pickle files and select the requested variable from each
    runs = []
    for d, label in zip(dirs, labels):
        pkl = os.path.join(d, PKL_NAME)
        if not os.path.exists(pkl):
            print(f"Skipping missing file: {pkl}")
            continue
        if args.verbose:
            print(f"Loading {pkl}...")
        data = load_pickle(pkl)
        if var_index >= len(data):
            raise SystemExit(f"{pkl} has no '{args.var}' entry, rerun remixTimeSeries to regenerate it.")
        var = data[var_index]
        # Drop the first step, it is generally a startup artifact (as in remixTimeSeries)
        times = np.asarray(data[3][1:])
        var = {**var, "NORTH": np.asarray(var["NORTH"][1:]), "SOUTH": np.asarray(var["SOUTH"][1:])}
        if args.verbose:
            print(f"{label}: {len(times)} time steps")
        runs.append((label, var, times))

    if not runs:
        raise SystemExit(f"No {PKL_NAME} found in any of the given directories.")

    var0 = runs[0][1]
    var_name = var0.get("name", args.var)
    var_units = var0.get("units", "")
    if args.verbose:
        print(f"Plotting variable: {var_name}")

    # Determine x-axis limits from the start/end times of all runs
    starts = [times.min() for _, _, times in runs]
    ends = [times.max() for _, _, times in runs]
    if trange == "common":
        tmin, tmax = max(starts), min(ends)
        if tmin > tmax:
            raise SystemExit("Runs have no overlapping time range, try --trange full.")
    elif trange == "full":
        tmin, tmax = min(starts), max(ends)
    else:
        tmin, tmax = trange

    # Truncate each run to the plotted window so y-limits reflect only plotted data
    if trange != "full":
        for i, (label, var, times) in enumerate(runs):
            I = (times >= tmin) & (times <= tmax)
            if not I.any():
                print(f"WARNING: {label} has no data between {tmin} and {tmax}")
            runs[i] = (label, {**var, "NORTH": var["NORTH"][I], "SOUTH": var["SOUTH"][I]}, times[I])
    if args.verbose:
        mode = trange if isinstance(trange, str) else "user"
        print(f"Using {mode} time range: {tmin} to {tmax}")

    # Create figure with two panels (North and South)
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), facecolor="white")
    fig.suptitle(f"Comparison: {var_name} [NORTH / SOUTH]", fontsize=14, fontweight="bold")

    for ax, hemi, title in zip(axes, ["NORTH", "SOUTH"], ["Northern Hemisphere", "Southern Hemisphere"]):
        for label, var, times in runs:
            ax.plot(times, var[hemi], label=label, linewidth=2)
        ax.set_ylabel(f"{var_name} [{var_units}]")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")
        ax.set_facecolor("white")
        ax.set_xlim(tmin, tmax)

    # Format x-axis as time if applicable
    kv.SetAxDate(axes[1])
    axes[0].set_xticklabels([])

    fig.tight_layout(pad=1.0)

    png_path = f"{args.out_prefix}_{args.var}.png"
    if args.verbose:
        print(f"Saving to {png_path}...")
    fig.savefig(
        png_path,
        dpi=300,
        facecolor="white",
        edgecolor="white",
        bbox_inches="tight",
        pad_inches=0.06,
    )

    print(f"Saved comparison plot to {png_path}")


if __name__ == "__main__":
    main()
