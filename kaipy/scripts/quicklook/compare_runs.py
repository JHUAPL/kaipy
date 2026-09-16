#!/usr/bin/env python
"""
Compare two time series runs (e.g., dynTimeSeries and mixTimeSeries).

Loads two pickle files and plots them together with two panels:
- Top: Northern hemisphere
- Bottom: Southern hemisphere

Each panel shows both runs overlaid for the selected variable.
"""

import argparse
import pickle
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
import kaipy.kaiViz as kv


def load_pickle(pkl_path):
    """Load pickle file containing [var_dict1, var_dict2, var_dict3, times_np]."""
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
        description=(
            "Compare two time series runs by plotting them on the same panels. "
            "Loads pickle files from dynTimeSeries or similar scripts."
        )
    )
    parser.add_argument(
        "pkl1", type=str,
        help="Path to first pickle file (e.g., smiteTimeSeries.pkl)"
    )
    parser.add_argument(
        "pkl2", type=str,
        help="Path to second pickle file (e.g., mixTimeSeries.pkl)"
    )
    parser.add_argument(
        "--label1", type=str, default="Run 1",
        help="Label for first run (default: %(default)s)"
    )
    parser.add_argument(
        "--label2", type=str, default="Run 2",
        help="Label for second run (default: %(default)s)"
    )
    parser.add_argument(
        "--var", type=str, default="cpcp",
        choices=["cpcp", "ipfac", "jh"],
        help="Variable to plot (default: %(default)s)"
    )
    parser.add_argument(
        "--out-prefix", type=str, default="comparison",
        help="Output prefix for PNG (default: %(default)s)"
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", default=False,
        help="Verbose output"
    )
    return parser


def main():
    parser = create_command_line_parser()
    args = parser.parse_args()

    # Load pickle files
    if args.verbose:
        print(f"Loading {args.pkl1}...")
    data1 = load_pickle(args.pkl1)
    var_dicts1 = data1[:3]  # [var1_dict, var2_dict, var3_dict]
    times1 = data1[3]

    if args.verbose:
        print(f"Loading {args.pkl2}...")
    data2 = load_pickle(args.pkl2)
    var_dicts2 = data2[:3]
    times2 = data2[3]

    # Select which variable to plot based on --var argument
    var_index = {"cpcp": 0, "ipfac": 1, "jh": 2}[args.var]
    var1 = var_dicts1[var_index]
    var2 = var_dicts2[var_index]

    if args.verbose:
        print(f"Plotting variable: {var1.get('name', args.var)}")
        print(f"Run 1: {len(times1)} time steps")
        print(f"Run 2: {len(times2)} time steps")

    # Normalize times to numeric format for comparison
    times1_numeric = normalize_times(times1)
    times2_numeric = normalize_times(times2)

    # Determine which is shorter and use its time range as x-axis limits
    if len(times1_numeric) <= len(times2_numeric):
        ref_times = times1
        ref_times_numeric = times1_numeric
        if args.verbose:
            print(f"Using time range from Run 1 ({len(times1)} steps)")
    else:
        ref_times = times2
        ref_times_numeric = times2_numeric
        if args.verbose:
            print(f"Using time range from Run 2 ({len(times2)} steps)")

    # Create figure with two panels (North and South)
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), facecolor="white")
    fig.suptitle(f"Comparison: {var1.get('name', args.var)} [NORTH / SOUTH]", fontsize=14, fontweight="bold")

    # Northern hemisphere (top panel)
    ax_n = axes[0]
    ax_n.plot(times1, var1["NORTH"], label=args.label1, linewidth=2, marker="o", markersize=3)
    ax_n.plot(times2, var2["NORTH"], label=args.label2, linewidth=2, marker="s", markersize=3)
    ax_n.set_ylabel(f"{var1.get('name', args.var)} [{var1.get('units', '')}]")
    ax_n.set_title("Northern Hemisphere")
    ax_n.grid(True, alpha=0.3)
    ax_n.legend(loc="best")
    ax_n.set_facecolor("white")

    # Southern hemisphere (bottom panel)
    ax_s = axes[1]
    ax_s.plot(times1, var1["SOUTH"], label=args.label1, linewidth=2, marker="o", markersize=3)
    ax_s.plot(times2, var2["SOUTH"], label=args.label2, linewidth=2, marker="s", markersize=3)
    ax_s.set_ylabel(f"{var1.get('name', args.var)} [{var1.get('units', '')}]")
    ax_s.set_title("Southern Hemisphere")
    ax_s.grid(True, alpha=0.3)
    ax_s.legend(loc="best")
    ax_s.set_facecolor("white")

    # Set x-axis limits to the shorter time range
    ax_n.set_xlim(ref_times[0], ref_times[-1])
    ax_s.set_xlim(ref_times[0], ref_times[-1])

    # Format x-axis as time if applicable
    kv.SetAxDate(ax_s)
    ax_n.set_xticklabels([])

    fig.tight_layout(pad=1.0)

    png_path = f"{args.out_prefix}.png"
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
