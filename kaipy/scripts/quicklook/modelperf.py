#!/usr/bin/env python
import argparse
import glob
import os
import re
# Changed from ProcessPoolExecutor to ThreadPoolExecutor
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm

# --- Main Data Processing ---

def parse_voltron_file(filename):
    """
    Parses a single VOLTRON log file to extract performance data blocks.

    Each block starting with 'VOLTRON' is parsed for UT time, real-time percentage,
    and the time spent in various processing components.

    Args:
        filename (str): The path to the log file.

    Returns:
        list: A list of dictionaries, where each dictionary represents a
              parsed performance block from the file.
    """
    # Pre-compile regex patterns for efficiency
    ut_pattern = re.compile(r'UT\s+=\s+([\d\-:\s]+)')
    component_pattern = re.compile(r'([\d\.]+)% of time processing ([\w\(\)]+)')
    gamera_wait_pattern = re.compile(r'Spent\s+([\d\.]+)% of time waiting for Gamera')
    real_time_pattern = re.compile(r'Running @\s+([\d\.]+)% of real-time')

    entries = []
    try:
        with open(filename, 'r', encoding='utf-8', errors='replace') as f:
            lines = f.readlines()
    except Exception as e:
        print(f"Warning: Could not read file {filename}: {e}")
        return []

    i = 0
    while i < len(lines):
        if 'VOLTRON' in lines[i]:
            # Found a potential data block, start parsing the next ~20 lines
            ut = None
            real_time = None
            components = {}
            # Search a limited number of subsequent lines for performance data
            for j in range(1, 20):
                if i + j >= len(lines):
                    break
                line = lines[i + j]

                if not ut and (ut_match := ut_pattern.search(line)):
                    ut_str = ut_match.group(1).strip()
                    ut = datetime.strptime(ut_str, '%Y-%m-%d %H:%M:%S')
                elif not real_time and (rt_match := real_time_pattern.search(line)):
                    real_time = float(rt_match.group(1))
                elif 'waiting for Gamera' in line and (gamera_match := gamera_wait_pattern.search(line)):
                    components['Waiting for Gamera'] = float(gamera_match.group(1))
                elif (comp_match := component_pattern.search(line)):
                    percent, name = comp_match.groups()
                    components[name] = float(percent)

            # If a valid block was found, create an entry
            if ut and real_time is not None:
                entry = {'UT': ut, 'RealTime%': real_time, 'SourceFile': os.path.basename(filename)}
                entry.update(components)
                entries.append(entry)

            # Jump ahead in the file to avoid re-parsing the same block
            i += 19
        else:
            i += 1
    return entries

# --- Main Execution ---

def main():
    """
    Main function to orchestrate file finding, parallel parsing, and plotting.
    """
    parser = argparse.ArgumentParser(
        description="Parse and plot VOLTRON performance logs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "-p", "--path", default=".",
        help="Directory path containing the log files."
    )
    parser.add_argument(
        "-i", "--id", default="volt",
        help="File prefix to search for (e.g., 'volt' for 'volt*.out')."
    )
    parser.add_argument(
        "-n", "--ncpus", type=int, default=None,
        help="Number of worker threads for parallel parsing (default: machine-dependent)."
    )
    parser.add_argument(
        "-o", "--output", default=None,
        help="Output filename for the plot (default: '[id]_performance.png')."
    )
    args = parser.parse_args()

    output_filename = args.output or f"{args.id}_performance.png"

    # 1. Find files
    file_pattern = os.path.join(args.path, f"{args.id}*out")
    files = glob.glob(file_pattern)

    if not files:
        print(f"Error: No files found matching the pattern '{file_pattern}'")
        return

    # 2. Process files using a thread pool
    all_entries = []
    print(f"Found {len(files)} files to process...")
    # Changed to ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=args.ncpus) as executor:
        # Create a dictionary to map futures to filenames for error reporting
        futures = {executor.submit(parse_voltron_file, fn): fn for fn in files}

        # Process results as they complete, with a progress bar
        for future in tqdm(as_completed(futures), total=len(files), desc="Parsing log files"):
            try:
                result = future.result()
                if result:
                    all_entries.extend(result)
            except Exception as e:
                filename = futures[future]
                print(f"\nError processing file {filename}: {e}")

    if not all_entries:
        print("Error: No valid performance data was extracted from the files.")
        return

    # 3. Create and sort the DataFrame
    print("Aggregating and sorting data...")
    df = pd.DataFrame(all_entries)

    # **Key Step**: Set the 'UT' column as the index and sort by it.
    df.set_index('UT', inplace=True)
    df.sort_index(inplace=True)

    # 4. Plot the data
    print(f"Generating plot and saving to {output_filename}...")
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(15, 8))

    # Plot the primary metrics first
    df['RealTime%'].plot(ax=ax, label='RealTime%', marker='.', linestyle='-', markersize=4)
    if 'Waiting for Gamera' in df.columns:
        df['Waiting for Gamera'].plot(ax=ax, label='Waiting for Gamera (%)', marker='.', linestyle='--', markersize=4)

    # Plot other component metrics
    component_cols = [col for col in df.columns if col not in ['RealTime%', 'Waiting for Gamera', 'SourceFile']]
    if component_cols:
        df[component_cols].plot(ax=ax, marker='.', linestyle=':', markersize=3, alpha=0.7)

    ax.set_title(f'VOLTRON Performance Over Time ({args.id}*)')
    ax.set_ylabel('Percentage')
    ax.set_xlabel('UT Time')
    ax.legend(loc='best', fontsize='small')
    ax.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.tight_layout()
    plt.savefig(output_filename, dpi=300)

    print("Done.")

if __name__ == "__main__":
    main()
