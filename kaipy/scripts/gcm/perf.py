import re
import glob
import matplotlib.pyplot as plt
from datetime import datetime
import pandas as pd

# ----------- CONFIGURATION -------------
# By default, use all parsed data points regardless of date.
use_time_filter = False
start_time = datetime(2013, 3, 17, 0, 20, 0)
end_time   = datetime(2013, 3, 18, 3, 0, 0)
# ---------------------------------------

# Regex patterns
ut_pattern = re.compile(r'UT\s+=\s+([\d\-:\s]+)')
component_pattern = re.compile(r'([\d\.]+)% of time processing ([\w\(\)]+)')
gamera_wait_pattern = re.compile(r'Spent\s+([\d\.]+)% of time waiting for Gamera')
real_time_pattern = re.compile(r'Running @\s+([\d\.]+)% of real-time')

entries = []
out_files = sorted(glob.glob("*.out"))

for filename in out_files:
    print("Processing file:", filename)
    with open(filename, 'r') as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        if 'VOLTRON' in lines[i]:
            ut = None
            real_time = None
            components = {}
            for j in range(1, 20):
                if i + j >= len(lines):
                    break
                line = lines[i + j]
                if 'UT' in line:
                    ut_match = ut_pattern.search(line)
                    if ut_match:
                        ut = datetime.strptime(ut_match.group(1).strip(), '%Y-%m-%d %H:%M:%S')
                elif 'Running @' in line:
                    rt_match = real_time_pattern.search(line)
                    if rt_match:
                        real_time = float(rt_match.group(1))
                elif 'waiting for Gamera' in line:
                    gamera_match = gamera_wait_pattern.search(line)
                    if gamera_match:
                        components['Waiting for Gamera'] = float(gamera_match.group(1))
                else:
                    comp_match = component_pattern.search(line)
                    if comp_match:
                        percent, name = comp_match.groups()
                        components[name] = float(percent)
            if ut and real_time is not None:
                entry = {'UT': ut, 'RealTime%': real_time}
                entry.update(components)
                entries.append(entry)
        i += 1

# Create DataFrame
df = pd.DataFrame(entries)
if df.empty:
    raise ValueError("No VOLTRON performance entries found in any .out file in this directory.")

df.set_index('UT', inplace=True)

# Optional filter by configured time range.
if use_time_filter:
    filtered_df = df[(df.index >= start_time) & (df.index <= end_time)]
    if filtered_df.empty:
        print(
            "Warning: no data in configured time range "
            f"{start_time} to {end_time}. Plotting full available range "
            f"{df.index.min()} to {df.index.max()} instead."
        )
    else:
        df = filtered_df

# Plotting
plt.figure(figsize=(12, 6))
df['RealTime%'].plot(label='RealTime%')
if 'Waiting for Gamera' in df.columns:
    df['Waiting for Gamera'].plot(label='Waiting for Gamera (%)')
for col in df.columns:
    if col not in ['RealTime%', 'Waiting for Gamera']:
        df[col].plot(label=col)

plt.title('VOLTRON Performance Over Time')
plt.ylabel('Percentage')
plt.xlabel('UT Time')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("voltron_performance.png",dpi=300)  # You can also use plt.show()
