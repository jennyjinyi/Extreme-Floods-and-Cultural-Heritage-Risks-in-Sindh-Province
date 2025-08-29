#
# This script performs a flood risk analysis on heritage sites based on climate
# change anomalies. It identifies analog weather years, calculates the difference
# in temperature and precipitation between a pre- and post-industrial period,
# and then ranks heritage sites based on a combined rank-sum score of these anomalies.
#
# Input:
#   - A CSV of normalized distances to a target weather event.
#   - A CSV of heritage site locations and types.
#   - A directory of GeoTIFF files containing gridded weather data.
# Output:
#   - A CSV file with the flood risk ranking for each heritage site.
#   - A PNG map visualizing the risk ranks of the heritage sites.
#

import pandas as pd
import numpy as np
import rasterio
import matplotlib.pyplot as plt
import os
import seaborn as sns
from scipy.stats import ttest_ind
from matplotlib.colors import ListedColormap
import matplotlib.patheffects as pe

# 1. Parameters
DISTANCE_CSV = "distances_all_years_to_target_normalized.csv"
DATA_DIR = "data"
HERITAGE_CSV = "sindh_heritage.csv"
BREAK_YEAR = 1979
TOP_N = 60
OUTPUT_DIR = "heritage_rank_sum_visualization"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 2. Functions
def assign_category(site_type):
    """Assigns a broader category to a given heritage site type string."""
    if not isinstance(site_type, str): return 'Other'
    site_type_lower = site_type.lower()
    if any(keyword in site_type_lower for keyword in ['archaeological', 'daro', 'mound', 'stupa', 'ruins']):
        return 'Archaeological Site'
    elif any(keyword in site_type_lower for keyword in ['tomb', 'mosque', 'masjid', 'shrine', 'dargah', 'graveyard', 'cemetery', 'temple']):
        return 'Religious & Funerary'
    elif any(keyword in site_type_lower for keyword in ['fort', 'building', 'palace', 'minar', 'well', 'kot', 'gate']):
        return 'Historic Structure'
    else: return 'Other'

def find_band_indices_by_description(src, date_str):
    """Finds precipitation and temperature band indices from raster descriptions."""
    temp_desc = f"{date_str}_temperature_2m"; precip_desc = f"{date_str}_total_precipitation"
    temp_idx, precip_idx = None, None
    for i, desc in enumerate(src.descriptions):
        if desc == temp_desc: temp_idx = i + 1
        elif desc == precip_desc: precip_idx = i + 1
        if temp_idx and precip_idx: break
    return precip_idx, temp_idx

def read_matrix(file_path, date_str):
    """Reads precipitation and temperature data for a given timestamp from a GeoTIFF."""
    try:
        with rasterio.open(file_path) as src:
            precip_idx, temp_idx = find_band_indices_by_description(src, date_str)
            if not precip_idx or not temp_idx: return None, None, None
            precip = src.read(precip_idx, masked=True).filled(np.nan)
            temp = src.read(temp_idx, masked=True).filled(np.nan)
            return precip, temp, src.transform
    except Exception as e:
        print(f"Error reading: {file_path} @ {date_str} -> {e}"); return None, None, None

# 3. Main Script Logic

# Read and filter analog timestamps
try:
    df = pd.read_csv(DISTANCE_CSV, parse_dates=["Timestamp"])
except FileNotFoundError:
    print(f"Error: The file {DISTANCE_CSV} was not found."); exit()
df = df.sort_values("Normalized_Euclidean_Distance").head(TOP_N)
print(f"Selected the top {TOP_N} analog timestamps.")
timestamps = df["Timestamp"].tolist()

# Read and prepare heritage site data
try:
    heritage_df = pd.read_csv(HERITAGE_CSV)
    heritage_df['Longitude'] = pd.to_numeric(heritage_df['Longitude'], errors='coerce')
    heritage_df['Latitude'] = pd.to_numeric(heritage_df['Latitude'], errors='coerce')
    heritage_df.dropna(subset=['Longitude', 'Latitude', 'Type'], inplace=True)
    print(f"Loaded {len(heritage_df)} heritage sites. All sites will be used.")
    heritage_df['Category'] = heritage_df['Type'].apply(assign_category)
except FileNotFoundError:
    print(f"Error: The heritage file {HERITAGE_CSV} was not found."); heritage_df = None
except Exception as e:
    print(f"An error occurred while reading heritage data: {e}"); heritage_df = None

# Read and group raster data based on the break year
pre_temp, post_temp, pre_precip, post_precip = [], [], [], []
grid_transform, grid_shape = None, None
print("Reading and processing data for each timestamp...")
for ts in timestamps:
    date_str = f"{ts.year}{ts.month:02d}{ts.day:02d}T{ts.hour:02d}"
    tif_file = os.path.join(DATA_DIR, f"era5_land_6-hourly_{ts.year}_sindh.tif")
    if not os.path.exists(tif_file): continue
    precip, temp, transform = read_matrix(tif_file, date_str)
    if precip is None or temp is None: continue
    if grid_transform is None: grid_transform, grid_shape = transform, precip.shape
    (pre_temp if ts.year <= BREAK_YEAR else post_temp).append(temp)
    (pre_precip if ts.year <= BREAK_YEAR else post_precip).append(precip)
print(f"Processed {len(pre_temp) + len(post_temp)} out of {TOP_N} timestamps.")

# Compute means, differences, and statistical significance
def compute_mean(matrices):
    return np.nanmean(np.stack(matrices), axis=0) if matrices else np.full(grid_shape, np.nan)

pre_temp_mean, post_temp_mean = compute_mean(pre_temp), compute_mean(post_temp)
pre_precip_mean, post_precip_mean = compute_mean(pre_precip), compute_mean(pre_precip)
diff_temp = post_temp_mean - pre_temp_mean
diff_precip = post_precip_mean - pre_precip_mean

if len(pre_temp) > 1 and len(post_temp) > 1:
    _, temp_p_values = ttest_ind(np.stack(post_temp), np.stack(pre_temp), axis=0, nan_policy='omit')
    temp_significant = temp_p_values < 0.05
else: temp_significant = np.zeros(grid_shape, dtype=bool) if grid_shape else None

if len(pre_precip) > 1 and len(post_precip) > 1:
    _, precip_p_values = ttest_ind(np.stack(post_precip), np.stack(pre_precip), axis=0, nan_policy='omit')
    precip_significant = precip_p_values < 0.05
else: precip_significant = np.zeros(grid_shape, dtype=bool) if grid_shape else None

if temp_significant is not None and precip_significant is not None:
    combined_significant = temp_significant | precip_significant
else: combined_significant = None

# Perform flood risk analysis using rank-sum method
print("\n--- Starting Flood Risk Analysis based on Rank Sum ---")
if grid_transform is not None and heritage_df is not None and diff_temp is not None and diff_precip is not None:
    print("Step 1: Extracting climate anomaly values at site locations...")
    lons, lats = heritage_df['Longitude'].values, heritage_df['Latitude'].values
    rows, cols = rasterio.transform.rowcol(grid_transform, lons, lats)
    rows = np.clip(rows, 0, diff_temp.shape[0] - 1)
    cols = np.clip(cols, 0, diff_temp.shape[1] - 1)
    heritage_df['temp_anomaly'] = diff_temp[rows, cols]
    heritage_df['precip_anomaly'] = diff_precip[rows, cols]
    heritage_df.fillna({'temp_anomaly': 0, 'precip_anomaly': 0}, inplace=True)
    
    print("Step 2: Performing independent ranking...")
    heritage_df['temp_rank'] = heritage_df['temp_anomaly'].rank(method='min', ascending=False).astype(int)
    heritage_df['precip_rank'] = heritage_df['precip_anomaly'].rank(method='min', ascending=False).astype(int)

    print("Step 3: Calculating total rank score...")
    heritage_df['total_rank_score'] = heritage_df['temp_rank'] + heritage_df['precip_rank']
    
    print("Step 4: Generating final combined rank...")
    heritage_df['final_rank'] = heritage_df['total_rank_score'].rank(method='min', ascending=True).astype(int)
    
    print("Step 5: Saving ranking results to CSV...")
    output_df = heritage_df[[
        'final_rank', 'total_rank_score', 'Name', 'Type', 'Category', 'Ownership', 
        'Longitude', 'Latitude', 'temp_anomaly', 'precip_anomaly', 'temp_rank', 'precip_rank'
    ]].sort_values('final_rank')
    
    csv_path = os.path.join(OUTPUT_DIR, "heritage_flood_risk_by_rank.csv")
    output_df.to_csv(csv_path, index=False, float_format='%.4f')
    
    print(f"\nFlood risk analysis complete. Results saved to: {csv_path}")

    # Create and save the heritage risk map
    print("Generating Heritage Risk Map based on rank...")
    fig_risk, ax_risk = plt.subplots(figsize=(10, 12))
    
    plot_extent = None
    if combined_significant is not None and grid_transform:
        left, bottom, right, top = rasterio.transform.array_bounds(grid_shape[0], grid_shape[1], grid_transform)
        plot_extent = [left, right, bottom, top]
        grey_cmap = ListedColormap(['#d3d3d3'])
        ax_risk.imshow(np.where(combined_significant, 1, np.nan), cmap=grey_cmap, extent=plot_extent, origin='upper', alpha=0.6)
    
    scatter = ax_risk.scatter(
        x=heritage_df['Longitude'],
        y=heritage_df['Latitude'],
        c=heritage_df['final_rank'],
        cmap='Reds_r',
        s=50,
        edgecolors='black',
        linewidth=0.5,
        zorder=10
    )
    
    # Annotate top 5 risk sites
    top_5_sites = output_df.head(5)
    list_x_pos = 0.97
    list_y_pos = 0.20
    y_step = 0.04

    for i, (index, row) in enumerate(top_5_sites.iterrows()):
        label_text = f"{row['final_rank']}. {row['Name']}"
        text_y = list_y_pos - (i * y_step)
        
        ax_risk.annotate(label_text,
            xy=(row['Longitude'], row['Latitude']),
            xycoords='data',
            xytext=(list_x_pos, text_y),
            textcoords='axes fraction',
            arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-0.1", color='black'),
            fontsize=9,
            fontweight='bold',
            ha='right',
            va='center',
            bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.6)
        )
    
    cbar = plt.colorbar(scatter, ax=ax_risk, shrink=0.6, aspect=30)
    cbar.set_label('Combined Risk Rank', rotation=270, labelpad=20)
    
    ax_risk.set_title('Flood Risk Ranking of Heritage Sites by Anthropogenic Climate Change', fontsize=16, fontweight='bold')
    ax_risk.set_xlabel('Longitude')
    ax_risk.set_ylabel('Latitude')
    ax_risk.grid(True, linestyle='--', alpha=0.5)
    
    if plot_extent:
        ax_risk.set_xlim(plot_extent[0], plot_extent[1])
        ax_risk.set_ylim(plot_extent[2], plot_extent[3])
    
    risk_map_path = os.path.join(OUTPUT_DIR, "heritage_risk_map_by_rank.png")
    plt.savefig(risk_map_path, dpi=300, bbox_inches='tight')
    plt.close(fig_risk)
    print(f"Heritage Risk Map saved to: {risk_map_path}")

else:
    print("\nFlood Risk Score Analysis and Map SKIPPED due to missing data.")

print(f"\nAll processing complete. All files saved to: {OUTPUT_DIR}")