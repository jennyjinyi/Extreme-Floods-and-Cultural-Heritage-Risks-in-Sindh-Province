# CODE PURPOSE:
# This script analyzes climate data for the top N analog dates of a target event.
# It divides analogs into two periods (pre- and post-1979), calculates the mean
# temperature and precipitation for each period, and computes their differences.
# It generates maps showing mean climate variables with geographical features and
# kernel density plots comparing data distributions between the two periods.
#
# INPUT:
# - A CSV file with analog dates ("distances_all_years_to_target_normalized.csv").
# - A directory with yearly ERA5 climate data in .tif format.
#
# OUTPUT:
# - "analog_means_4panel.png": 4-panel map of mean temperature and precipitation.
# - "analog_differences_2panel.png": 2-panel map of climate differences.
# - "analog_distributions_2panel.png": 2-panel plot of data distributions.

import pandas as pd
import numpy as np
import rasterio
import matplotlib.pyplot as plt
import os
import seaborn as sns
from scipy.stats import mannwhitneyu, ks_2samp
from matplotlib.colors import LinearSegmentedColormap
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER

# 1. Parameters
DISTANCE_CSV = "distances_all_years_to_target_normalized.csv"
DATA_DIR = "data"
BREAK_YEAR = 1979
TOP_N = 60
OUTPUT_DIR = "output_analysis"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 2. Helper Functions
def find_band_indices_by_description(src, date_str):
    """Finds precipitation and temperature band indices from raster descriptions."""
    temp_desc = f"{date_str}_temperature_2m"
    precip_desc = f"{date_str}_total_precipitation"
    temp_idx, precip_idx = None, None
    for i, desc in enumerate(src.descriptions):
        if desc == temp_desc:
            temp_idx = i + 1
        elif desc == precip_desc:
            precip_idx = i + 1
        if temp_idx and precip_idx:
            break
    return precip_idx, temp_idx

def read_matrix(file_path, date_str):
    """Reads precipitation and temperature data for a given timestamp from a GeoTIFF."""
    try:
        with rasterio.open(file_path) as src:
            precip_idx, temp_idx = find_band_indices_by_description(src, date_str)
            if not precip_idx or not temp_idx:
                return None, None, None
            precip = src.read(precip_idx, masked=True).filled(np.nan)
            temp = src.read(temp_idx, masked=True).filled(np.nan)
            transform = src.transform
            return precip, temp, transform
    except Exception as e:
        print(f"Error reading: {file_path} @ {date_str} -> {e}")
        return None, None, None

def perform_pixelwise_mw_test(post_data, pre_data, shape):
    """Performs a pixel-wise Mann-Whitney U test, robust for non-normal data."""
    if not pre_data or not post_data or len(pre_data) < 2 or len(post_data) < 2:
        return np.zeros(shape, dtype=bool) if shape else None

    pre_stack = np.stack(pre_data)
    post_stack = np.stack(post_data)
    p_values = np.full(shape, np.nan)

    # Iterate over each pixel to perform the test
    for r in range(shape[0]):
        for c in range(shape[1]):
            pre_pixel_series = pre_stack[:, r, c][~np.isnan(pre_stack[:, r, c])]
            post_pixel_series = post_stack[:, r, c][~np.isnan(post_stack[:, r, c])]
            
            if len(pre_pixel_series) > 1 and len(post_pixel_series) > 1:
                try:
                    _, p = mannwhitneyu(post_pixel_series, pre_pixel_series, alternative='two-sided')
                    p_values[r, c] = p
                except ValueError:
                    p_values[r, c] = 1.0 # Assign non-significant if test fails
                    
    return p_values < 0.05

def plot_matrix(ax, matrix, title, cmap, vmin=None, vmax=None, extent=None, significance_mask=None):
    """Plots a single data matrix on a cartopy axes."""
    if matrix is None or np.all(np.isnan(matrix)):
        ax.text(0.5, 0.5, 'No Data', ha='center', va='center', transform=ax.transAxes)
        ax.set_title(title, fontsize=11)
        ax.set_facecolor('gainsboro')
        ax.coastlines()
        ax.add_feature(cfeature.BORDERS, linestyle=':', edgecolor='gray')
        return

    im = ax.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax, extent=extent, origin='upper', transform=ccrs.PlateCarree())
    ax.coastlines()
    ax.add_feature(cfeature.BORDERS, linestyle=':', edgecolor='gray')
    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True, linewidth=1, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels, gl.right_labels = False, False
    gl.xformatter, gl.yformatter = LONGITUDE_FORMATTER, LATITUDE_FORMATTER
    gl.xlabel_style, gl.ylabel_style = {'size': 8, 'rotation': 45}, {'size': 8}
    ax.set_title(title, fontsize=11)

    # Plot significance markers
    if significance_mask is not None and extent is not None and np.any(significance_mask):
        x_coords = np.linspace(extent[0], extent[1], matrix.shape[1])
        y_coords = np.linspace(extent[3], extent[2], matrix.shape[0])
        lon_grid, lat_grid = np.meshgrid(x_coords, y_coords)
        ax.scatter(lon_grid[significance_mask], lat_grid[significance_mask], s=1, c='black', marker='o', alpha=0.7, transform=ccrs.PlateCarree())

    plt.colorbar(im, ax=ax, shrink=0.7, orientation='vertical')

# 3. Main Script Logic
try:
    df = pd.read_csv(DISTANCE_CSV, parse_dates=["Timestamp"])
except FileNotFoundError:
    print(f"Error: The file {DISTANCE_CSV} was not found.")
    exit()

df = df.sort_values("Normalized_Euclidean_Distance").head(TOP_N)
print(f"Selected the top {TOP_N} analog timestamps.")
timestamps = df["Timestamp"].tolist()

# Read and group data
pre_temp, post_temp, pre_precip, post_precip = [], [], [], []
grid_transform, grid_shape = None, None

print("Reading and processing data for each timestamp...")
for ts in timestamps:
    date_str = ts.strftime('%Y%m%dT%H')
    tif_file = os.path.join(DATA_DIR, f"era5_land_6-hourly_{ts.year}_sindh.tif")
    if not os.path.exists(tif_file): continue
    
    precip, temp, transform = read_matrix(tif_file, date_str)
    if precip is None or temp is None: continue
    
    if grid_transform is None:
        grid_transform, grid_shape = transform, precip.shape
    
    if ts.year <= BREAK_YEAR:
        pre_temp.append(temp)
        pre_precip.append(precip)
    else:
        post_temp.append(temp)
        post_precip.append(precip)
print(f"Processed {len(pre_temp) + len(post_temp)} out of {TOP_N} timestamps.")

# Calculate means and differences
def compute_mean(matrices):
    return np.nanmean(np.stack(matrices), axis=0) if matrices else np.full(grid_shape, np.nan)

pre_temp_mean, post_temp_mean = compute_mean(pre_temp), compute_mean(post_temp)
pre_precip_mean, post_precip_mean = compute_mean(pre_precip), compute_mean(post_precip)
diff_temp = post_temp_mean - pre_temp_mean
diff_precip = post_precip_mean - pre_precip_mean

# Perform statistical tests
print("Performing spatial significance testing (Mann-Whitney U test)...")
temp_significant = perform_pixelwise_mw_test(post_temp, pre_temp, grid_shape)
precip_significant = perform_pixelwise_mw_test(post_precip, pre_precip, grid_shape)

# Generate and save map plots
if grid_transform and grid_shape:
    left, bottom, right, top = rasterio.transform.array_bounds(grid_shape[0], grid_shape[1], grid_transform)
    plot_extent = [left, right, bottom, top]
else:
    plot_extent = None

light_red_cmap = LinearSegmentedColormap.from_list("light_red_cmap", ["#fff5f0", "#fee0d2", "#fcbba1", "#fc9272", "#fb6a4a", "#de2d26"])

print("Generating 4-panel mean map with geographical features...")
fig1, axs = plt.subplots(2, 2, figsize=(12, 10), subplot_kw={'projection': ccrs.PlateCarree()})
plot_matrix(axs.flat[0], pre_temp_mean, "Avg. Temperature (Pre-1980)", cmap=light_red_cmap, extent=plot_extent)
plot_matrix(axs.flat[1], post_temp_mean, "Avg. Temperature (Post-1979)", cmap=light_red_cmap, extent=plot_extent)
plot_matrix(axs.flat[2], pre_precip_mean, "Avg. Precipitation (Pre-1980)", cmap='Blues', extent=plot_extent)
plot_matrix(axs.flat[3], post_precip_mean, "Avg. Precipitation (Post-1979)", cmap='Blues', extent=plot_extent)
fig1.suptitle(f"Mean Climate Maps of Top {TOP_N} Analogs", fontsize=16, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(os.path.join(OUTPUT_DIR, "analog_means_4panel.png"), dpi=300, bbox_inches='tight')
plt.close(fig1)

print("Generating 2-panel difference map with geographical features...")
fig2, axs2 = plt.subplots(1, 2, figsize=(12, 6), subplot_kw={'projection': ccrs.PlateCarree()})
vmax_temp = np.nanmax(np.abs(diff_temp)) if diff_temp is not None and not np.all(np.isnan(diff_temp)) else None
vmax_precip = np.nanmax(np.abs(diff_precip)) if diff_precip is not None and not np.all(np.isnan(diff_precip)) else None
plot_matrix(axs2[0], diff_temp, "Temperature Difference (Post - Pre)", cmap='BrBG', vmin=-vmax_temp if vmax_temp else None, vmax=vmax_temp, extent=plot_extent, significance_mask=temp_significant)
plot_matrix(axs2[1], diff_precip, "Precipitation Difference (Post - Pre)", cmap='BrBG', vmin=-vmax_precip if vmax_precip else None, vmax=vmax_precip, extent=plot_extent, significance_mask=precip_significant)
fig2.suptitle("Difference Maps (Post-1979 vs Pre-1980) with Significance (p<0.05)", fontsize=16, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig(os.path.join(OUTPUT_DIR, "analog_differences_2panel.png"), dpi=300, bbox_inches='tight')
plt.close(fig2)

# Generate and save distribution plots
print("Preparing data for distribution analysis...")
pre_temp_flat = np.concatenate([arr.flatten() for arr in pre_temp]) if pre_temp else np.array([])
post_temp_flat = np.concatenate([arr.flatten() for arr in post_temp]) if post_temp else np.array([])
pre_precip_flat = np.concatenate([arr.flatten() for arr in pre_precip]) if pre_precip else np.array([])
post_precip_flat = np.concatenate([arr.flatten() for arr in post_precip]) if post_precip else np.array([])
pre_temp_flat = pre_temp_flat[~np.isnan(pre_temp_flat)]
post_temp_flat = post_temp_flat[~np.isnan(post_temp_flat)]
pre_precip_nonzero = pre_precip_flat[pre_precip_flat > 0]
post_precip_nonzero = post_precip_flat[post_precip_flat > 0]

print("Performing distributional significance testing (K-S test)...")
ks_temp_pvalue = ks_2samp(pre_temp_flat, post_temp_flat).pvalue if len(pre_temp_flat) > 0 and len(post_temp_flat) > 0 else None
ks_precip_pvalue = ks_2samp(pre_precip_nonzero, post_precip_nonzero).pvalue if len(pre_precip_nonzero) > 0 and len(post_precip_nonzero) > 0 else None

print("Generating distribution comparison plot...")
fig3, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
sns.set_style("whitegrid")
sns.kdeplot(pre_temp_flat, ax=ax1, color="royalblue", label='Pre-1980', fill=True, alpha=0.6)
sns.kdeplot(post_temp_flat, ax=ax1, color="crimson", label='Post-1979', fill=True, alpha=0.6)
ax1.set_title('Temperature Distribution', fontsize=14)
ax1.set_xlabel('Temperature (K)', fontsize=12)
ax1.set_ylabel('Density', fontsize=12)
if ks_temp_pvalue is not None:
    p_text = 'p < 0.001' if ks_temp_pvalue < 0.001 else f'p = {ks_temp_pvalue:.3f}'
    ax1.text(0.05, 0.05, f'K-S test: {p_text}', transform=ax1.transAxes, fontsize=11, weight='bold')
ax1.legend()

sns.kdeplot(pre_precip_nonzero, ax=ax2, color="royalblue", label='Pre-1980', fill=True, alpha=0.6, log_scale=True)
sns.kdeplot(post_precip_nonzero, ax=ax2, color="crimson", label='Post-1979', fill=True, alpha=0.6, log_scale=True)
ax2.set_title('Non-Zero Precipitation Distribution', fontsize=14)
ax2.set_xlabel('Precipitation (m) [log scale]', fontsize=12)
ax2.set_ylabel('Density', fontsize=12)
if ks_precip_pvalue is not None:
    p_text = 'p < 0.001' if ks_precip_pvalue < 0.001 else f'p = {ks_precip_pvalue:.3f}'
    ax2.text(0.05, 0.05, f'K-S test: {p_text}', transform=ax2.transAxes, fontsize=11, weight='bold')
ax2.legend()

fig3.suptitle("Distribution of Climatic Variables in Analogs", fontsize=18, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(os.path.join(OUTPUT_DIR, "analog_distributions_2panel.png"), dpi=300)
plt.close(fig3)

print(f"All images have been successfully updated and saved to: {OUTPUT_DIR}")