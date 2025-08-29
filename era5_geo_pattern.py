#
# This script reads a GeoTIFF file containing time-series weather data
# (temperature and precipitation), and generates multi-panel plots
# to visualize the data's evolution over a specified time range.
#
# Input: A single GeoTIFF file with interleaved temperature and precipitation bands.
# Output: PNG image files, each showing a grid of maps for a variable over time.
#

import rioxarray
import xarray as xr
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import math

# 1. Configuration
INPUT_FILE = 'data/era5_land_6-hourly_2022_sindh.tif'
OUTPUT_DIR = './plots_output'
REGION_NAME = 'Sindh'

YEAR = 2022
START_DATE = '2022-08-17'
END_DATE = '2022-08-21'

# Color bar range (set to None for auto-scaling)
TEMP_VMIN = 25
TEMP_VMAX = 50
PRECIP_VMIN = 0
PRECIP_VMAX = 200

# 2. Plotting Function
def create_timeseries_grid_map(data_subset, output_path, suptitle, cmap, cbar_label, vmin_user, vmax_user):
    """
    Creates and saves a grid of geospatial maps for a time series.
    Accepts user-defined vmin and vmax for the color bar.
    """
    print(f"--- Creating grid plot: {os.path.basename(output_path)} ---")
    
    num_time_points = len(data_subset.time)
    ncols = 4
    nrows = math.ceil(num_time_points / ncols)
    print(f"Data has {num_time_points} time points, creating a {nrows}x{ncols} grid.")

    fig, axes = plt.subplots(
        nrows=nrows, ncols=ncols, figsize=(5 * ncols, 4.5 * nrows),
        subplot_kw={'projection': ccrs.PlateCarree()}
    )
    axes_flat = axes.flatten() if isinstance(axes, np.ndarray) else [axes]

    # Use user-defined range if provided, otherwise auto-calculate.
    vmin = vmin_user if vmin_user is not None else data_subset.min().item()
    vmax = vmax_user if vmax_user is not None else data_subset.max().item()
    print(f"Color range (vmin, vmax) set to: ({vmin:.2f}, {vmax:.2f})")

    for i, timestamp in enumerate(data_subset.time):
        ax = axes_flat[i]
        data_to_plot = data_subset.sel(time=timestamp)
        im = data_to_plot.plot.pcolormesh(
            ax=ax, transform=ccrs.PlateCarree(), vmin=vmin, vmax=vmax,
            cmap=cmap, add_colorbar=False
        )
        ax.add_feature(cfeature.COASTLINE)
        ax.add_feature(cfeature.BORDERS, linestyle=':')
        gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                          linewidth=1, color='gray', alpha=0.5, linestyle='--')
        gl.top_labels = False; gl.right_labels = False
        if (i % ncols) != 0: gl.left_labels = False
        if i < (nrows - 1) * ncols: gl.bottom_labels = False
        formatted_time = pd.to_datetime(timestamp.values).strftime('%Y-%m-%d %H:%M')
        ax.set_title(formatted_time, fontsize=10)

    # Hide unused subplots
    for j in range(i + 1, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle(suptitle, fontsize=20)
    fig.tight_layout(rect=[0, 0, 0.9, 0.96])
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label(cbar_label, fontsize=14)

    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Successfully saved grid plot to: {os.path.abspath(output_path)}")

# 3. Main Logic
def analyze_and_plot_all_variables(config):
    """
    Creates time evolution grid maps for temperature and precipitation.
    """
    print("--- Step 1: Reading and processing data ---")
    try:
        xds_raw = rioxarray.open_rasterio(config['input_path'], masked=True)
    except FileNotFoundError:
        print(f"FATAL: File not found at '{config['input_path']}'. Please check the path.")
        return

    num_variables = 2
    num_bands = xds_raw.sizes['band']
    num_timesteps = num_bands // num_variables
    time_coords = pd.date_range(f"{config['year']}-01-01", periods=num_timesteps, freq='6h')

    # Separate bands into temperature and precipitation DataArrays
    temp_data_k = xds_raw[slice(0, None, 2), :, :]
    precip_data_m = xds_raw[slice(1, None, 2), :, :]
    
    # Assign time coordinates and convert units
    temp_k = temp_data_k.rename({'band': 'time'}).assign_coords(time=time_coords)
    precip_m = precip_data_m.rename({'band': 'time'}).assign_coords(time=time_coords)
    temp_c = temp_k - 273.15      # Kelvin to Celsius
    precip_mm = precip_m * 1000   # Meters to millimeters
    print("Data processing complete.")

    print(f"--- Step 2: Slicing data from {config['start_date']} to {config['end_date']} ---")
    time_slice = slice(f"{config['start_date']}T00:00:00", f"{config['end_date']}T23:59:59")
    temp_subset = temp_c.sel(time=time_slice)
    precip_subset = precip_mm.sel(time=time_slice)

    if temp_subset.time.size == 0:
        print("ERROR: No data found in the specified time range. Please check the date settings.")
        return

    os.makedirs(config['output_dir'], exist_ok=True)
    
    # Create strings for filenames and titles
    date_str_filename = f"{config['start_date']}_to_{config['end_date']}"
    start_date_obj = pd.to_datetime(config['start_date'])
    end_date_obj = pd.to_datetime(config['end_date'])
    date_str_title = f"({start_date_obj.strftime('%b %d, %Y')} to {end_date_obj.strftime('%b %d, %Y')})"

    print("\n--- Step 3: Creating individual grid plots for each variable ---")
    
    # Plot temperature
    create_timeseries_grid_map(
        data_subset=temp_subset,
        output_path=os.path.join(config['output_dir'], f"ERA5_{config['region_name']}_TempGrid_{date_str_filename}.png"),
        suptitle=f"6-Hourly Temperature Evolution in {config['region_name']}\n{date_str_title}",
        cmap='Reds',
        cbar_label='6-Hourly Temperature (°C)',
        vmin_user=config['temp_vmin'],
        vmax_user=config['temp_vmax']
    )
    
    print("-" * 20)

    # Plot precipitation
    create_timeseries_grid_map(
        data_subset=precip_subset,
        output_path=os.path.join(config['output_dir'], f"ERA5_{config['region_name']}_PrecipGrid_{date_str_filename}.png"),
        suptitle=f"6-Hourly Precipitation Evolution in {config['region_name']}\n{date_str_title}",
        cmap='Blues',
        cbar_label='6-Hourly Precipitation (mm)',
        vmin_user=config['precip_vmin'],
        vmax_user=config['precip_vmax']
    )

# 4. Main Execution
if __name__ == '__main__':
    # Pack configuration into a dictionary
    config = {
        'input_path': INPUT_FILE,
        'output_dir': OUTPUT_DIR,
        'region_name': REGION_NAME,
        'year': YEAR,
        'start_date': START_DATE,
        'end_date': END_DATE,
        'temp_vmin': TEMP_VMIN,
        'temp_vmax': TEMP_VMAX,
        'precip_vmin': PRECIP_VMIN,
        'precip_vmax': PRECIP_VMAX
    }
    analyze_and_plot_all_variables(config)