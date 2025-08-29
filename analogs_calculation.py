#
# This script calculates the normalized Euclidean distance between a target
# spatio-temporal weather matrix (temperature and precipitation) and all other
# available data points in a collection of GeoTIFF files.
#
# Input: A directory of GeoTIFF files, each containing multiple bands for
#        temperature and precipitation at different timestamps.
# Output: A CSV file listing the normalized Euclidean distance of each
#         timestamp's data from a specified target timestamp.
#

import rasterio
import numpy as np
import datetime
import csv
import glob
import os

# --- 1. Parameters ---
# Use a relative path for the data directory
DATA_DIRECTORY = "data"
TARGET_FILE_TEMPLATE = os.path.join(DATA_DIRECTORY, "era5_land_6-hourly_{year}_sindh.tif")

# Define the target timestamp for comparison
TARGET_YEAR = 2022
TARGET_MONTH = 8
TARGET_DAY = 18
TARGET_HOUR = 18

# Define output filenames
TARGET_MATRIX_NPY_FILE = f"target_matrix_{TARGET_YEAR}{TARGET_MONTH:02d}{TARGET_DAY:02d}T{TARGET_HOUR:02d}.npy"
ALL_DISTANCES_NORM_FILE = "distances_all_years_to_target_normalized.csv"

# --- Initialize global min/max ---
GLOBAL_MIN = {"precip": np.inf, "temp": np.inf}
GLOBAL_MAX = {"precip": -np.inf, "temp": -np.inf}

# --- Function Definitions ---
def find_band_indices_by_description(src, date_str):
    """Find band indices for temperature and precipitation by description."""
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

def get_data_matrix_from_file(file_path, year, month, day, hour):
    """Extract the data matrix for a specific timestamp."""
    date_str = f"{year}{month:02d}{day:02d}T{hour:02d}"
    try:
        with rasterio.open(file_path) as src:
            precip_idx, temp_idx = find_band_indices_by_description(src, date_str)
            if not precip_idx or not temp_idx:
                return None
            precip = src.read(precip_idx, masked=True).filled(np.nan)
            temp = src.read(temp_idx, masked=True).filled(np.nan)
            return np.stack([precip, temp], axis=0)
    except Exception:
        return None

def check_matrix(matrix, name):
    """Diagnostic check for a matrix (shape, NaN values)."""
    if matrix is None:
        return False
    print(f"--- Diagnosing matrix: {name} ---")
    print(f"  Shape: {matrix.shape}")
    has_nan = np.isnan(matrix).any()
    print(f"  Contains NaN: {has_nan}")
    if has_nan:
        nan_count = np.count_nonzero(np.isnan(matrix))
        print(f"  NaN count: {nan_count} / {matrix.size} ({nan_count/matrix.size:.2%})")
    if np.all(np.isnan(matrix)):
        print(f"WARNING: Matrix {name} is all NaN!")
        return False
    return True

def compute_global_min_max(file_list):
    """Iterate through all files to find the global min/max for normalization."""
    global GLOBAL_MIN, GLOBAL_MAX
    print("\n--- Computing global min/max for normalization ---")
    for file_path in file_list:
        try:
            with rasterio.open(file_path) as src:
                # Iterate through pairs of bands (temp, precip)
                for i in range(1, src.count, 2):
                    temp = src.read(i, masked=True).filled(np.nan)
                    precip = src.read(i + 1, masked=True).filled(np.nan)
                    if np.any(~np.isnan(precip)):
                        GLOBAL_MIN["precip"] = min(GLOBAL_MIN["precip"], np.nanmin(precip))
                        GLOBAL_MAX["precip"] = max(GLOBAL_MAX["precip"], np.nanmax(precip))
                    if np.any(~np.isnan(temp)):
                        GLOBAL_MIN["temp"] = min(GLOBAL_MIN["temp"], np.nanmin(temp))
                        GLOBAL_MAX["temp"] = max(GLOBAL_MAX["temp"], np.nanmax(temp))
        except Exception as e:
            print(f"Skipping file {file_path}: {e}")
    print(f"  Precipitation: min={GLOBAL_MIN['precip']}, max={GLOBAL_MAX['precip']}")
    print(f"  Temperature: min={GLOBAL_MIN['temp']}, max={GLOBAL_MAX['temp']}")

def normalize_matrix(matrix):
    """Normalize a matrix using pre-computed global min/max values."""
    precip = matrix[0]
    temp = matrix[1]
    norm_precip = (precip - GLOBAL_MIN["precip"]) / (GLOBAL_MAX["precip"] - GLOBAL_MIN["precip"])
    norm_temp = (temp - GLOBAL_MIN["temp"]) / (GLOBAL_MAX["temp"] - GLOBAL_MIN["temp"])
    return np.stack([norm_precip, norm_temp], axis=0)

def nan_euclidean_distance(A, B):
    """Calculate Euclidean distance, ignoring NaN values."""
    return np.sqrt(np.nansum((A - B)**2))

def process_file_for_distance(file_path, target_matrix):
    """Process a raster file to calculate distances against the target matrix."""
    distances = []
    try:
        with rasterio.open(file_path) as src:
            for i in range(1, src.count, 2):
                temp_idx = i
                precip_idx = i + 1
                desc = src.descriptions[temp_idx - 1]
                timestamp_str = desc.split('_')[0]
                try:
                    dt = datetime.datetime.strptime(timestamp_str, '%Y%m%dT%H')
                except ValueError:
                    continue
                
                temp = src.read(temp_idx, masked=True).filled(np.nan)
                precip = src.read(precip_idx, masked=True).filled(np.nan)
                matrix = np.stack([precip, temp], axis=0)

                if matrix.shape != target_matrix.shape:
                    continue

                matrix = normalize_matrix(matrix)
                dist = nan_euclidean_distance(target_matrix, matrix)
                distances.append((dt.strftime('%Y-%m-%d %H:%M:%S'), dist))
    except Exception as e:
        print(f"Error processing file {file_path}: {e}")
    return distances

# --- Main Execution ---
if __name__ == '__main__':
    print("--- Step 1: Build target matrix ---")
    target_file_path = TARGET_FILE_TEMPLATE.format(year=TARGET_YEAR)
    target_matrix = get_data_matrix_from_file(target_file_path, TARGET_YEAR, TARGET_MONTH, TARGET_DAY, TARGET_HOUR)

    if not check_matrix(target_matrix, "target matrix"):
        print("Failed to build a valid target matrix. Aborting.")
        exit()

    np.save(TARGET_MATRIX_NPY_FILE, target_matrix)

    print("--- Step 2: Search for all TIF files ---")
    all_files = sorted(glob.glob(os.path.join(DATA_DIRECTORY, "era5_land_6-hourly_*.tif")))
    if not all_files:
        print("No TIF files found. Please check the data directory.")
        exit()
    print(f"Found {len(all_files)} files.")

    print("--- Step 3: Compute global min/max ---")
    compute_global_min_max(all_files)

    print("--- Step 4: Normalize target matrix ---")
    norm_target_matrix = normalize_matrix(target_matrix)

    print("--- Step 5: Calculate normalized distances ---")
    all_distances = []
    for file_path in all_files:
        distances = process_file_for_distance(file_path, norm_target_matrix)
        all_distances.extend(distances)

    print(f"Calculated {len(all_distances)} distance records.")

    print(f"--- Step 6: Write to file {ALL_DISTANCES_NORM_FILE} ---")
    with open(ALL_DISTANCES_NORM_FILE, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Timestamp', 'Normalized_Euclidean_Distance'])
        writer.writerows(all_distances)

    print("All normalized distances calculated and saved.")