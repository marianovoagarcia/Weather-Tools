# ==============================================================================
# Automated MRMS Multi-Boundary 24h Rainfall Script (GitHub Actions Ready)
# ==============================================================================

import os
import gzip
import shutil
import time
import zipfile
import datetime
from datetime import timedelta, timezone
import warnings
import logging
import requests
import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from concurrent.futures import ThreadPoolExecutor, as_completed

# Silence noisy third-party loggers & warnings
warnings.filterwarnings("ignore")
logging.getLogger("cfgrib").setLevel(logging.ERROR)

# ==========================================
# === 1. Configuration Inputs ===
# ==========================================
IsToday = True                    # Always target current AST date on GitHub Actions
days_back = 1
mask_water = True
plot_huc10_watersheds = True
plot_huc12_watersheds = False
plot_municipalities = True
plot_kml_drainage_basins = True

# 10Z = 6:00 AM AST (6 AM to 6 AM AST 24-hour accumulation)
# Note: Change to 12 if you prefer 8 AM to 8 AM AST (12Z)
hour = 10
hour_str_for_24h = f"{hour:02d}0000"

AST_TZ = timezone(timedelta(hours=-4))
if IsToday:
    anchor_dt = datetime.datetime.now(AST_TZ).date()
else:
    current_date = "2026-12-31"
    anchor_dt = datetime.datetime.strptime(current_date, "%Y-%m-%d").date()

# Directory Structure (local to GitHub Actions runner)
base_dir = os.path.join(os.getcwd(), "mrms_tmp")
grib_dir = os.path.join(base_dir, "grib_files")
shp_dir = os.path.join(base_dir, "shapefiles")
export_dir = os.path.join(os.getcwd(), "web_images")

os.makedirs(grib_dir, exist_ok=True)
os.makedirs(shp_dir, exist_ok=True)
os.makedirs(export_dir, exist_ok=True)

# Output paths (fixed filenames for permanent Drive URLs)
MAP_OUTPUT_PATH = os.path.join(export_dir, "mrms_24h_latest.png")
CSV_OUTPUT_PATH = os.path.join(export_dir, "mrms_24h_watersheds.csv")

# PR & USVI Bounding Box [-180..180 format]
PR_VI_BOUNDS = [-67.6, 17.5, -64.2, 18.9]
exclude_keywords = ['-Atlantic', '-Caribbean', 'Desecheo', 'Vieques', 'Culebra', 'Mona']

# ==========================================
# === 2. Data Fetching & Boundary Helpers ===
# ==========================================

def _download_mrms_24h(date_obj, retries=3):
    """Downloads and uncompresses a single MRMS 24H file with retries."""
    ymd = date_obj.strftime("%Y%m%d")
    fname = f"{ymd}-{hour_str_for_24h}.grib2"
    gz_fname = f"{fname}.gz"

    url = (
        f"https://noaa-mrms-pds.s3.amazonaws.com/CARIB/"
        f"MultiSensor_QPE_24H_Pass2_00.00/{ymd}/"
        f"MRMS_MultiSensor_QPE_24H_Pass2_00.00_{gz_fname}"
    )
    local_gz = os.path.join(grib_dir, gz_fname)
    local_grib = os.path.join(grib_dir, fname)

    if os.path.exists(local_grib):
        return date_obj, local_grib

    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, stream=True, timeout=60)
            if r.status_code == 200:
                with open(local_gz, "wb") as f:
                    for chunk in r.iter_content(chunk_size=8192):
                        f.write(chunk)

                with gzip.open(local_gz, 'rb') as f_in:
                    with open(local_grib, 'wb') as f_out:
                        shutil.copyfileobj(f_in, f_out)

                if os.path.exists(local_gz):
                    os.remove(local_gz)

                print(f"[MRMS] Downloaded {url}")
                return date_obj, local_grib
            else:
                print(f"[MRMS] HTTP {r.status_code} for {ymd} (attempt {attempt}/{retries})")
        except Exception as e:
            print(f"[MRMS] Exception downloading {ymd} (attempt {attempt}/{retries}): {e}")

        if attempt < retries:
            time.sleep(10 * attempt)

    return date_obj, None

def get_counties_shapefile():
    shp_url = "https://www2.census.gov/geo/tiger/GENZ2022/shp/cb_2022_us_county_500k.zip"
    zip_path = os.path.join(shp_dir, "counties_500k.zip")
    extract_folder = os.path.join(shp_dir, "counties_extracted")

    if not os.path.exists(zip_path):
        try:
            r = requests.get(shp_url, stream=True, timeout=120)
            r.raise_for_status()
            with open(zip_path, 'wb') as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
        except Exception as e:
            print(f"[SHP] Error downloading counties shapefile: {e}")
            return None

    if not os.path.exists(extract_folder):
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_folder)

    try:
        shp_file = os.path.join(extract_folder, "cb_2022_us_county_500k.shp")
        gdf = gpd.read_file(shp_file)
        return gdf[gdf['STATEFP'].isin(['72', '78'])].to_crs(epsg=4326)
    except Exception as e:
        print(f"[SHP] Error reading shapefile: {e}")
        return None

def get_huc10_watersheds():
    url = "https://hydro.nationalmap.gov/arcgis/rest/services/wbd/MapServer/5/query?where=huc10+LIKE+'2101%25'&outFields=name,huc10,areasqkm&f=geojson"
    try:
        return gpd.read_file(url).to_crs(epsg=4326)
    except Exception as e:
        print(f"[ERROR] Failed to fetch HUC-10 watershed data: {e}")
        return None

def get_huc12_watersheds():
    url = "https://hydro.nationalmap.gov/arcgis/rest/services/wbd/MapServer/6/query?where=huc12+LIKE+'2101%25'&outFields=name,huc12,areasqkm&f=geojson"
    try:
        return gpd.read_file(url).to_crs(epsg=4326)
    except Exception as e:
        print(f"[ERROR] Failed to fetch HUC-12 watershed data: {e}")
        return None

def get_kml_drainage_basins():
    kml_url = "https://www.weather.gov/media/sju/kml/Drainage_Basins_PR.kml"
    kml_path = os.path.join(shp_dir, "Drainage_Basins_PR.kml")

    if not os.path.exists(kml_path):
        try:
            r = requests.get(kml_url, stream=True, timeout=120)
            r.raise_for_status()
            with open(kml_path, 'wb') as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
        except Exception as e:
            print(f"[KML] Error downloading KML: {e}")
            return None

    try:
        return gpd.read_file(kml_path, driver='KML', crs="EPSG:4326")
    except Exception as e:
        print(f"[KML] Error reading KML file: {e}")
        return None

def get_discrete_levels_and_cmap(max_val):
    if max_val < 10:
        mylevels = [0,0.1,0.2,0.3,0.4,0.5,0.75,1.0,1.5,2.0,2.5,3.0,4,5,6,8,10]
    elif max_val < 18:
        mylevels = [0.01, 0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 1.00, 1.25, 1.50, 2.00,
                    2.50, 3.00, 3.50, 4.00, 5.00, 6.00, 7.00, 8.00, 9.00, 10.00, 12.00, 14.00, 16.00]
    else:
        mylevels = [0.01,0.05,0.10,0.25,0.5,1,1.5,2,2.5,3,4,5,6,7,8,9,10,12,14,16,18,20,24]

    colors = [
        'w','#00FFFF', '#00B5FF', '#0080FF', '#0000FF', '#00FF00',
        '#00C800', '#009000', '#005000', '#FFFF00', '#E7C200',
        '#DAA520', '#CD853F', '#FF8C00', '#FF5050', '#FF0000',
        '#B40000', '#FF00FF', '#BA55D3', '#800080', '#4B0082',
        '#FFFFFF', '#E6E6FA', '#ADD8E6', '#FFFACD'
    ]
    cmap = ListedColormap(colors[:len(mylevels)-1])
    norm = BoundaryNorm(mylevels, ncolors=len(colors[:len(mylevels)-1]), clip=False)
    return mylevels, cmap, norm

# ==========================================
# === 3. Download & Process MRMS Data ===
# ==========================================
print(f"\n--- Processing {days_back}-Day MRMS Accumulation ending {anchor_dt} at {hour:02d}Z ---")
target_dates = [anchor_dt - datetime.timedelta(days=i) for i in range(days_back)]

results = {}
with ThreadPoolExecutor(max_workers=min(8, days_back)) as executor:
    futures = {executor.submit(_download_mrms_24h, d): d for d in target_dates}
    for future in as_completed(futures):
        date_obj, gpath = future.result()
        results[date_obj] = gpath

datasets = []
dates_processed = []

for target_date in target_dates:
    gpath = results.get(target_date)
    if not gpath:
        continue
    try:
        ds = xr.open_dataset(gpath, engine="cfgrib")
        varname = list(ds.data_vars)[0]
        da = ds[varname]

        da = da.assign_coords(longitude=(((da.longitude + 180) % 360) - 180))
        da = da.sortby('longitude')
        da = da.sortby('latitude')

        da_cropped = da.sel(
            longitude=slice(PR_VI_BOUNDS[0], PR_VI_BOUNDS[2]),
            latitude=slice(PR_VI_BOUNDS[1], PR_VI_BOUNDS[3])
        )
        datasets.append(da_cropped)
        dates_processed.append(target_date)
    except Exception as e:
        print(f"[WARN] Error opening dataset {gpath}: {e}")

if not datasets:
    raise RuntimeError(f"No valid MRMS datasets were loaded for {anchor_dt} {hour:02d}Z.")

combined_da = xr.concat(datasets, dim='time')
total_inches = combined_da.sum(dim='time') / 25.4
total_inches = total_inches.where(total_inches >= 0)

# Load boundary layers
counties_gdf = get_counties_shapefile() if plot_municipalities else None
gdf_huc10_watersheds = get_huc10_watersheds() if plot_huc10_watersheds else None
gdf_huc12_watersheds = get_huc12_watersheds() if plot_huc12_watersheds else None
gdf_kml_basins = get_kml_drainage_basins() if plot_kml_drainage_basins else None

for gdf in [gdf_huc10_watersheds, gdf_huc12_watersheds, gdf_kml_basins]:
    if gdf is not None and not gdf.empty:
        col = 'name' if 'name' in gdf.columns else 'Name'
        for kw in exclude_keywords:
            gdf.drop(gdf[gdf[col].str.contains(kw, case=False, na=False)].index, inplace=True)

# ==========================================
# === 4. Statistical Calculations ===
# ==========================================
gdf_for_stats = None
stats_watershed_type = ""

if plot_huc12_watersheds and gdf_huc12_watersheds is not None:
    gdf_for_stats = gdf_huc12_watersheds
    stats_watershed_type = "HUC12_Watershed"
elif plot_huc10_watersheds and gdf_huc10_watersheds is not None:
    gdf_for_stats = gdf_huc10_watersheds
    stats_watershed_type = "HUC10_Watershed"
elif plot_kml_drainage_basins and gdf_kml_basins is not None:
    gdf_for_stats = gdf_kml_basins
    stats_watershed_type = "KML_Drainage_Basin"

if gdf_for_stats is not None:
    rainfall_df = total_inches.to_dataframe(name='rainfall_in').dropna().reset_index()
    rainfall_gdf = gpd.GeoDataFrame(
        rainfall_df,
        geometry=gpd.points_from_xy(rainfall_df.longitude, rainfall_df.latitude),
        crs="EPSG:4326"
    )

    join_col = 'Name' if stats_watershed_type == "KML_Drainage_Basin" else 'name'
    joined = gpd.sjoin(rainfall_gdf, gdf_for_stats[[join_col, 'geometry']], how='inner', predicate='within')

    watershed_stats_df = joined.groupby(join_col)['rainfall_in'].agg(['max', 'mean']).reset_index()
    watershed_stats_df.columns = ['Watershed', 'Max Rainfall (in)', 'Average Rainfall (in)']
    watershed_stats_df = watershed_stats_df.round({'Max Rainfall (in)': 2, 'Average Rainfall (in)': 2})
    watershed_stats_df = watershed_stats_df.sort_values(by='Max Rainfall (in)', ascending=False)

    watershed_stats_df.to_csv(CSV_OUTPUT_PATH, index=False)
    print(f"[EXPORT] Saved watershed statistics to: {CSV_OUTPUT_PATH} ({len(watershed_stats_df)} rows)")

# ==========================================
# === 5. Render & Export Accumulation Map ===
# ==========================================
fig, ax = plt.subplots(figsize=(16, 10), subplot_kw={'projection': ccrs.PlateCarree()})
ax.set_extent([-67.6, -64.2, 17.5, 18.9], crs=ccrs.PlateCarree())

if mask_water:
    ocean_mask = cfeature.NaturalEarthFeature('physical', 'ocean', '10m', edgecolor='none', facecolor='white', zorder=5)
    ax.add_feature(ocean_mask)
else:
    ax.add_feature(cfeature.LAND, alpha=0.1, zorder=1)
    ax.add_feature(cfeature.OCEAN, alpha=0.05, zorder=1)

vmax = float(total_inches.max().values)
mylevels, mycmap, mynorm = get_discrete_levels_and_cmap(vmax)

pm = ax.contourf(
    total_inches.longitude, total_inches.latitude, total_inches.values,
    levels=mylevels, cmap=mycmap, norm=mynorm, alpha=0.85,
    transform=ccrs.PlateCarree(), zorder=3
)

def safe_plot_boundary(gdf, color, linewidth, label, zorder):
    if gdf is None or gdf.empty:
        return None
    valid_gdf = gdf[~gdf.is_empty & gdf.geometry.notna()].copy()
    if valid_gdf.empty:
        return None
    return valid_gdf.plot(
        ax=ax, facecolor='none', edgecolor=color, linewidth=linewidth,
        transform=ccrs.PlateCarree(), zorder=zorder, label=label
    )

if plot_huc10_watersheds:
    safe_plot_boundary(gdf_huc10_watersheds, color='gray', linewidth=1.0, label='HUC-10 Watersheds', zorder=7)
if plot_huc12_watersheds:
    safe_plot_boundary(gdf_huc12_watersheds, color='gray', linewidth=0.5, label='HUC-12 Watersheds', zorder=7)
if plot_kml_drainage_basins:
    safe_plot_boundary(gdf_kml_basins, color='black', linewidth=1.5, label='KML Drainage Basins', zorder=9)
if plot_municipalities:
    safe_plot_boundary(counties_gdf, color='black', linewidth=0.25, label='Municipalities', zorder=8)

cbar = plt.colorbar(pm, ax=ax, orientation="horizontal", pad=0.03, ticks=mylevels, shrink=0.9)
cbar.set_label("Accumulated Rainfall (inches)", fontsize=13, fontweight='bold')
cbar.ax.tick_params(labelsize=9)

start_date_obj = min(dates_processed)
end_date_obj = max(dates_processed)
start_str = (start_date_obj - timedelta(days=1)).strftime("%m/%d/%Y")
end_str = end_date_obj.strftime("%m/%d/%Y")

fig.text(0.5, 0.93, "Rainfall Totals for Puerto Rico and the U.S. Virgin Islands", ha='center', fontsize=22, fontweight='bold')
fig.text(0.5, 0.90, f"Valid from {start_str} {hour:02d}Z to {end_str} {hour:02d}Z (6 AM – 6 AM AST)", ha='center', fontsize=16)
fig.text(0.5, 0.87, "National Weather Service WFO San Juan", ha='center', fontsize=13)
fig.text(0.5, 0.85, "Data Source: NSSL MRMS Rain Gauge-Adjusted Radar Rainfall Accumulation", ha='center', fontsize=11, color='darkblue')

ax.axis('off')

fig.savefig(MAP_OUTPUT_PATH, dpi=300, bbox_inches='tight')
plt.close(fig)
print(f"[EXPORT] Saved high-resolution map to: {MAP_OUTPUT_PATH}")

# ==========================================
# === 6. Cleanup Temporary Files ===
# ==========================================
shutil.rmtree(base_dir, ignore_errors=True)
