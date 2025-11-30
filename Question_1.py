"""
q1_grid_filter.py
Inputs (expected under Data/):
 - delhi_ncr_region.geojson
 - rgb/ (image files)
 - optionally Data/coords.csv with columns: filename,lat,lon
Outputs (written to outputs/):
 - grid.geojson
 - grid_plot.png
 - images_with_grid.csv  (filename,lat,lon,grid_id)
"""
import os
from pathlib import Path
import geopandas as gpd
import pandas as pd
import numpy as np
from shapely.geometry import box, Point
import matplotlib.pyplot as plt
import re

BASE = Path.cwd()
DATA = BASE / "Data"
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)

SHAPE = DATA / "delhi_ncr_region.geojson"   # shapefile/geojson
RGB_DIR = DATA / "rgb"
COORDS_CSV = DATA / "coords.csv"            # optional
GRID_CRS = "EPSG:32644"  # metric CRS for 60km grid
CELL_SIZE_M = 60000      # 60 km

def load_shape():
    if not SHAPE.exists():
        raise FileNotFoundError(f"{SHAPE} not found")
    gdf = gpd.read_file(SHAPE)
    gdf = gdf.to_crs(GRID_CRS)
    print("Loaded region, bounds:", gdf.total_bounds)
    return gdf

def build_grid(gdf, cell=CELL_SIZE_M):
    minx, miny, maxx, maxy = gdf.total_bounds
    xs = np.arange(minx - cell, maxx + cell, cell)
    ys = np.arange(miny - cell, maxy + cell, cell)
    polys = []
    ids = []
    idx = 0
    for x in xs[:-1]:
        for y in ys[:-1]:
            polys.append(box(x, y, x+cell, y+cell))
            ids.append(idx)
            idx += 1
    grid = gpd.GeoDataFrame({"grid_id": ids, "geometry": polys}, crs=GRID_CRS)
    grid = grid[grid.intersects(gdf.union_all())].reset_index(drop=True)
    grid.to_file(OUT / "grid.geojson", driver="GeoJSON")
    print("Grid cells (intersecting):", len(grid))
    return grid

def plot_grid(gdf_proj, grid):
    ax = gdf_proj.to_crs("EPSG:3857").plot(facecolor='none', edgecolor='black', figsize=(8,8))
    grid.to_crs("EPSG:3857").boundary.plot(ax=ax, color='red', linewidth=0.5)
    ax.set_title("Delhi-NCR + 60x60 km Grid")
    plt.savefig(OUT / "grid_plot.png", dpi=150)
    plt.close()
    print("Saved grid_plot.png")

def get_coords_from_csv():
    if COORDS_CSV.exists():
        df = pd.read_csv(COORDS_CSV)
        if {'filename','lat','lon'}.issubset(df.columns):
            return df[['filename','lat','lon']].copy()
        else:
            print("coords.csv exists but missing required columns. Ignoring.")
    return None

def parse_coords_from_filename(fname):
    """
    Try to extract lat/lon from filename using simple regex patterns like:
    - 28.6123_77.2290.png
    - 28.6123-77.2290.png
    - lat28.61_lon77.22.png
    Returns (lat, lon) or (None, None)
    """
    s = fname
    # pattern: two floats separated by underscore or dash
    m = re.search(r'([-+]?\d{1,2}\.\d+)[_\- ]+([-+]?\d{1,3}\.\d+)', s)
    if m:
        lat = float(m.group(1)); lon = float(m.group(2))
        # some filenames might be lon_lat ordering; we guess lat in [ -90,90 ]
        if abs(lat) <= 90 and abs(lon) <= 180:
            return lat, lon
        if abs(lon) <= 90 and abs(lat) <= 180:
            # swap
            return lon, lat
    # try other patterns
    return None, None

def build_images_dataframe():
    df = get_coords_from_csv()
    if df is not None:
        print("Using coords.csv with", len(df), "rows")
        return df
    # else parse from filenames
    files = sorted([p.name for p in RGB_DIR.glob("*") if p.suffix.lower() in ('.png','.jpg','.jpeg')])
    rows = []
    for f in files:
        latlon = parse_coords_from_filename(f)
        if latlon[0] is not None:
            rows.append({'filename': f, 'lat': latlon[0], 'lon': latlon[1]})
        else:
            rows.append({'filename': f, 'lat': None, 'lon': None})
    df = pd.DataFrame(rows)
    print("Built dataframe from filenames, total images:", len(df))
    # warn if many missing coords
    missing = df['lat'].isna().sum()
    if missing > 0:
        print(f"Warning: {missing} images have no coordinates. You should provide coords.csv or ensure filenames include lat/lon.")
    return df

def assign_to_grid(df, grid):
    # drop rows lacking coords
    df2 = df.dropna(subset=['lat','lon']).copy()
    gimg = gpd.GeoDataFrame(df2, geometry=gpd.points_from_xy(df2.lon, df2.lat), crs="EPSG:4326")
    gimg_proj = gimg.to_crs(GRID_CRS)
    joined = gpd.sjoin(gimg_proj, grid[['grid_id','geometry']], how='left', predicate='within')
    out = joined[['filename','lat','lon','grid_id']].copy()
    out.to_csv(OUT / "images_with_grid.csv", index=False)
    print("Saved images_with_grid.csv (rows):", len(out))
    before = len(df)
    after = out['grid_id'].notna().sum()
    print(f"Images before: {before}, after filtering (inside grid): {after}")
    return out

def main():
    print("=== Q1: Grid & Filter ===")
    gdf_proj = load_shape()
    grid = build_grid(gdf_proj)
    plot_grid(gdf_proj, grid)
    df_images = build_images_dataframe()
    assign_to_grid(df_images, grid)
    print("Q1 done. Check outputs/ for results.")

if __name__ == "__main__":
    main()
