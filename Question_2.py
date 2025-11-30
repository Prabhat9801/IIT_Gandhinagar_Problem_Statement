"""
q2_create_dataset.py
 - Reads outputs/images_with_grid.csv produced by q1
 - For each image, extracts 128x128 patch from worldcover raster centered at lat,lon
 - Computes mode label (most frequent class). Handles nodata and mixed cases.
 - Maps ESA codes to label names (verify mapping for your raster)
 - Produces outputs/images_labels.csv and Dataset/train.csv and Dataset/test.csv (60/40 stratified)
"""
import os
from pathlib import Path
import pandas as pd
import numpy as np
import rasterio
from rasterio.windows import Window
from scipy import stats
from pyproj import Transformer
from tqdm import tqdm

BASE = Path.cwd()
DATA = BASE / "Data"
OUT = BASE / "outputs"
DATASET_DIR = BASE / "Dataset"
OUT.mkdir(exist_ok=True)
DATASET_DIR.mkdir(exist_ok=True)

IMG_WITH_GRID = OUT / "images_with_grid.csv"
RASTER = DATA / "worldcover_bbox_delhi_ncr_2021.tif"
RGB_DIR = DATA / "rgb"

PATCH_SIZE_PX = 128  # per assignment, 128x128 patch from land_cover (10m per pixel)
MIN_DOMINANCE_RATIO = 0.4  # if dominant class < this proportion, we flag as mixed (tuneable)

# Example ESA WorldCover 2021 mapping -- **VERIFY** using your raster metadata.
ESA_MAP = {
    10: "Tree cover",
    20: "Shrubland",
    30: "Grassland",
    40: "Cropland",
    50: "Built-up",
    60: "Bare / sparse vegetation",
    70: "Snow & ice",
    80: "Permanent water",
    90: "Mangroves",
    95: "Wetland",   # some versions use 95 for wetland
    100: "Moss/lichen"
}
# If your raster uses different codes, edit ESA_MAP accordingly.

def load_images():
    if not IMG_WITH_GRID.exists():
        raise FileNotFoundError("Run q1_grid_filter.py first to generate images_with_grid.csv")
    df = pd.read_csv(IMG_WITH_GRID)
    # Keep only images assigned to grid (non-null grid_id)
    df = df[df['grid_id'].notna()].reset_index(drop=True)
    print("Images to label:", len(df))
    return df

def open_raster():
    if not RASTER.exists():
        raise FileNotFoundError(f"Raster not found: {RASTER}")
    src = rasterio.open(RASTER)
    print("Opened raster:", RASTER, "CRS:", src.crs)
    return src

def get_mode_from_patch(src, lon, lat, patch_px=PATCH_SIZE_PX):
    # transform lon/lat (EPSG:4326) to raster CRS (src.crs)
    transformer = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
    x, y = transformer.transform(lon, lat)  # note order: lon, lat -> x,y in raster CRS
    # rasterio.index returns (row, col)
    try:
        row, col = src.index(x, y)
    except Exception as e:
        return None, None, None
    half = patch_px // 2
    win = Window(col - half, row - half, patch_px, patch_px)
    arr = src.read(1, window=win, boundless=True, fill_value=src.nodata)
    # handle nodata
    if src.nodata is not None:
        valid = arr[arr != src.nodata]
    else:
        valid = arr.flatten()
    if valid.size == 0:
        return None, None, None
    vals, counts = np.unique(valid, return_counts=True)
    idx = counts.argmax()
    mode_val = int(vals[idx])
    dominance = counts[idx] / counts.sum()
    return mode_val, dominance, arr

def map_esa(code):
    return ESA_MAP.get(code, f"Unknown_{code}")

def process_all():
    df = load_images()
    src = open_raster()
    rows = []
    for _, r in tqdm(df.iterrows(), total=len(df)):
        fn = r['filename']
        lat = r['lat']; lon = r['lon']
        mode_val, dominance, arr = get_mode_from_patch(src, lon, lat)
        if mode_val is None:
            label_code = None
            label_name = None
            dominant_ratio = 0.0
        else:
            label_code = int(mode_val)
            label_name = map_esa(label_code)
            dominant_ratio = float(dominance)
        rows.append({'filename': fn, 'lat': lat, 'lon': lon,
                     'label_code': label_code, 'label_name': label_name,
                     'dominance': dominant_ratio})
    result = pd.DataFrame(rows)
    # Handle mixed cases (dominance below threshold)
    result['status'] = result['dominance'].apply(lambda x: 'mixed' if x < MIN_DOMINANCE_RATIO else 'ok')
    result.to_csv(OUT / "images_labels.csv", index=False)
    print("Saved images_labels.csv with", len(result), "rows")
    return result

def create_train_test(df):
    # Drop rows with unknown labels
    df2 = df[df['label_code'].notna() & (df['label_name'].notnull()) & (df['status'] == 'ok')].copy()
    print("After dropping unknown/mixed:", len(df2))
    # map label_name to integer class
    unique = sorted(df2['label_name'].unique())
    label2idx = {lab:i for i,lab in enumerate(unique)}
    df2['label_idx'] = df2['label_name'].map(label2idx)
    # stratified 60/40 split
    from sklearn.model_selection import train_test_split
    train, test = train_test_split(df2, test_size=0.4, stratify=df2['label_idx'], random_state=42)
    train.to_csv(DATASET_DIR / "train.csv", index=False)
    test.to_csv(DATASET_DIR / "test.csv", index=False)
    # save label map
    pd.Series(label2idx).to_frame('idx').to_csv(DATASET_DIR / "label_map.csv")
    print("Saved train/test CSVs and label_map. Train:", len(train), "Test:", len(test))
    return train, test, label2idx

if __name__ == "__main__":
    df = process_all()
    train, test, label2idx = create_train_test(df)
