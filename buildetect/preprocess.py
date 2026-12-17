import functools
import json
import logging
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.path import Path as GeoPath
from PIL import Image
from shapely import MultiPolygon, Polygon, wkt

from buildetect import BASE_DIR

logger = logging.getLogger(__name__)

DEFAULT_DATASET_DIR = (
    Path(os.environ.get("BUILDETECT_DATASET_DIR", BASE_DIR / "dataset"))
    .expanduser()
    .resolve()
)


def dataset_layout(dataset_dir: Path) -> dict:
    """Optional source paths and column aliases belong to the local dataset."""
    path = dataset_dir / "layout.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def images_dir(dataset_dir: Path) -> Path:
    return dataset_dir / dataset_layout(dataset_dir).get("images_dir", "images")


def read_buildings(dataset_dir: Path, path: Path | None = None) -> pd.DataFrame:
    layout = dataset_layout(dataset_dir)
    aliases = layout.get("columns", {}) if path is None else {}
    path = path or dataset_dir / layout.get("buildings_csv", "buildings.csv")
    names = {
        aliases.get(key, key): key
        for key in ("building_id", "construction_year", "geometry")
    }
    buildings = pd.read_csv(
        path, usecols=lambda name: name in names, dtype=str, keep_default_na=False
    ).rename(columns=names)
    for key in ("building_id", "construction_year"):
        if key not in buildings or buildings[key].eq("").any():
            raise ValueError(f"Expected a nonempty {key} for every building")
    buildings["construction_year"] = buildings.construction_year.astype(int)
    return buildings.set_index("building_id", verify_integrity=True)


DATE_VALID_MONTH_DAY_REPLACEMENT = "01-01"
"replacement for dates with missing month and date (e.g., 1985-00-00 -> 1985-01-01)"

DATE_VALID_MONTH_DAY_MID_YEAR_REPLACEMENT = "07-02"


def parse_date_str(filename: str) -> str:
    date = Path(filename).stem.rsplit("_", 1)[-1]

    if "." in date:  # german date format
        date = "-".join(date.split(".")[::-1])

    return date


def to_valid_date_str(
    date_str: str, replacement: str = DATE_VALID_MONTH_DAY_REPLACEMENT
) -> str:
    if date_str.endswith("-00-00"):
        return date_str.replace("-00-00", f"-{replacement}")

    if date_str.endswith("-00"):  # just the day missing
        return date_str[:-2] + "01"

    return date_str


def to_date(
    date_str: str, replacement: str = DATE_VALID_MONTH_DAY_REPLACEMENT
) -> pd.Timestamp:
    valid_date_str = to_valid_date_str(date_str, replacement)
    return pd.to_datetime(valid_date_str)


def _get_image_metadata(
    buildings: pd.DataFrame,
    root: Path,
    date_fix: str = DATE_VALID_MONTH_DAY_REPLACEMENT,
) -> pd.DataFrame:
    rows = []
    for building_id in buildings.index:
        folder = root / building_id
        archive = root / f"{building_id}.zip"
        if folder.is_dir():
            files = [f.name for f in folder.iterdir() if f.is_file()]
        elif archive.is_file():
            with zipfile.ZipFile(archive) as zf:
                files = zf.namelist()
        else:
            continue
        for filename in sorted(files):
            if Path(filename).suffix.lower() in {".png", ".jpg", ".jpeg"}:
                rows.append((building_id, parse_date_str(filename), filename))
    if not rows:
        raise ValueError(f"No matching building images found in {root}")
    imgs_df = (
        pd.DataFrame(rows, columns=["building_id", "date", "filename"])
        .sort_values(["building_id", "date"])
        .drop_duplicates(["building_id", "date"])
        .reset_index(drop=True)
    )
    building_polygons = buildings.get("geometry", pd.Series(dtype=str))
    building_years = buildings["construction_year"]
    building_years_as_dates = building_years.map(
        lambda x: f"{x}-{DATE_VALID_MONTH_DAY_REPLACEMENT}"
    )
    imgs_dates_str = imgs_df["date"].map(
        functools.partial(to_valid_date_str, replacement=date_fix)
    )
    imgs_dates = imgs_dates_str.map(functools.partial(to_date, replacement=date_fix))
    imgs_df = imgs_df.assign(
        construction_year=imgs_df["building_id"].map(building_years),
        date=imgs_df["date"],
        date_valid=imgs_dates_str,
        is_constructed=(
            imgs_dates_str >= imgs_df["building_id"].map(building_years_as_dates)
        ),
        polygon=imgs_df["building_id"].map(building_polygons),
    )

    imgs_df["is_constructed_confidence"] = np.where(
        imgs_df["is_constructed"],
        1.0,
        0.0,
    )

    @functools.lru_cache(maxsize=1000)
    def get_total_days_in_year(date: pd.Timestamp) -> int:
        return (date + pd.offsets.YearEnd()).dayofyear

    def get_relative_day_of_year(date: pd.Timestamp) -> float:
        total_days = get_total_days_in_year(date)
        return date.dayofyear / total_days

    calc_confidence_mask = imgs_dates.dt.year == imgs_df["construction_year"]
    imgs_df.loc[calc_confidence_mask, "is_constructed_confidence"] = imgs_dates[
        calc_confidence_mask
    ].map(get_relative_day_of_year)

    imgs_df = imgs_df.set_index(["building_id", "date"])

    if not imgs_df.index.is_unique:
        raise ValueError(
            f"image metadata index not unique: {imgs_df.index.value_counts()[:3]}"
        )

    return imgs_df


def get_or_create_image_metadata(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    date_fix: str = DATE_VALID_MONTH_DAY_REPLACEMENT,
    path: Path | None = None,
    force: bool = False,
    buffer_size: int = 4,
    buildings: pd.DataFrame | None = None,
) -> pd.DataFrame:
    # Keep the original cache name for the default crop.
    name = "image_metadata" if buffer_size == 4 else f"image_metadata_{buffer_size}"
    path = path or dataset_dir / f"{name}.parquet"
    if path.exists() and not force:
        return pd.read_parquet(path)
    if buildings is None:
        buildings = get_or_create_building_metadata(dataset_dir)
    metadata = _get_image_metadata(
        buildings, images_dir(dataset_dir) / str(buffer_size), date_fix
    )
    metadata.to_parquet(path)
    return metadata


def get_or_create_building_metadata(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    path: Path | None = None,
    force: bool = False,
) -> pd.DataFrame:
    if path is not None and path.suffix.lower() == ".csv":
        return read_buildings(dataset_dir, path)
    path = path or dataset_dir / "building_metadata.parquet"
    if path.suffix.lower() != ".parquet":
        raise ValueError("Expected a CSV or Parquet file")
    if path.exists() and not force:
        import pyarrow.parquet as pq

        schema = pq.read_schema(path)
        columns = [
            key for key in ("construction_year", "geometry") if key in schema.names
        ]
        return pd.read_parquet(path, columns=columns)
    buildings = read_buildings(dataset_dir)
    buildings.to_parquet(path)
    return buildings


def geo_to_pixel(
    x: float,
    y: float,
    bounds_xmin: float,
    bounds_ymin: float,
    bounds_xmax: float,
    bounds_ymax: float,
    image_width: int,
    image_height: int,
) -> tuple[float, float]:
    x_px = (x - bounds_xmin) / (bounds_xmax - bounds_xmin) * image_width
    y_px = image_height - (y - bounds_ymin) / (bounds_ymax - bounds_ymin) * image_height
    return x_px, y_px


def rasterize_polygon_mask(
    geometry_wkt: str,
    image_size: tuple[int, int],
    buffer_size: int = 0,
) -> Image.Image:
    image_width, image_height = image_size
    geom = wkt.loads(geometry_wkt)

    bounds_xmin, bounds_ymin, bounds_xmax, bounds_ymax = geom.bounds
    bounds_xmin -= buffer_size
    bounds_ymin -= buffer_size
    bounds_xmax += buffer_size
    bounds_ymax += buffer_size
    to_pixel = functools.partial(
        geo_to_pixel,
        bounds_xmin=bounds_xmin,
        bounds_ymin=bounds_ymin,
        bounds_xmax=bounds_xmax,
        bounds_ymax=bounds_ymax,
        image_width=image_width,
        image_height=image_height,
    )

    y_coords, x_coords = np.mgrid[0:image_height, 0:image_width]
    points = np.column_stack((x_coords.ravel(), y_coords.ravel()))

    alpha_channel = np.zeros((image_height, image_width), dtype=np.uint8)

    if isinstance(geom, MultiPolygon):
        polygons = geom.geoms
    else:
        assert isinstance(geom, Polygon)
        polygons = [geom]

    for poly in polygons:
        exterior_coords = np.array([to_pixel(x, y) for x, y in poly.exterior.coords])
        exterior_path = GeoPath(exterior_coords)

        exterior_mask = exterior_path.contains_points(points).reshape(
            image_height, image_width
        )

        alpha_channel[exterior_mask] = 255

        # subtract holes (interior rings)
        for interior in poly.interiors:
            interior_coords = np.array([to_pixel(x, y) for x, y in interior.coords])
            interior_path = GeoPath(interior_coords)
            interior_mask = interior_path.contains_points(points).reshape(
                image_height, image_width
            )
            alpha_channel[interior_mask] = 0

    return Image.fromarray(alpha_channel)


def add_polygon_mask_to_img(
    rgb_image: Image.Image, geometry_wkt: str, buffer_size: int = 0
) -> Image.Image:
    if rgb_image.mode != "RGB":
        raise ValueError("rgb_image must be an RGB PIL Image")
    rgba = rgb_image.copy()
    rgba.putalpha(rasterize_polygon_mask(geometry_wkt, rgb_image.size, buffer_size))
    return rgba
