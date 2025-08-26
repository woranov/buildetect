import functools
import logging
import zipfile
from pathlib import Path
from typing import TypeAlias, overload

import numpy as np
import pandas as pd
import scipy.sparse
import torch
from matplotlib.path import Path as GeoPath
from numpy.typing import NDArray
from PIL import Image
from shapely import MultiPolygon, Polygon, wkt
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.decomposition import PCA
from sklearn.exceptions import NotFittedError
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from buildetect import BASE_DIR

logger = logging.getLogger(__name__)

# fmt: off
DEFAULT_DATASET_DIR = BASE_DIR / Path("dataset")
METADATA_COLS = [
    "attribute_103",
    "attribute_162",
    "attribute_40",
    "attribute_70",

    "attribute_01",
    "attribute_02",

    "attribute_08",
    "attribute_09",
    "attribute_06",
    "attribute_07",
    "attribute_10",
    "attribute_11",
    "attribute_12",
    "attribute_13",
    "attribute_14",

    "attribute_17",

    "attribute_19",
    "attribute_20",
    "attribute_21",

    "attribute_22",

    "attribute_24",
    "attribute_25",
    "attribute_26",
    "attribute_27",

    "attribute_30",
    "attribute_31",

    # "attribute_35",

    # "attribute_41",
    # "attribute_42",

    # "attribute_67",

    # "attribute_71",

    # "attribute_72",
    # "attribute_73",

    # "attribute_74",
    # "attribute_75",

    "attribute_76",
    "attribute_77",

    # "attribute_78",
    # "attribute_79",

    # "attribute_92",
    # "attribute_93",

    # "attribute_96",
    # "attribute_97",

    # "attribute_107",

    # "attribute_115",

    # "attribute_117",

    "attribute_156",
    # "attribute_157",
    "attribute_158",
    "attribute_159",

    # "attribute_160",
    # "attribute_163",

    # "attribute_165",
    # "attribute_166",

    # "attribute_168",
    # "attribute_169",
]
# fmt: on


# NOTE: we use first of january instead of mid-year as default replacement:
#   * if we would use mid-year, the maximum error could get up to 20 years worst-case
#   * with first of january, the maximum error is 12 months
#   * however, this can yield images being labeled as true where no building is visible yet
DATE_VALID_MONTH_DAY_REPLACEMENT = "01-01"
"replacement for dates with missing month and date (e.g., 1985-00-00 -> 1985-01-01)"

DATE_VALID_MONTH_DAY_MID_YEAR_REPLACEMENT = "07-02"


def parse_date_str(filename: str) -> str:
    _, date = filename.split("_")
    date, _, _ = date.rpartition(".")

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
    building_data_path: Path = DEFAULT_DATASET_DIR / "dataset.csv",
    images_dir: Path = DEFAULT_DATASET_DIR / "images",
    date_fix: str = DATE_VALID_MONTH_DAY_REPLACEMENT,
) -> pd.DataFrame:
    building_df = pd.read_csv(building_data_path).rename(
        columns={
            "site_id": "building_id",
            "year_built": "construction_year",
        }
    )

    imgs_data = []

    has_unpacked_images = any((images_dir / "4").glob("**/*.png"))

    if has_unpacked_images:
        for img_path in (images_dir / "4").glob("**/*.png"):
            date = parse_date_str(img_path.name)
            building_id = img_path.parent.name

            imgs_data.append(
                {
                    "building_id": building_id,
                    "date": date,
                    "filename": img_path.name,
                }
            )
    else:
        for building_imgs_zip in (images_dir / "4").iterdir():
            if not building_imgs_zip.is_file() or building_imgs_zip.suffix != ".zip":
                continue

            building_id = building_imgs_zip.stem

            with zipfile.ZipFile(building_imgs_zip) as zf:
                for item in zf.filelist:
                    date = parse_date_str(item.filename)

                    imgs_data.append(
                        {
                            "building_id": building_id,
                            "date": date,
                            "filename": item.filename,
                        }
                    )

    imgs_df = (
        pd.DataFrame(imgs_data)
        .sort_values(by=["building_id", "date"])
        # there's a few duplicates in the dataset
        # e.g. site_a_2022-02-23.png and site_a_23.02.2022.png
        .drop_duplicates(subset=["building_id", "date"])
        .reset_index(drop=True)
    )

    building_polygons = building_df.set_index("building_id")["geometry"]
    building_years: pd.Series[str] = building_df.set_index("building_id")[
        "construction_year"
    ]

    building_years_as_dates = building_years.map(
        lambda x: f"{x}-{DATE_VALID_MONTH_DAY_REPLACEMENT}"
    )
    imgs_dates_str = imgs_df["date"].map(functools.partial(to_valid_date_str, replacement=date_fix))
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


FloatOrArray: TypeAlias = float | NDArray[np.floating] | torch.Tensor


class BuildingMetadataTransformer(TransformerMixin, BaseEstimator):
    def __init__(
        self,
        transformer: TransformerMixin | None = None,
        construction_year_column: str = "construction_year",
        norm_year_min: int = 1900,
        norm_year_max: int = 2050,
    ):
        self.construction_year_column = construction_year_column
        self.norm_year_min = norm_year_min
        self.norm_year_max = norm_year_max

        self.transformer: TransformerMixin

        if transformer is not None:
            self.transformer = transformer
        else:
            # TODO: dimension reduction to prevent overfitting?
            self.transformer = Pipeline(
                [
                    (
                        "col_transforms",
                        ColumnTransformer(
                            transformers=[
                                (
                                    "num",
                                    make_pipeline(
                                        SimpleImputer(strategy="mean"),
                                        StandardScaler(),
                                    ),
                                    make_column_selector(dtype_include=np.number),  # type: ignore
                                ),
                                (
                                    "cat",
                                    make_pipeline(
                                        SimpleImputer(strategy="most_frequent"),
                                        OneHotEncoder(handle_unknown="ignore"),
                                    ),
                                    make_column_selector(dtype_include=object),  # type: ignore
                                ),
                                (
                                    "bool",
                                    "passthrough",
                                    make_column_selector(dtype_include=np.bool_),  # type: ignore
                                ),
                            ],
                            remainder="passthrough",
                            sparse_threshold=0,
                        ),
                    ),
                    ("reduce_dim", PCA(n_components=0.95)),
                ]
            )

    def fit(self, X: pd.DataFrame, y=None):  # type: ignore
        # years = X[self._construction_year_column].values.astype(float)
        # self.construction_year_scaler_.fit(years.reshape(-1, 1))

        X_processed = self._preprocess_data(X)

        self.transformer.fit(X_processed, y)  # type: ignore
        return self

    @overload
    def scale_year(self, year: float) -> float: ...
    @overload
    def scale_year(self, year: NDArray[np.floating]) -> NDArray[np.floating]: ...
    @overload
    def scale_year(self, year: torch.Tensor) -> torch.Tensor: ...
    def scale_year(self, year: FloatOrArray) -> FloatOrArray:
        return (year - self.norm_year_min) / (self.norm_year_max - self.norm_year_min)

    @overload
    def inverse_scale_year(self, year: float) -> float: ...
    @overload
    def inverse_scale_year(
        self, year: NDArray[np.floating]
    ) -> NDArray[np.floating]: ...
    @overload
    def inverse_scale_year(self, year: torch.Tensor) -> torch.Tensor: ...
    def inverse_scale_year(self, year: FloatOrArray) -> FloatOrArray:
        return (year * (self.norm_year_max - self.norm_year_min)) + self.norm_year_min

    @overload
    def scale_age(self, age: float) -> float: ...
    @overload
    def scale_age(self, age: NDArray[np.floating]) -> NDArray[np.floating]: ...
    @overload
    def scale_age(self, age: torch.Tensor) -> torch.Tensor: ...
    def scale_age(self, age: FloatOrArray) -> FloatOrArray:
        construction_year = self.norm_year_max - age

        return self.scale_year(construction_year)

    @overload
    def inverse_scale_age(self, age_norm: float) -> float: ...
    @overload
    def inverse_scale_age(
        self, age_norm: NDArray[np.floating]
    ) -> NDArray[np.floating]: ...
    @overload
    def inverse_scale_age(self, age_norm: torch.Tensor) -> torch.Tensor: ...
    def inverse_scale_age(self, age_norm: FloatOrArray) -> FloatOrArray:
        construction_year = self.inverse_scale_year(age_norm)
        return self.norm_year_max - construction_year

    def transform(self, X: pd.DataFrame) -> np.ndarray:  # type: ignore
        check_is_fitted(self)

        X_processed = self._preprocess_data(X)

        out = self.transformer.transform(X_processed)  # type: ignore
        assert not isinstance(out, scipy.sparse.spmatrix)

        return out

    def _preprocess_data(self, X: pd.DataFrame) -> pd.DataFrame:
        num_cols = X.select_dtypes(include=np.floating).columns.tolist()
        X_processed = X.copy()
        X_processed[num_cols] = X[num_cols].astype("float").replace(-999.0, np.nan)
        X_processed = X_processed.loc[:, METADATA_COLS]

        return X_processed

    def __sklearn_is_fitted__(self) -> bool:
        try:
            check_is_fitted(self.transformer)  # type: ignore
            return True
        except NotFittedError:
            return False


def get_or_create_image_metadata(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    date_fix: str = DATE_VALID_MONTH_DAY_REPLACEMENT,
    path: Path | None = None,
    force: bool = False,
) -> pd.DataFrame:
    path = path or dataset_dir / "image_metadata.parquet"

    if path.exists() and not force:
        logger.info(f"loading image metadata from {path}")
        return pd.read_parquet(path)
    else:
        logger.info("creating metadata")
        metadata = _get_image_metadata(
            building_data_path=dataset_dir / "dataset.csv",
            images_dir=dataset_dir / "images",
            date_fix=date_fix,
        )
        metadata.to_parquet(path)
        logger.info(f"saved image metadata to {path}")

        return metadata


def _get_building_metadata(
    building_data_path: Path = DEFAULT_DATASET_DIR / "dataset.csv",
) -> pd.DataFrame:
    df = pd.read_csv(building_data_path).rename(
        columns={
            "site_id": "building_id",
            "year_built": "construction_year",
        }
    )

    df = df.loc[df["category"] == "example_category"]
    cyear_q01, cyear_q99 = df["construction_year"].quantile([0.01, 0.99])
    df = df.loc[
        (df["construction_year"] >= cyear_q01) & (df["construction_year"] <= cyear_q99),
        :,
    ]

    df = df.set_index("building_id")
    return df


def get_or_create_building_metadata(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    path: Path | None = None,
    force: bool = False,
) -> pd.DataFrame:
    path = path or dataset_dir / "building_metadata.parquet"

    if path.exists() and not force:
        logger.info(f"loading building metadata from {path}")

        suff = path.suffix.lower()
        if suff == ".csv":
            return pd.read_csv(path, index_col=["building_id"])
        elif suff == ".parquet":
            return pd.read_parquet(path)
        else:
            raise ValueError(f"Unsupported format: {suff}. Use .csv or .parquet.")
    else:
        logger.info("creating building metadata")
        metadata = _get_building_metadata(
            building_data_path=dataset_dir / "dataset.csv",
        )
        metadata.to_parquet(path)
        logger.info(f"saved building metadata to {path}")

        return metadata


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


def add_polygon_mask_to_img(
    rgb_image: Image.Image,
    geometry_wkt: str,
    buffer_size: int = 0,
) -> Image.Image:
    rgb_array = np.array(rgb_image)

    if rgb_array.ndim != 3 or rgb_array.shape[2] != 3:
        raise ValueError("rgb_image must be an RGB PIL Image")

    image_height, image_width = rgb_array.shape[:2]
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

    rgba_array = np.concatenate([rgb_array, alpha_channel[..., np.newaxis]], axis=2)

    return Image.fromarray(rgba_array, mode="RGBA")
