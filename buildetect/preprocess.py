import logging
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.exceptions import NotFittedError
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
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

    "attribute_35",

    "attribute_41",
    "attribute_42",

    "attribute_67",

    "attribute_71",

    "attribute_72",
    "attribute_73",

    "attribute_74",
    "attribute_75",

    "attribute_76",
    "attribute_77",

    "attribute_78",
    "attribute_79",

    "attribute_92",
    "attribute_93",

    "attribute_96",
    "attribute_97",

    "attribute_107",

    "attribute_115",

    "attribute_117",

    "attribute_156",
    # "attribute_157",
    "attribute_158",
    "attribute_159",

    "attribute_160",
    "attribute_163",

    "attribute_165",
    "attribute_166",

    "attribute_168",
    "attribute_169",
]
# fmt: on


def parse_date(filename: str) -> str:
    _, date = filename.split("_")
    date, _, _ = date.rpartition(".")

    if "." in date:  # german date format
        date = "-".join(date.split(".")[::-1])

    return date


def _get_image_metadata(
    building_data_path: Path = DEFAULT_DATASET_DIR / "dataset.csv",
    images_dir: Path = DEFAULT_DATASET_DIR / "images",
) -> pd.DataFrame:
    # TODO: include polygon data

    building_df = pd.read_csv(building_data_path).rename(
        columns={
            "site_id": "building_id",
            "year_built": "construction_year",
        }
    )

    imgs_data = []

    for img_path in (images_dir / "0").glob("**/*.png"):
        date = parse_date(img_path.name)
        building_id = img_path.parent.name

        imgs_data.append(
            {
                "building_id": building_id,
                "date": date,
                "filename": img_path.name,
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

    # XXX: how do we handle construction year matching image date's year?
    #   for now, use mid-year (july 2nd) as construction date
    building_years_as_dates = building_years.map(lambda x: f"{x}-07-02")
    imgs_df = imgs_df.assign(
        construction_year=imgs_df["building_id"].map(building_years),
        is_constructed=(
            imgs_df["date"] >= imgs_df["building_id"].map(building_years_as_dates)
        ),
        polygon=imgs_df["building_id"].map(building_polygons),
    ).set_index(["building_id", "date"])

    if not imgs_df.index.is_unique:
        raise ValueError(
            f"image metadata index not unique: {imgs_df.index.value_counts()[:3]}"
        )

    return imgs_df


class BuildingMetadataTransformer(TransformerMixin, BaseEstimator):
    def __init__(
        self,
        column_transformer: ColumnTransformer | None = None,
        construction_year_column: str = "construction_year",
        norm_ref_years: tuple[int, int] = (1900, 2050)
    ):
        self._construction_year_column = construction_year_column
        self._norm_ref_years = norm_ref_years

        if column_transformer is not None:
            self.column_transformer_ = column_transformer
        else:
            self.column_transformer_ = ColumnTransformer(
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
            )

    def fit(self, X: pd.DataFrame, y=None):  # type: ignore
        # years = X[self._construction_year_column].values.astype(float)
        # self.construction_year_scaler_.fit(years.reshape(-1, 1))

        X_processed = self._preprocess_data(X)

        self.column_transformer_.fit(X_processed, y)
        return self

    def scale_construction_year(self, year: float | np.ndarray) -> np.ndarray:
        check_is_fitted(self)

        if not isinstance(year, np.ndarray):
            year = np.array([[year]])
        elif year.ndim == 1:
            year = year.reshape(-1, 1)

        return (
            year - self._norm_ref_years[0]
        ) / (self._norm_ref_years[1] - self._norm_ref_years[0])

    def inverse_scale_construction_year(self, year: float | np.ndarray) -> np.ndarray:
        check_is_fitted(self)

        if not isinstance(year, np.ndarray):
            year = np.array([[year]])
        elif year.ndim == 1:
            year = year.reshape(-1, 1)

        return (
            year * (self._norm_ref_years[1] - self._norm_ref_years[0])
        ) + self._norm_ref_years[0]

    def scale_building_age(self, age: float | np.ndarray) -> np.ndarray:
        check_is_fitted(self)

        if not isinstance(age, np.ndarray):
            age = np.array([[age]])
        elif age.ndim == 1:
            age = age.reshape(-1, 1)

        construction_year = self._norm_ref_years[1] - age

        return self.scale_construction_year(construction_year)


    def inverse_scale_building_age(self, age_norm: float | np.ndarray) -> np.ndarray:
        check_is_fitted(self)

        if not isinstance(age_norm, np.ndarray):
            age_norm = np.array([[age_norm]])
        elif age_norm.ndim == 1:
            age_norm = age_norm.reshape(-1, 1)

        construction_year = self.inverse_scale_construction_year(age_norm)
        return self._norm_ref_years[1] - construction_year


    def transform(self, X: pd.DataFrame) -> np.ndarray:  # type: ignore
        check_is_fitted(self)

        X_processed = self._preprocess_data(X)

        out = self.column_transformer_.transform(X_processed)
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
            check_is_fitted(self.column_transformer_)
            return True
        except NotFittedError:
            return False


def get_or_create_image_metadata(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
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
