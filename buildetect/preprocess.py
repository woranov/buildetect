import logging
from functools import cache
from pathlib import Path
from typing import Literal

import pandas as pd

from buildetect import BASE_DIR

logger = logging.getLogger(__name__)

DEFAULT_DATASET_DIR = BASE_DIR / Path("dataset")


def parse_date(filename: str) -> str:
    _, date = filename.split("_")
    date, _, _ = date.rpartition(".")

    if "." in date:  # german date format
        date = "-".join(date.split(".")[::-1])

    return date


@cache
def get_image_paths(
    images_dir: Path = DEFAULT_DATASET_DIR / "images", buffer_size: int = 0
) -> list[Path]:
    buffer_dir = images_dir / str(buffer_size)
    return sorted(buffer_dir.glob("**/*.png"))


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


def load_image_metadata(
    path: Path = DEFAULT_DATASET_DIR / "image_metadata.parquet",
) -> pd.DataFrame:
    suff = path.suffix.lower()
    if suff == ".csv":
        return pd.read_csv(path, index_col=["building_id", "date"])
    elif suff == ".parquet":
        return pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported format: {suff}. Use .csv or .parquet.")


def get_or_create_image_metadata(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    path: Path | None = None,
    force: bool = False,
) -> pd.DataFrame:
    path = path or dataset_dir / "image_metadata.parquet"

    if path.exists() and not force:
        logger.info(f"loading image metadata from {path}")
        return load_image_metadata(path)
    else:
        logger.info("creating metadata")
        metadata = _get_image_metadata(
            building_data_path=dataset_dir / "dataset.csv",
            images_dir=dataset_dir / "images",
        )
        save_dataframe(metadata, path)
        logger.info(f"saved image metadata to {path}")

        return metadata


def save_dataframe(
    df: pd.DataFrame,
    path: Path,
    format: Literal["csv", "parquet"] = "parquet",
):
    path = path.with_suffix(f".{format}")
    path.parent.mkdir(parents=True, exist_ok=True)

    if format == "csv":
        df.to_csv(path)
    elif format == "parquet":
        df.to_parquet(path)
    else:
        raise ValueError(format)


def _get_building_metadata(
    building_data_path: Path = DEFAULT_DATASET_DIR / "dataset.csv",
) -> pd.DataFrame:
    building_df = pd.read_csv(building_data_path).rename(
        columns={
            "site_id": "building_id",
            "year_built": "construction_year",
        }
    )

    building_df = building_df.loc[building_df["usage"] == "example_category"]
    cyear_q001, cyear_q999 = building_df["construction_year"].quantile([0.01, 0.99])
    building_df = building_df.loc[
        (building_df["construction_year"] >= cyear_q001)
        & (building_df["construction_year"] <= cyear_q999)
    ]

    building_df = building_df.set_index("building_id")

    return building_df


def load_building_metadata(
    path: Path = DEFAULT_DATASET_DIR / "building_metadata.parquet",
) -> pd.DataFrame:
    suff = path.suffix.lower()
    if suff == ".csv":
        return pd.read_csv(path, index_col=["building_id"])
    elif suff == ".parquet":
        return pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported format: {suff}. Use .csv or .parquet.")


def get_or_create_building_metadata(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    path: Path | None = None,
    force: bool = False,
) -> pd.DataFrame:
    path = path or dataset_dir / "building_metadata.parquet"

    if path.exists() and not force:
        logger.info(f"loading building metadata from {path}")
        return load_building_metadata(path)
    else:
        logger.info("creating building metadata")
        metadata = _get_building_metadata(
            building_data_path=dataset_dir / "dataset.csv",
        )
        save_dataframe(metadata, path)
        logger.info(f"saved building metadata to {path}")

        return metadata
