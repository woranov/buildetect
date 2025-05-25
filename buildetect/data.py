from collections.abc import Callable
from functools import cache, cached_property
from pathlib import Path
from typing import TypedDict

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from buildetect import BASE_DIR

type Transform = Callable[[Image.Image], torch.Tensor]

DEFAULT_DATASET_DIR = BASE_DIR / Path("dataset")
IMGNET_TRANSFORM: Transform = T.Compose(
    [
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def parse_date(filename: str) -> str:
    _, date = filename.split("_")
    date, _, _ = date.rpartition(".")

    if "." in date:  # german date format
        date = "-".join(date.split(".")[::-1])

    return date


@cache
def get_image_paths(images_dir: Path = DEFAULT_DATASET_DIR / "images", buffer_size: int = 0) -> list[Path]:
    buffer_dir = images_dir / str(buffer_size)
    return sorted(buffer_dir.glob("**/*.png"))


@cache
def get_image_metadata(
    building_data_path: Path = DEFAULT_DATASET_DIR / "dataset.csv",
    images_dir: Path = DEFAULT_DATASET_DIR / "images",
) -> pd.DataFrame:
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
        .reset_index(drop=True)
    )

    building_years: pd.Series[str] = building_df.set_index("building_id")[
        "construction_year"
    ]
    building_years_as_dates = building_years.map(lambda x: f"{x}-00-00")
    imgs_df = imgs_df.assign(
        construction_year=imgs_df["building_id"].map(building_years),
        is_construced=imgs_df["date"]
        >= imgs_df["building_id"].map(building_years_as_dates),
    ).set_index(["building_id", "date"])

    return imgs_df


class ImageData(TypedDict):
    image: torch.Tensor
    building_id: str
    date: str
    is_construced: bool
    buffer_size: int
    filename: str


class ImageDataset(Dataset[ImageData]):
    """
    Assumes structure:

    {dataset_dir}/
        ├── images/
        │   ├── 0/
        │   |   ├── BUILDINGID/
        │   |   │   ├── BUILDINGID-date1.png
        │   |   │   ├── BUILDINGID-date2.png
        │   |   │   └── ...
        │   ├── 2/
        │   |   ├── BUILDINGID/
        │   |   │   ├── BUILDINGID-date1.png
        │   |   │   ├── BUILDINGID-date2.png
        │   |   │   └── ...
        |   └── 4/
        │       └── ...
        └── dataset.csv
    """

    def __init__(
        self,
        dataset_dir: Path = DEFAULT_DATASET_DIR,
        buffer_size: int = 0,
        transform: Transform = IMGNET_TRANSFORM,
    ):
        self.dataset_dir = dataset_dir
        self.buffer_size = buffer_size
        self.transform = transform
        self.metadata = get_image_metadata(
            self.dataset_dir / "dataset.csv",
            self.images_dir,
        )
        self._image_paths = get_image_paths(
            self.images_dir, buffer_size=buffer_size
        )

    @property
    def images_dir(self):
        return self.dataset_dir / "images"

    @cached_property
    def buffer_dir(self):
        return self.images_dir / str(self.buffer_size)

    def __len__(self):
        return len(self._image_paths)

    def __getitem__(self, idx: int) -> ImageData:
        img_path = self._image_paths[idx]
        img = Image.open(img_path).convert("RGB")
        img = self.transform(img)

        building_id = img_path.parent.name
        date = parse_date(img_path.name)
        filename = img_path.name

        metadata_row = self.metadata.loc[(building_id, date), :].iloc[0]

        return {
            "image": img,
            "building_id": building_id,
            "date": date,
            "is_construced": metadata_row["is_construced"],
            "buffer_size": self.buffer_size,
            "filename": filename,
        }
