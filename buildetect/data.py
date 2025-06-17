import gc
import os
from collections.abc import Callable
from functools import cache, cached_property, lru_cache
from pathlib import Path
from typing import Literal, TypeAlias, TypedDict, TypeVar
from zipfile import ZipFile

import pandas as pd
import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from buildetect import BASE_DIR

DataT = TypeVar("DataT")

Transform: TypeAlias = Callable[[Image.Image], torch.Tensor]

DEFAULT_DATASET_DIR = BASE_DIR / Path("dataset")
RESNET_TRANSFORM: Transform = T.Compose(
    [
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


class ImageData(TypedDict):
    image: torch.Tensor
    building_id: str
    date: str
    is_constructed: bool
    buffer_size: int
    filename: str


class ImageSequenceBatch(TypedDict):
    image: torch.Tensor
    building_id: list[str]
    date: list[list[str]]
    is_constructed: torch.Tensor
    buffer_size: list[int]
    filename: list[list[str]]
    lengths: torch.Tensor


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
) -> pd.DataFrame:
    path = path or dataset_dir / "image_metadata.parquet"

    if path.exists():
        print(f"loading image metadata from {path}")
        return load_image_metadata(path)
    else:
        print("creating metadata")
        metadata = _get_image_metadata(
            building_data_path=dataset_dir / "dataset.csv",
            images_dir=dataset_dir / "images",
        )
        save_image_metadata(metadata, path)
        print(f"saved image metadata to {path}")

        return metadata


def save_image_metadata(
    df: pd.DataFrame,
    path: Path = DEFAULT_DATASET_DIR / "image_metadata.parquet",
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


class ImageDataset(Dataset[ImageData]):
    """
    Assumes structure:

    {dataset_dir}/
        ├── images/
        │   ├── 0/
        │   │   ├── BUILDINGID.zip
        │   │   ├── BUILDINGID/
        │   │   │   ├── BUILDINGID-date1.png
        │   │   │   ├── BUILDINGID-date2.png
        │   │   │   └── ...
        │   ├── 2/
        │   │   ├── BUILDINGID.zip
        │   │   ├── BUILDINGID/
        │   │   │   ├── BUILDINGID-date1.png
        │   │   │   ├── BUILDINGID-date2.png
        │   │   │   └── ...
        │   └── 4/
        │       └── ...
        └── dataset.csv
    """

    def __init__(
        self,
        dataset_dir: Path = DEFAULT_DATASET_DIR,
        buffer_size: int = 4,
        transform: Transform = RESNET_TRANSFORM,
        metadata: pd.DataFrame | None = None,
        load_imgs_via_zip: bool = False,
    ):
        self.dataset_dir = dataset_dir
        self.buffer_size = buffer_size
        self.transform = transform
        self.metadata = (
            metadata
            if metadata is not None
            else get_or_create_image_metadata(dataset_dir=self.dataset_dir)
        )
        self.load_imgs_via_zip = load_imgs_via_zip

    @classmethod
    def load(
        cls,
        dataset_dir: Path = DEFAULT_DATASET_DIR,
        metadata_path: Path | None = None,
        buffer_size: int = 4,
        transform: Transform = RESNET_TRANSFORM,
        load_imgs_via_zip: bool = False,
    ):
        return cls(
            dataset_dir=dataset_dir,
            buffer_size=buffer_size,
            transform=transform,
            metadata=get_or_create_image_metadata(
                dataset_dir=dataset_dir, path=metadata_path
            ),
            load_imgs_via_zip=load_imgs_via_zip,
        )

    @cached_property
    def images_dir(self):
        return self.dataset_dir / "images"

    @cached_property
    def buffer_dir(self):
        return self.images_dir / str(self.buffer_size)

    @cached_property
    def image_paths(self) -> list[Path]:
        paths = (
            str(self.buffer_dir)
            + os.path.sep
            + self.metadata.index.get_level_values("building_id").astype(str)
            + os.path.sep
            + self.metadata["filename"]
        )

        return paths.map(Path).tolist()

    @lru_cache(maxsize=16)
    def get_building_img_zip(self, building_id: str) -> ZipFile:
        zip_path = self.buffer_dir / f"{building_id}.zip"

        return ZipFile(zip_path, "r")

    def get_image(self, idx: int) -> Image.Image:
        if not self.load_imgs_via_zip:
            img_path = self.image_paths[idx]
            img = Image.open(img_path).convert("RGB")
            return img
        else:
            entry = self.metadata.iloc[idx]
            assert entry.name and isinstance(entry.name, tuple)
            building_id, _ = entry.name
            zf = self.get_building_img_zip(building_id)
            with zf.open(entry["filename"]) as img_file:
                return Image.open(img_file).convert("RGB")

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx: int) -> ImageData:
        entry = self.metadata.iloc[idx]
        img = self.get_image(idx)
        img = self.transform(img)

        assert entry.name and isinstance(entry.name, tuple)
        building_id, date = entry.name
        filename = entry["filename"]

        metadata_row = self.metadata.loc[(building_id, date), :]
        assert isinstance(metadata_row, pd.Series)

        return {
            "image": img,
            "building_id": building_id,
            "date": str(date),
            "is_constructed": metadata_row["is_constructed"],
            "buffer_size": self.buffer_size,
            "filename": filename,
        }

    def __del__(self):
        self.close()

    def close(self):
        if self.load_imgs_via_zip:
            self.get_building_img_zip.cache_clear()
            gc.collect()


class ImageSequenceDataset(Dataset[list[ImageData]]):
    image_dataset: Dataset[ImageData]
    metadata: pd.DataFrame

    def __init__(
        self,
        image_dataset: Dataset[ImageData] | None = None,
        metadata: pd.DataFrame | None = None,
    ):
        if image_dataset is None:
            image_dataset = ImageDataset()
            metadata = image_dataset.metadata

        if metadata is None:
            raise ValueError("missing metadata")

        self.image_dataset = image_dataset
        self.metadata = metadata

        self._building_ids = (
            self.metadata.index.get_level_values("building_id").unique().tolist()
        )

    @classmethod
    def from_image_dataset(cls, dataset: ImageDataset):
        return cls(image_dataset=dataset, metadata=dataset.metadata)

    def __len__(self) -> int:
        return len(self._building_ids)

    def __getitem__(self, idx: int) -> list[ImageData]:
        building_id = self._building_ids[idx]
        building_data = self.metadata.xs(building_id, level="building_id")

        series_data = []
        for date_idx, _ in building_data.iterrows():
            dataset_idx = self.metadata.index.get_loc((building_id, date_idx))
            image_data = self.image_dataset[dataset_idx]
            series_data.append(image_data)

        return series_data

    def __del__(self):
        self.close()

    def close(self):
        if isinstance(self.image_dataset, ImageDataset):
            self.image_dataset.close()


def make_dataloader(
    dataset: Dataset[DataT],
    batch_size: int = 1,
    shuffle: bool = True,
    num_workers: int = 2,
    pin_memory: bool | None = None,
) -> DataLoader[DataT]:
    pin_memory = pin_memory if pin_memory is not None else torch.cuda.is_available()

    return DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_building_series,
    )


def collate_building_series(batch: list[list[ImageData]]) -> ImageSequenceBatch:
    images_batch = []
    building_ids_batch = []
    dates_batch = []
    is_constructed_batch = []
    buffer_sizes_batch = []
    filenames_batch = []
    lengths_batch = []

    for series_data in batch:
        building_ids_batch.append(series_data[0]["building_id"])
        buffer_sizes_batch.append(series_data[0]["buffer_size"])
        lengths_batch.append(len(series_data))

        current_series_images = []
        current_series_dates = []
        current_series_is_constructed = []
        current_series_filenames = []

        for item in series_data:
            current_series_images.append(item["image"])
            current_series_dates.append(item["date"])
            current_series_is_constructed.append(item["is_constructed"])
            current_series_filenames.append(item["filename"])

        images_batch.append(torch.stack(current_series_images))
        dates_batch.append(current_series_dates)
        is_constructed_batch.append(
            torch.tensor(current_series_is_constructed, dtype=torch.bool)
        )
        filenames_batch.append(current_series_filenames)

    padded_images = pad_sequence(
        images_batch,
        batch_first=True,
        padding_value=0.0,
    )

    padded_is_constructed = pad_sequence(
        is_constructed_batch,
        batch_first=True,
        padding_value=False,
    )

    return {
        "image": padded_images,  # (batch_size, max_series_len, C, H, W)
        "building_id": building_ids_batch,
        "date": dates_batch,
        "is_constructed": padded_is_constructed,  # (batch_size, max_series_len)
        "buffer_size": buffer_sizes_batch,
        "filename": filenames_batch,
        "lengths": torch.tensor(lengths_batch, dtype=torch.long),  # (batch_size)
    }
