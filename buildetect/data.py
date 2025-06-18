import gc
import os
from collections.abc import Callable
from functools import cached_property, lru_cache
from pathlib import Path
from typing import TypeAlias, TypedDict, TypeVar
from zipfile import ZipFile

import pandas as pd
import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from buildetect import BASE_DIR
from buildetect.preprocess import (
    get_or_create_building_metadata,
    get_or_create_image_metadata,
)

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
    polygon: str
    buffer_size: int
    filename: str


class ImageSequenceBatch(TypedDict):
    image: torch.Tensor
    building_id: list[str]
    date: list[list[str]]
    is_constructed: torch.Tensor
    polygon: list[str]
    buffer_size: list[int]
    filename: list[list[str]]
    lengths: torch.Tensor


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
        img_metadata: pd.DataFrame | None = None,
        building_metadata: pd.DataFrame | None = None,
        load_imgs_via_zip: bool = False,
    ):
        self.dataset_dir = dataset_dir
        self.buffer_size = buffer_size
        self.transform = transform
        self.img_metadata = (
            img_metadata
            if img_metadata is not None
            else get_or_create_image_metadata(dataset_dir=self.dataset_dir)
        )
        self.building_metadata = (
            building_metadata
            if building_metadata is not None
            else get_or_create_building_metadata(dataset_dir=self.dataset_dir)
        )

        self.img_metadata = self.img_metadata.loc[
            self.img_metadata.index.get_level_values("building_id").isin(
                self.building_metadata.index
            )
        ]

        self.load_imgs_via_zip = load_imgs_via_zip

    @classmethod
    def load(
        cls,
        dataset_dir: Path = DEFAULT_DATASET_DIR,
        img_metadata_path: Path | None = None,
        building_metadata_path: Path | None = None,
        buffer_size: int = 4,
        transform: Transform = RESNET_TRANSFORM,
        load_imgs_via_zip: bool = False,
    ):
        return cls(
            dataset_dir=dataset_dir,
            buffer_size=buffer_size,
            transform=transform,
            img_metadata=get_or_create_image_metadata(
                dataset_dir=dataset_dir, path=img_metadata_path
            ),
            building_metadata=get_or_create_building_metadata(
                dataset_dir=dataset_dir, path=building_metadata_path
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
            + self.img_metadata.index.get_level_values("building_id").astype(str)
            + os.path.sep
            + self.img_metadata["filename"]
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
            entry = self.img_metadata.iloc[idx]
            assert entry.name and isinstance(entry.name, tuple)
            building_id, _ = entry.name
            zf = self.get_building_img_zip(building_id)
            with zf.open(entry["filename"]) as img_file:
                return Image.open(img_file).convert("RGB")

    def __len__(self):
        return len(self.img_metadata)

    def __getitem__(self, idx: int) -> ImageData:
        entry = self.img_metadata.iloc[idx]
        img = self.get_image(idx)
        img = self.transform(img)

        assert entry.name and isinstance(entry.name, tuple)
        building_id, date = entry.name
        filename = entry["filename"]

        metadata_row = self.img_metadata.loc[(building_id, date), :]
        assert isinstance(metadata_row, pd.Series)

        return {
            "image": img,
            "building_id": building_id,
            "date": str(date),
            "is_constructed": metadata_row["is_constructed"],
            "polygon": metadata_row["polygon"],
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
            metadata = image_dataset.img_metadata

        if metadata is None:
            raise ValueError("missing metadata")

        self.image_dataset = image_dataset
        self.metadata = metadata

        self._building_ids = (
            self.metadata.index.get_level_values("building_id").unique().tolist()
        )

    @classmethod
    def from_image_dataset(cls, dataset: ImageDataset):
        return cls(image_dataset=dataset, metadata=dataset.img_metadata)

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
    polygon_batch = []
    buffer_sizes_batch = []
    filenames_batch = []
    lengths_batch = []

    for series_data in batch:
        building_ids_batch.append(series_data[0]["building_id"])
        buffer_sizes_batch.append(series_data[0]["buffer_size"])
        polygon_batch.append(series_data[0]["polygon"])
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
        "polygon": polygon_batch,
        "buffer_size": buffer_sizes_batch,
        "filename": filenames_batch,
        "lengths": torch.tensor(lengths_batch, dtype=torch.long),  # (batch_size)
    }
