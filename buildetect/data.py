import gc
import os
from collections.abc import Callable
from functools import cached_property, lru_cache
from pathlib import Path
from typing import TypeAlias, TypedDict, TypeVar, cast
from zipfile import ZipFile

import pandas as pd
import torch
from PIL import Image
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.transforms.functional import normalize

from buildetect import BASE_DIR
from buildetect.preprocess import (
    BuildingMetadataTransformer,
    add_polygon_mask_to_img,
    get_or_create_building_metadata,
    get_or_create_image_metadata,
)

DataT = TypeVar("DataT")

ImgTransformer: TypeAlias = Callable[[Image.Image], torch.Tensor]

DEFAULT_DATASET_DIR = BASE_DIR / Path("dataset")
DEFAULT_BUILDING_TRANSFORMER = BuildingMetadataTransformer()


class DynamicNormalize(T.Normalize):
    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        channels = tensor.shape[0]

        return normalize(
            tensor,
            mean=self.mean[:channels],
            std=self.std[:channels],
            inplace=self.inplace,
        )


RESNET_TRANSFORM: ImgTransformer = T.Compose(
    [
        T.Resize((224, 224)),
        T.ToTensor(),
        DynamicNormalize(
            mean=[0.485, 0.456, 0.406, 0.5], std=[0.229, 0.224, 0.225, 0.5]
        ),
    ]
)


def make_img_transformer(
    img_size: int = 224,
):
    return T.Compose(
        [
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            DynamicNormalize(
                mean=[0.485, 0.456, 0.406, 0.5], std=[0.229, 0.224, 0.225, 0.5]
            ),
        ]
    )


class BuildingImageData(TypedDict):
    image: torch.Tensor
    image_size: tuple[int, int]
    building_id: str
    date: str
    is_constructed: bool
    is_constructed_confidence: float
    img_age: float
    img_age_norm: float
    building_age: float
    building_age_norm: float
    construction_year: int
    construction_year_norm: float
    polygon: str
    buffer_size: int
    filename: str
    building_metadata: torch.Tensor


class BuildingImageSequenceBatch(TypedDict):
    image: torch.Tensor
    building_id: list[str]
    date: list[list[str]]
    buffer_size: list[int]
    filename: list[list[str]]
    is_constructed: torch.Tensor
    is_constructed_confidence: torch.Tensor
    img_age_norm: torch.Tensor
    building_age: torch.Tensor
    building_age_norm: torch.Tensor
    construction_year: torch.Tensor
    construction_year_norm: torch.Tensor
    polygon: list[str]
    building_metadata: torch.Tensor
    lengths: torch.Tensor


class BuildingImageDataset(Dataset[BuildingImageData]):
    """
    Assumes structure:

    ```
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
    ```
    """

    def __init__(
        self,
        image_metadata: pd.DataFrame,
        building_metadata: pd.DataFrame,
        dataset_dir: Path = DEFAULT_DATASET_DIR,
        img_transformer: ImgTransformer | None = None,
        img_resize: int = 64,
        building_transformer: BuildingMetadataTransformer = DEFAULT_BUILDING_TRANSFORMER,
        add_polygon_mask: bool = True,
        buffer_size: int = 4,
        load_imgs_via_zip: bool = False,
    ):
        self.dataset_dir = dataset_dir
        self.img_size = img_resize
        self.img_transformer: ImgTransformer = img_transformer or make_img_transformer(img_resize)
        self.building_transformer = building_transformer
        self.image_metadata = image_metadata
        self.building_metadata = building_metadata
        self.buffer_size = buffer_size
        self.add_polygon_mask = add_polygon_mask

        try:
            check_is_fitted(self.building_transformer)
        except NotFittedError:
            self.building_transformer.fit(self.building_metadata)

        # filter images to those with corresponding building metadata
        self.image_metadata = self.image_metadata.loc[
            self.image_metadata.index.get_level_values("building_id").isin(
                self.building_metadata.index
            )
        ]

        self.load_imgs_via_zip = load_imgs_via_zip

    @classmethod
    def load(
        cls,
        dataset_dir: Path = DEFAULT_DATASET_DIR,
        image_metadata_path: Path | None = None,
        building_metadata_path: Path | None = None,
        img_transformer: ImgTransformer = RESNET_TRANSFORM,
        building_transformer: BuildingMetadataTransformer = DEFAULT_BUILDING_TRANSFORMER,
        buffer_size: int = 4,
        add_polygon_mask: bool = True,
        load_imgs_via_zip: bool = False,
    ):
        return cls(
            dataset_dir=dataset_dir,
            image_metadata=get_or_create_image_metadata(
                dataset_dir=dataset_dir, path=image_metadata_path
            ),
            building_metadata=get_or_create_building_metadata(
                dataset_dir=dataset_dir, path=building_metadata_path
            ),
            img_transformer=img_transformer,
            building_transformer=building_transformer,
            buffer_size=buffer_size,
            add_polygon_mask=add_polygon_mask,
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
            + self.image_metadata.index.get_level_values("building_id").astype(str)
            + os.path.sep
            + self.image_metadata["filename"]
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
            entry = self.image_metadata.iloc[idx]
            assert entry.name and isinstance(entry.name, tuple)
            building_id, _ = entry.name
            zf = self.get_building_img_zip(building_id)
            with zf.open(entry["filename"]) as img_file:
                return Image.open(img_file).convert("RGB")

    def __len__(self):
        return len(self.image_metadata)

    def __getitem__(self, idx: int) -> BuildingImageData:
        metadata_row = self.image_metadata.iloc[idx]
        assert isinstance(metadata_row, pd.Series)

        img = self.get_image(idx)
        img_size = img.size

        if self.add_polygon_mask:
            img = add_polygon_mask_to_img(img, metadata_row["polygon"])

        img = self.img_transformer(img)

        assert metadata_row.name and isinstance(metadata_row.name, tuple)
        building_id, date = cast(tuple[str, str], metadata_row.name)
        filename = metadata_row["filename"]

        # TODO: this part should be cached as it doesn't change per image
        building_metadata_row = cast(pd.Series, self.building_metadata.loc[building_id])
        # transformer expects a dataframe, not a single row
        building_metadata = building_metadata_row.to_frame().T
        building_metadata_tensor = torch.tensor(
            self.building_transformer.transform(building_metadata),
            dtype=torch.float32,
        )

        construction_year_date = pd.to_datetime(
            f"{int(metadata_row['construction_year'])}-01-01"
        )
        img_date = pd.to_datetime(metadata_row["date_valid"])

        if metadata_row["is_constructed"]:
            building_age = (img_date - construction_year_date).days / 365.25
        else:
            building_age = 0

        building_age_norm = (
            self.building_transformer.scale_age(building_age)
            if building_age > 0
            else 0.0
        )

        img_age = (
            img_date.year + (img_date - img_date.replace(day=1, month=1)).days / 365.25
        )
        img_age_norm = self.building_transformer.scale_year(img_age)

        construction_year_norm = (
            self.building_transformer.scale_year(metadata_row["construction_year"])
            if metadata_row["construction_year"]
            > self.building_transformer.norm_year_min
            else 0.0
        )

        return {
            "image": img,
            "image_size": img_size,
            "building_id": building_id,
            "date": str(date),
            "is_constructed": metadata_row["is_constructed"],
            "is_constructed_confidence": metadata_row["is_constructed_confidence"],
            "img_age": img_age,
            "img_age_norm": img_age_norm,
            "building_age": building_age,
            "building_age_norm": building_age_norm,
            "construction_year": metadata_row["construction_year"],
            "construction_year_norm": construction_year_norm,
            "polygon": metadata_row["polygon"],
            "buffer_size": self.buffer_size,
            "filename": filename,
            "building_metadata": building_metadata_tensor,
        }

    def __del__(self):
        self.close()

    def close(self):
        if hasattr(self, "load_imgs_via_zip") and self.load_imgs_via_zip:
            self.get_building_img_zip.cache_clear()
            gc.collect()


class BuildingImageSequenceDataset(Dataset[list[BuildingImageData]]):
    image_dataset: BuildingImageDataset
    image_metadata: pd.DataFrame

    def __init__(
        self,
        image_dataset: BuildingImageDataset | None = None,
        image_metadata: pd.DataFrame | None = None,
    ):
        if image_dataset is None:
            image_dataset = BuildingImageDataset.load()
            image_metadata = image_dataset.image_metadata

        if image_metadata is None:
            raise ValueError("missing metadata")

        self.image_dataset = image_dataset
        self.image_metadata = image_metadata

        self._building_ids = (
            self.image_metadata.index.get_level_values("building_id").unique().tolist()
        )

    @classmethod
    def from_image_dataset(cls, dataset: BuildingImageDataset):
        return cls(image_dataset=dataset, image_metadata=dataset.image_metadata)

    def get_building_data(self, building_id: str) -> list[BuildingImageData]:
        idx = self._building_ids.index(building_id)

        return self[idx]

    def __len__(self) -> int:
        return len(self._building_ids)

    def __getitem__(self, idx: int) -> list[BuildingImageData]:
        building_id = self._building_ids[idx]
        building_data = self.image_metadata.xs(building_id, level="building_id")

        series_data = []
        for date_idx, _ in building_data.iterrows():
            dataset_idx = self.image_metadata.index.get_loc((building_id, date_idx))
            assert isinstance(dataset_idx, int)
            image_data = self.image_dataset[dataset_idx]
            series_data.append(image_data)

        return series_data

    def __del__(self):
        self.close()

    def close(self):
        if isinstance(self.image_dataset, BuildingImageDataset):
            self.image_dataset.close()


def make_dataloader(
    dataset: Dataset[DataT],
    batch_size: int = 16,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool | None = None,
    random_state: int | None = None,
) -> DataLoader[DataT]:
    pin_memory = pin_memory if pin_memory is not None else torch.cuda.is_available()

    generator = (
        torch.Generator().manual_seed(random_state)
        if random_state is not None
        else None
    )

    return DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
        collate_fn=collate_building_series,
    )


def collate_building_series(
    batch: list[list[BuildingImageData]],
) -> BuildingImageSequenceBatch:
    images_batch = []
    building_ids_batch = []
    dates_batch = []
    is_constructed_batch = []
    is_constructed_confidence_batch = []
    img_age_norm_batch = []
    building_age_batch = []
    building_age_norm_batch = []
    construction_year_batch = []
    construction_year_norm_batch = []
    polygon_batch = []
    buffer_sizes_batch = []
    filenames_batch = []
    building_metadata_batch = []
    lengths_batch = []

    for series_data in batch:
        building_ids_batch.append(series_data[0]["building_id"])
        buffer_sizes_batch.append(series_data[0]["buffer_size"])
        building_age_batch.append(series_data[0]["building_age"])
        building_age_norm_batch.append(series_data[0]["building_age_norm"])
        construction_year_batch.append(series_data[0]["construction_year"])
        construction_year_norm_batch.append(series_data[0]["construction_year_norm"])
        polygon_batch.append(series_data[0]["polygon"])
        building_metadata_batch.append(series_data[0]["building_metadata"].squeeze())
        lengths_batch.append(len(series_data))

        current_series_images = []
        current_series_dates = []
        current_series_is_constructed = []
        current_series_is_constructed_confidence = []
        current_series_img_age_norm = []
        current_series_filenames = []

        for item in series_data:
            current_series_images.append(item["image"])
            current_series_dates.append(item["date"])
            current_series_is_constructed.append(item["is_constructed"])
            current_series_is_constructed_confidence.append(
                item["is_constructed_confidence"]
            )
            current_series_img_age_norm.append(item["img_age_norm"])
            current_series_filenames.append(item["filename"])

        images_batch.append(torch.stack(current_series_images))
        dates_batch.append(current_series_dates)
        is_constructed_batch.append(
            torch.tensor(current_series_is_constructed, dtype=torch.bool)
        )
        is_constructed_confidence_batch.append(
            torch.tensor(current_series_is_constructed_confidence, dtype=torch.float32)
        )
        img_age_norm_batch.append(
            torch.tensor(current_series_img_age_norm, dtype=torch.float32)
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

    padded_is_constructed_confidence = pad_sequence(
        is_constructed_confidence_batch,
        batch_first=True,
        padding_value=0.0,
    )

    padded_img_age_norm = pad_sequence(
        img_age_norm_batch,
        batch_first=True,
        padding_value=0.0,
    )

    return {
        # only tensors need to be padded
        "image": padded_images,  # (batch_size, max_series_len, C, H, W)
        "is_constructed": padded_is_constructed,  # (batch_size, max_series_len)
        "is_constructed_confidence": padded_is_constructed_confidence,
        "img_age_norm": padded_img_age_norm,  # (batch_size, max_series_len)
        "date": dates_batch,
        "building_id": building_ids_batch,
        "building_age": torch.tensor(building_age_batch, dtype=torch.float32),
        "building_age_norm": torch.tensor(building_age_norm_batch, dtype=torch.float32),
        "construction_year": torch.tensor(construction_year_batch, dtype=torch.int32),
        "construction_year_norm": torch.tensor(
            construction_year_norm_batch, dtype=torch.float32
        ),
        "polygon": polygon_batch,
        "buffer_size": buffer_sizes_batch,
        "filename": filenames_batch,
        "building_metadata": torch.stack(building_metadata_batch),
        "lengths": torch.tensor(lengths_batch, dtype=torch.long),  # (batch_size)
    }
