from os import PathLike
from pathlib import Path

import lightning as L
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from buildetect.data import (
    DEFAULT_DATASET_DIR,
    RESNET_TRANSFORM,
    BuildingImageData,
    BuildingImageDataset,
    BuildingImageSequenceDataset,
    make_dataloader,
)
from buildetect.preprocess import (
    BuildingMetadataTransformer,
    get_or_create_building_metadata,
    get_or_create_image_metadata,
)


class BuildingDataModule(L.LightningDataModule):
    def __init__(
        self,
        dataset_dir: str = str(DEFAULT_DATASET_DIR),
        building_metadata_path: str | None = None,
        image_metadata_path: str | None = None,
        building_ids_path: str | None = None,
        buffer_size: int = 4,
        add_polygon_mask: bool = True,
        batch_size: int = 16,
        num_workers: int = 4,
        load_imgs_via_zip: bool = False,
        test_size: float = 0.2,
        random_state: int | None = None,
    ):
        super().__init__()
        self.dataset_dir = Path(dataset_dir)
        self.building_metadata_path = (
            Path(building_metadata_path) if building_metadata_path else None
        )
        self.image_metadata_path = (
            Path(image_metadata_path) if image_metadata_path else None
        )
        self.building_ids_path = (
            Path(building_ids_path) if building_ids_path else None
        )
        self.buffer_size = buffer_size
        self.add_polygon_mask = add_polygon_mask
        self.image_transformer = RESNET_TRANSFORM
        self.building_transformer = BuildingMetadataTransformer()
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.load_imgs_via_zip = load_imgs_via_zip
        self.test_size = test_size
        self.random_state = random_state

    def prepare_data(self):
        pass

    def setup(self, stage: str | None = None):
        building_df = get_or_create_building_metadata(
            self.dataset_dir, path=self.building_metadata_path
        )
        if self.building_ids_path:
            building_ids = Path(self.building_ids_path).read_text().splitlines()
            building_df = building_df.loc[building_ids]
            print(f"filtered building_df: {len(building_df)=}")

        image_df = get_or_create_image_metadata(
            self.dataset_dir, path=self.image_metadata_path
        )

        building_train_df, building_test_df = train_test_split(
            building_df, test_size=self.test_size, random_state=self.random_state
        )
        building_test_df, building_val_df = train_test_split(
            building_test_df, test_size=0.5, random_state=self.random_state
        )

        self.building_transformer.fit(building_train_df)

        def make_dataset(meta_df):
            img_ds = BuildingImageDataset(
                image_metadata=image_df,
                building_metadata=meta_df,
                img_transformer=self.image_transformer,
                building_transformer=self.building_transformer,
                buffer_size=self.buffer_size,
                add_polygon_mask=self.add_polygon_mask,
                load_imgs_via_zip=self.load_imgs_via_zip,
            )
            return BuildingImageSequenceDataset.from_image_dataset(img_ds)

        self.train_dataset = make_dataset(building_train_df)
        self.val_dataset = make_dataset(building_val_df)
        self.test_dataset = make_dataset(building_test_df)

    def train_dataloader(self) -> DataLoader[list[BuildingImageData]]:
        return make_dataloader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            random_state=self.random_state,
        )

    def val_dataloader(self) -> DataLoader[list[BuildingImageData]]:
        return make_dataloader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            random_state=self.random_state,
        )

    def test_dataloader(self) -> DataLoader[list[BuildingImageData]]:
        return make_dataloader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            random_state=self.random_state,
        )

    def predict_dataloader(self) -> DataLoader[list[BuildingImageData]]:
        return make_dataloader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            random_state=self.random_state,
        )
