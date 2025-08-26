import logging
from pathlib import Path

import lightning as L
import pandas as pd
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
    DATE_VALID_MONTH_DAY_REPLACEMENT,
    BuildingMetadataTransformer,
    get_or_create_building_metadata,
    get_or_create_image_metadata,
)

logger = logging.getLogger(__name__)


class BuildingDataModule(L.LightningDataModule):
    def __init__(
        self,
        dataset_dir: str = str(DEFAULT_DATASET_DIR),
        image_size: int = 224,
        recreate_metadata: bool = False,
        date_fix: str = DATE_VALID_MONTH_DAY_REPLACEMENT,
        building_metadata_path: str | None = None,
        image_metadata_path: str | None = None,
        building_ids_path: str | None = None,
        validated_annotations_path: str | None = None,
        use_only_validated_annotations: bool = False,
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
        self.image_size = image_size
        self.building_metadata_path = (
            Path(building_metadata_path) if building_metadata_path else None
        )
        self.image_metadata_path = (
            Path(image_metadata_path) if image_metadata_path else None
        )
        self.recreate_metadata = recreate_metadata
        self.date_fix = date_fix
        self.building_ids_path = Path(building_ids_path) if building_ids_path else None
        self.validated_annotations_path = (
            Path(validated_annotations_path) if validated_annotations_path else None
        )
        self.use_only_validated_annotations = use_only_validated_annotations
        self.buffer_size = buffer_size
        self.add_polygon_mask = add_polygon_mask
        self.image_transformer = None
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

        validated_df = None
        filter_building_ids: list[str] | None = None

        if self.validated_annotations_path:
            validated_df = pd.read_csv(self.validated_annotations_path)
            if self.use_only_validated_annotations:
                filter_building_ids = validated_df["building_id"].unique().tolist()

        if self.building_ids_path:
            if self.validated_annotations_path and self.use_only_validated_annotations:
                logger.warning(
                    "both `building_ids_path` and `validated_annotations_path` are set."
                )

            filter_building_ids = Path(self.building_ids_path).read_text().splitlines()

        if filter_building_ids:
            building_df = building_df.loc[filter_building_ids]
            print(f"filtered building_df: {len(building_df)=}")

        image_df = get_or_create_image_metadata(
            self.dataset_dir,
            path=self.image_metadata_path,
            date_fix=self.date_fix,
            force=self.recreate_metadata,
        )
        if validated_df is not None:
            validated_year_by_bid = validated_df.set_index("building_id")[
                "first_construction_date"
            ]
            # update with validated years
            updateable_images = image_df.index.get_level_values("building_id").isin(
                validated_year_by_bid.index
            )
            image_df.loc[updateable_images, "is_constructed"] = image_df.loc[
                updateable_images
            ].index.get_level_values("date") >= image_df.loc[
                updateable_images
            ].index.get_level_values("building_id").map(validated_year_by_bid)
            image_df.loc[updateable_images, "is_constructed_confidence"] = (
                image_df.loc[updateable_images].index.get_level_values("date")
                >= image_df.loc[updateable_images]
                .index.get_level_values("building_id")
                .map(validated_year_by_bid)
            ).astype(float)

            updateable_buildings = building_df.index.isin(validated_year_by_bid.index)

            def update_construction_year(bid):
                validated_year = int(validated_year_by_bid[bid].split("-")[0])
                original_year = building_df.loc[bid, "construction_year"]
                first_image_year = int(
                    image_df.xs(bid, level="building_id").index.min().split("-")[0]
                )

                if validated_year > original_year:  # pyright: ignore[reportOperatorIssue]
                    return max(validated_year, first_image_year)
                else:
                    return original_year

            building_df.loc[updateable_buildings, "construction_year"] = (
                building_df.loc[updateable_buildings]
                .index.map(update_construction_year)
                .values
            )

        building_train_df, building_test_df = train_test_split(
            building_df, test_size=self.test_size, random_state=self.random_state
        )
        # building_test_df, building_val_df = train_test_split(
        #     building_test_df, test_size=0.5, random_state=self.random_state
        # )

        self.building_transformer.fit(building_train_df)

        def make_dataset(meta_df):
            img_ds = BuildingImageDataset(
                dataset_dir=self.dataset_dir,
                image_metadata=image_df,
                building_metadata=meta_df,
                img_resize=self.image_size,
                building_transformer=self.building_transformer,
                buffer_size=self.buffer_size,
                add_polygon_mask=self.add_polygon_mask,
                load_imgs_via_zip=self.load_imgs_via_zip,
            )
            return BuildingImageSequenceDataset.from_image_dataset(img_ds)

        self.train_dataset = make_dataset(building_train_df)
        # we're not doing hyperparameter tuning or early stopping, so no test/validation split
        # use the full set for validation
        self.val_dataset = make_dataset(building_test_df)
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
