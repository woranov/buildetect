import lightning as L
import pandas as pd
import torch
import torchmetrics
from lightning.pytorch.cli import LightningCLI

from buildetect.data import BuildingImageSequenceBatch, BuildingImageSequenceDataset
from buildetect.lightning.data.building_data import BuildingDataModule
from buildetect.lightning.models.image_sequence_classifier import (
    LightningImageSequenceClassifier,
)
from buildetect.preprocess import (
    DATE_VALID_MONTH_DAY_REPLACEMENT,
    BuildingMetadataTransformer,
    to_date,
)


class LightningImageSequenceClassifierWithCorrection(L.LightningModule):
    def __init__(
        self,
        classifier: LightningImageSequenceClassifier | None = None,
        classifier_checkpoint: str | None = None,
        image_window_add: int = 1,
    ):
        super().__init__()
        self.save_hyperparameters()

        if classifier_checkpoint is not None:
            self.classifier = LightningImageSequenceClassifier.load_from_checkpoint(
                classifier_checkpoint
            )
        elif classifier is None:
            self.classifier = LightningImageSequenceClassifier()
        else:
            self.classifier = classifier

        # self.threshold_logit = torch.nn.Parameter(torch.zeros(1), requires_grad=True)
        self.image_window_add = image_window_add

        context_dim = self.image_window_add * 2 + 1

        # Feature projection layer to map from 1024 features to 1 feature per context position
        self.feature_projection = torch.nn.Linear(1024, 1)

        self.year_delta_regressor = torch.nn.Sequential(
            torch.nn.Linear(context_dim, 128), torch.nn.ReLU(), torch.nn.Linear(128, 1)
        )

        self.loss = torch.nn.HuberLoss()
        self.train_rmse = torchmetrics.MeanSquaredError(squared=False)
        self.val_rmse = torchmetrics.MeanSquaredError(squared=False)

        self.transformer = BuildingMetadataTransformer()

    def on_train_start(self) -> None:
        super().on_train_start()
        dataloader = self.trainer.train_dataloader

        assert dataloader is not None
        assert isinstance(dataloader.dataset, BuildingImageSequenceDataset)

        self.transformer = dataloader.dataset.image_dataset.building_transformer
        print(self.transformer)

    def forward(self, batch: BuildingImageSequenceBatch) -> dict:
        logits = self.classifier.forward(
            img_batch=batch["image"],
            img_age_batch=batch["img_age_norm"],
            lengths=batch["lengths"],
        )
        preds = logits.sigmoid()

        # threshold = self.threshold_logit.sigmoid()
        threshold = 0.5

        # per-sequence classification
        classified_indices = []
        for i in range(len(batch["lengths"])):
            batch_preds = preds[i, : batch["lengths"][i]]
            indices = torch.where(batch_preds > threshold)[0]
            if len(indices) > 0:
                classified_indices.append(indices[0].item())
            else:
                classified_indices.append(0)

        classified_dates = [
            to_date(batch["date"][i][idx]) for i, idx in enumerate(classified_indices)
        ]

        true_dates = [
            pd.to_datetime(
                str(batch["construction_year"][i].item())
                + "-"
                + DATE_VALID_MONTH_DAY_REPLACEMENT
            )
            for i in range(len(batch["construction_year"]))
        ]

        assert self.transformer is not None

        target_offsets = torch.tensor(
            [
                self.transformer.scale_age((true_date - classified_date).days / 365.25)
                for classified_date, true_date in zip(classified_dates, true_dates)
            ]
        )

        # breakpoint()
        # add max needed left and right context padding
        padded_images = torch.cat(
            [
                torch.zeros(
                    batch["image"].shape[0],
                    self.image_window_add,
                    batch["image"].shape[2],
                    batch["image"].shape[3],
                    batch["image"].shape[4],
                    dtype=batch["image"].dtype,
                    device=batch["image"].device,
                ),
                batch["image"],
                torch.zeros(
                    batch["image"].shape[0],
                    self.image_window_add,
                    batch["image"].shape[2],
                    batch["image"].shape[3],
                    batch["image"].shape[4],
                    dtype=batch["image"].dtype,
                    device=batch["image"].device,
                ),
            ],
            dim=1,
        )

        padded_img_ages = torch.cat(
            [
                torch.full(
                    (batch["img_age_norm"].shape[0], self.image_window_add),
                    -1,
                    dtype=batch["img_age_norm"].dtype,
                    device=batch["img_age_norm"].device,
                ),
                batch["img_age_norm"],
                torch.full(
                    (batch["img_age_norm"].shape[0], self.image_window_add),
                    -1,
                    dtype=batch["img_age_norm"].dtype,
                    device=batch["img_age_norm"].device,
                ),
            ],
            dim=1,
        )

        context_images = []
        context_img_ages = []

        idx_shift = self.image_window_add
        for i, idx in enumerate(classified_indices):
            left_idx = idx_shift + idx - self.image_window_add
            right_idx = idx_shift + idx + self.image_window_add + 1
            context_images.append(padded_images[i, left_idx:right_idx])
            context_img_ages.append(padded_img_ages[i, left_idx:right_idx])

        context_images = torch.stack(context_images, dim=0)
        context_img_ages = torch.stack(context_img_ages, dim=0)

        imgs_features, _ = self.classifier.feature_model.forward(
            context_images,
            context_img_ages,
            lengths=torch.full(
                (context_images.shape[0],),
                self.image_window_add * 2 + 1,
                dtype=torch.long,
                device=context_images.device,
            ),
        )

        imgs_features_projected = self.feature_projection(
            imgs_features
        )  # [batch, context, 1]
        imgs_features_squeezed = imgs_features_projected.squeeze(-1)  # [batch, context]
        # breakpoint()
        predicted_year_deltas = self.year_delta_regressor(imgs_features_squeezed)

        predicted_year_deltas = predicted_year_deltas.squeeze(-1)

        return {
            "logits": logits,
            "preds": preds,
            "classified_indices": classified_indices,
            "target_offsets": target_offsets,
            "predicted_year_deltas": predicted_year_deltas,
        }

    def _shared_step(
        self, batch: BuildingImageSequenceBatch, batch_idx: int, stage: str
    ):
        outputs = self.forward(batch)
        logits = outputs["logits"]
        preds = outputs["preds"]
        classified_indices = outputs["classified_indices"]
        target_offsets = outputs["target_offsets"]
        predicted_year_deltas = outputs["predicted_year_deltas"]

        loss = self.loss(predicted_year_deltas, target_offsets)

        return loss, preds, target_offsets, predicted_year_deltas

    def training_step(
        self, batch: BuildingImageSequenceBatch, batch_idx: int
    ) -> torch.Tensor:
        loss, preds, target_offsets, predicted_year_deltas = self._shared_step(
            batch, batch_idx, "train"
        )

        assert self.transformer is not None
        # breakpoint()
        self.train_rmse.update(
            self.transformer.inverse_scale_age(predicted_year_deltas),
            self.transformer.inverse_scale_age(target_offsets),
        )

        self.log(
            "train_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch["image"].shape[0],
        )
        self.log(
            "train_rmse",
            self.train_rmse.compute(),
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch["image"].shape[0],
        )
        return loss

    def validation_step(
        self, batch: BuildingImageSequenceBatch, batch_idx: int
    ) -> torch.Tensor:
        loss, preds, target_offsets, predicted_year_deltas = self._shared_step(
            batch, batch_idx, "val"
        )

        assert self.transformer is not None
        self.val_rmse.update(
            self.transformer.inverse_scale_age(predicted_year_deltas),
            self.transformer.inverse_scale_age(target_offsets),
        )

        self.log(
            "val_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch["image"].shape[0],
        )

        self.log(
            "val_rmse",
            self.val_rmse,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch["image"].shape[0],
        )

        return loss

    def test_step(
        self, batch: BuildingImageSequenceBatch, batch_idx: int
    ) -> torch.Tensor:
        loss, preds, target_offsets, predicted_year_deltas = self._shared_step(
            batch, batch_idx, "test"
        )
        self.log(
            "test_loss",
            loss,
            on_step=True,
            on_epoch=True,
            batch_size=batch["image"].shape[0],
        )
        return loss

    def on_validation_epoch_end(self) -> None:
        self.val_rmse.reset()

    def on_train_epoch_end(self) -> None:
        self.train_rmse.reset()

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=1e-4, weight_decay=1e-5)
        return optimizer


def cli():
    return LightningCLI(
        LightningImageSequenceClassifierWithCorrection,
        BuildingDataModule,
        trainer_defaults={
            "max_epochs": 10,
            "log_every_n_steps": 5,
        },
        # subclass_mode_model=True,
        seed_everything_default=42,
        # run=False,
    )


if __name__ == "__main__":
    cli()
