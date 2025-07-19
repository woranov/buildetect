import logging

import lightning as L
import pandas as pd
import torch
from lightning.pytorch.cli import LightningCLI
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from buildetect.data import BuildingImageSequenceBatch, BuildingImageSequenceDataset
from buildetect.evaluation.classification_metrics import BuildingEvaluationMetrics
from buildetect.lightning.data.building_data import BuildingDataModule
from buildetect.models.image_feature_extractor import ImageFeatureExtractor

logger = logging.getLogger(__name__)


def get_loss_pos_weight(metadata: pd.DataFrame) -> torch.Tensor:
    def calc_neg_to_pos(series):
        n_neg = (series == 0).sum()
        n_pos = (series == 1).sum()
        return n_neg / max(n_pos, 1)

    building_ratios = metadata.groupby(level="building_id")["is_constructed"].apply(
        calc_neg_to_pos
    )
    avg_ratio = building_ratios.mean()

    logger.info(f"bce-loss positive label weight: {avg_ratio:.4f}")
    return torch.tensor(avg_ratio)


class LightningImageSequenceClassifier(L.LightningModule):
    def __init__(
        self,
        feature_model: ImageFeatureExtractor | None = None,
        lr: float = 1e-4,
        weight_decay: float = 1e-5,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.lr = lr
        self.weight_decay = weight_decay

        self.feature_model = (
            ImageFeatureExtractor() if feature_model is None else feature_model
        )

        self.classifier = nn.Sequential(
            nn.Dropout(self.feature_model.config["dropout"]),
            nn.Linear(self.feature_model.lstm_output_dim, 1),
        )

        self.loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(1.0))
        self.update_metrics_every = 10

        self._init_metrics()

    def _init_metrics(self):
        self.train_metrics = BuildingEvaluationMetrics(include_standard_metrics=True)
        self.val_metrics = BuildingEvaluationMetrics(include_standard_metrics=True)
        self.test_metrics = BuildingEvaluationMetrics(include_standard_metrics=True)

    def on_train_start(self) -> None:
        dataloader = self.trainer.train_dataloader

        assert dataloader is not None
        assert isinstance(dataloader.dataset, BuildingImageSequenceDataset)

        loss_pos_weight = get_loss_pos_weight(dataloader.dataset.image_metadata)
        self.loss.pos_weight = loss_pos_weight

    def forward(
        self,
        img_batch: torch.Tensor,
        img_age_batch: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        lstm_out, _ = self.feature_model(img_batch, img_age_batch, lengths)
        logits = self.classifier(lstm_out)
        return logits

    def _shared_step(
        self, batch: BuildingImageSequenceBatch, batch_idx: int, stage: str
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        images = batch["image"]
        img_ages = batch["img_age_norm"]
        targets = batch["is_constructed"].float()
        lengths = batch["lengths"]

        outputs = self.forward(images, img_ages, lengths)
        outputs = outputs.squeeze(-1)  # [batch_size, seq_len]

        lengths_cpu = lengths.cpu()

        packed_outputs = pack_padded_sequence(
            outputs, lengths_cpu, batch_first=True, enforce_sorted=False
        )

        packed_targets = pack_padded_sequence(
            targets, lengths_cpu, batch_first=True, enforce_sorted=False
        )

        masked_outputs = packed_outputs.data
        masked_targets = packed_targets.data

        loss = self.loss(masked_outputs, masked_targets)

        output_probs = torch.sigmoid(masked_outputs)

        if stage == "train":
            if batch_idx % self.update_metrics_every == 0:
                self.train_metrics.update(batch, output_probs)
        elif stage == "val":
            self.val_metrics.update(batch, output_probs)
        elif stage == "test":
            self.test_metrics.update(batch, output_probs)

        preds = (torch.sigmoid(masked_outputs) > 0.5).int()
        targets_int = masked_targets.int()

        return loss, preds, targets_int

    def training_step(
        self, batch: BuildingImageSequenceBatch, batch_idx: int
    ) -> torch.Tensor:
        loss, preds, targets = self._shared_step(batch, batch_idx, "train")
        self.log(
            "train_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch["image"].shape[0],
        )
        return loss

    def validation_step(
        self, batch: BuildingImageSequenceBatch, batch_idx: int
    ) -> torch.Tensor:
        loss, preds, targets = self._shared_step(batch, batch_idx, "val")
        self.log(
            "val_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch["image"].shape[0],
        )
        return loss

    def test_step(
        self, batch: BuildingImageSequenceBatch, batch_idx: int
    ) -> torch.Tensor:
        loss, preds, targets = self._shared_step(batch, batch_idx, "test")
        self.log(
            "test_loss",
            loss,
            on_step=False,
            on_epoch=True,
            batch_size=batch["image"].shape[0],
        )
        return loss

    def on_train_epoch_end(self) -> None:
        metrics = self.train_metrics.compute()

        for name, value in metrics.items():
            self.log(f"train_{name}", value, on_epoch=True)

        self.train_metrics.reset()

    def on_validation_epoch_end(self) -> None:
        metrics = self.val_metrics.compute()

        for name, value in metrics.items():
            prog_bar = name in ["binary_f1score", "first_construction_index_accuracy"]
            self.log(f"val_{name}", value, on_epoch=True, prog_bar=prog_bar)

        self.val_metrics.reset()

    def on_test_epoch_end(self) -> None:
        metrics = self.test_metrics.compute()

        for name, value in metrics.items():
            prog_bar = name in ["binary_f1score", "first_construction_index_accuracy"]
            self.log(f"test_{name}", value, on_epoch=True, prog_bar=prog_bar)

        # Reset all metrics
        self.test_metrics.reset()

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        return optimizer


def cli():
    return LightningCLI(
        LightningImageSequenceClassifier,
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
