import logging

import lightning as L
import pandas as pd
import torch
import torchmetrics
from lightning.pytorch.cli import LightningCLI
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from buildetect.data import BuildingImageSequenceBatch, BuildingImageSequenceDataset
from buildetect.lightning.data.building_data import BuildingDataModule
from buildetect.models.image_feature_extractor import (
    ImageFeatureExtractor,
)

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
        log_every_n_steps: int = 20,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.lr = lr
        self.weight_decay = weight_decay
        self.log_every_n_steps = log_every_n_steps

        self.feature_model = (
            ImageFeatureExtractor() if feature_model is None else feature_model
        )

        self.classifier = nn.Sequential(
            nn.Dropout(self.feature_model.config["dropout"]),
            nn.Linear(self.feature_model.lstm_output_dim, 1),
        )

        self.loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(1.0))

        self._init_metrics()

    def _init_metrics(self):
        metric_kwargs = {"task": "binary", "num_classes": 2}

        self.train_accuracy = torchmetrics.Accuracy(**metric_kwargs)
        self.train_balanced_accuracy = torchmetrics.Accuracy(
            **metric_kwargs, average="macro"
        )
        self.train_precision = torchmetrics.Precision(**metric_kwargs)
        self.train_recall = torchmetrics.Recall(**metric_kwargs)
        self.train_f1 = torchmetrics.F1Score(**metric_kwargs)
        self.train_mcc = torchmetrics.MatthewsCorrCoef(**metric_kwargs)

        self.val_accuracy = torchmetrics.Accuracy(**metric_kwargs)
        self.val_balanced_accuracy = torchmetrics.Accuracy(
            **metric_kwargs, average="macro"
        )
        self.val_precision = torchmetrics.Precision(**metric_kwargs)
        self.val_recall = torchmetrics.Recall(**metric_kwargs)
        self.val_f1 = torchmetrics.F1Score(**metric_kwargs)
        self.val_mcc = torchmetrics.MatthewsCorrCoef(**metric_kwargs)

        self.test_accuracy = torchmetrics.Accuracy(**metric_kwargs)
        self.test_balanced_accuracy = torchmetrics.Accuracy(
            **metric_kwargs, average="macro"
        )
        self.test_precision = torchmetrics.Precision(**metric_kwargs)
        self.test_recall = torchmetrics.Recall(**metric_kwargs)
        self.test_f1 = torchmetrics.F1Score(**metric_kwargs)
        self.test_mcc = torchmetrics.MatthewsCorrCoef(**metric_kwargs)

    def on_train_start(self) -> None:
        dataloader = self.trainer.train_dataloader

        assert dataloader is not None
        assert isinstance(dataloader.dataset, BuildingImageSequenceDataset)

        loss_pos_weight = get_loss_pos_weight(dataloader.dataset.image_metadata)
        self.loss.pos_weight = loss_pos_weight

    def forward(self, img_batch: torch.Tensor, img_age_batch: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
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

        preds = (torch.sigmoid(masked_outputs) > 0.5).int()
        targets_int = masked_targets.int()

        if stage == "train":
            self.train_accuracy(preds, targets_int)
            self.train_balanced_accuracy(preds, targets_int)
            self.train_precision(preds, targets_int)
            self.train_recall(preds, targets_int)
            self.train_f1(preds, targets_int)
            self.train_mcc(preds, targets_int)
        elif stage == "val":
            self.val_accuracy(preds, targets_int)
            self.val_balanced_accuracy(preds, targets_int)
            self.val_precision(preds, targets_int)
            self.val_recall(preds, targets_int)
            self.val_f1(preds, targets_int)
            self.val_mcc(preds, targets_int)
        elif stage == "test":
            self.test_accuracy(preds, targets_int)
            self.test_balanced_accuracy(preds, targets_int)
            self.test_precision(preds, targets_int)
            self.test_recall(preds, targets_int)
            self.test_f1(preds, targets_int)
            self.test_mcc(preds, targets_int)

        return loss, preds, targets_int

    def training_step(
        self, batch: BuildingImageSequenceBatch, batch_idx: int
    ) -> torch.Tensor:
        loss, preds, targets = self._shared_step(batch, batch_idx, "train")
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(
        self, batch: BuildingImageSequenceBatch, batch_idx: int
    ) -> torch.Tensor:
        loss, preds, targets = self._shared_step(batch, batch_idx, "val")
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def test_step(
        self, batch: BuildingImageSequenceBatch, batch_idx: int
    ) -> torch.Tensor:
        loss, preds, targets = self._shared_step(batch, batch_idx, "test")
        self.log("test_loss", loss, on_step=False, on_epoch=True)
        return loss

    def on_train_epoch_end(self) -> None:
        metrics = {
            "train_accuracy": self.train_accuracy.compute(),
            "train_balanced_accuracy": self.train_balanced_accuracy.compute(),
            "train_precision": self.train_precision.compute(),
            "train_recall": self.train_recall.compute(),
            "train_f1": self.train_f1.compute(),
            "train_mcc": self.train_mcc.compute(),
        }

        for name, value in metrics.items():
            self.log(name, value, on_epoch=True)

        self.train_accuracy.reset()
        self.train_balanced_accuracy.reset()
        self.train_precision.reset()
        self.train_recall.reset()
        self.train_f1.reset()
        self.train_mcc.reset()

    def on_validation_epoch_end(self) -> None:
        metrics = {
            "val_accuracy": self.val_accuracy.compute(),
            "val_balanced_accuracy": self.val_balanced_accuracy.compute(),
            "val_precision": self.val_precision.compute(),
            "val_recall": self.val_recall.compute(),
            "val_f1": self.val_f1.compute(),
            "val_mcc": self.val_mcc.compute(),
        }

        for name, value in metrics.items():
            self.log(
                name, value, on_epoch=True, prog_bar=(name in ["val_mcc", "val_f1"])
            )

        self.val_accuracy.reset()
        self.val_balanced_accuracy.reset()
        self.val_precision.reset()
        self.val_recall.reset()
        self.val_f1.reset()
        self.val_mcc.reset()

    def on_test_epoch_end(self) -> None:
        metrics = {
            "test_accuracy": self.test_accuracy.compute(),
            "test_balanced_accuracy": self.test_balanced_accuracy.compute(),
            "test_precision": self.test_precision.compute(),
            "test_recall": self.test_recall.compute(),
            "test_f1": self.test_f1.compute(),
            "test_mcc": self.test_mcc.compute(),
        }

        for name, value in metrics.items():
            self.log(name, value, on_epoch=True)

        self.test_accuracy.reset()
        self.test_balanced_accuracy.reset()
        self.test_precision.reset()
        self.test_recall.reset()
        self.test_f1.reset()
        self.test_mcc.reset()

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
        trainer_defaults={"max_epochs": 10},
        # subclass_mode_model=True,
        seed_everything_default=42,
        # run=False,
    )


if __name__ == "__main__":
    cli()
