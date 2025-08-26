import logging
from io import BytesIO
from pathlib import Path
from typing import Any

import lightning as L
import pandas as pd
import torch
from lightning.pytorch.cli import LightningCLI
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from buildetect.data import BuildingImageSequenceBatch, BuildingImageSequenceDataset
from buildetect.evaluation.classification_metrics import BuildingEvaluationMetrics
from buildetect.lightning.data.building_data import BuildingDataModule
from buildetect.models.hybrid_loss import HybridFirstEventLoss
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
        use_soft_labels: bool = False,
        lr: float = 1e-4,
        weight_decay: float = 1e-5,
        use_hybrid_loss: bool = False,
        hybrid_loss_lambda: float = 0.5,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.lr = lr
        self.weight_decay = weight_decay
        self.use_soft_labels = use_soft_labels
        self.use_hybrid_loss = use_hybrid_loss
        self.hybrid_loss_lambda = hybrid_loss_lambda

        self.feature_model = (
            ImageFeatureExtractor() if feature_model is None else feature_model
        )

        self.classifier = nn.Sequential(
            nn.Dropout(self.feature_model.config["dropout"]),
            nn.Linear(self.feature_model.lstm_output_dim, 1),
        )

        self.item_loss = nn.BCEWithLogitsLoss(reduction="mean", pos_weight=torch.tensor(1.0))
        if use_hybrid_loss:
            self.loss = HybridFirstEventLoss(
                item_loss=self.item_loss,
                reg_loss=nn.HuberLoss(reduction="mean"),
                lam=self.hybrid_loss_lambda,
                normalize=True,
            )
        else:
            self.loss = self.item_loss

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
        self.item_loss.pos_weight = loss_pos_weight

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
        targets = torch.cond(
            self.use_soft_labels,
            lambda: batch["is_constructed_confidence"],
            lambda: batch["is_constructed"].float(),
        )
        lengths = batch["lengths"]

        outputs = self.forward(images, img_ages, lengths)
        outputs = outputs.squeeze(-1)  # [B, T]

        if isinstance(self.loss, HybridFirstEventLoss):
            # hybrid loss needs padded [B, T] + lengths
            loss = self.loss(outputs, targets, lengths)
            output_probs = torch.sigmoid(outputs)  # [B, T]

            preds = (output_probs > 0.5).int()
            targets_out = targets
        else:
            # item loss works fine on packed data
            packed_outputs = pack_padded_sequence(
                outputs, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            packed_targets = pack_padded_sequence(
                targets, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            masked_outputs = packed_outputs.data
            masked_targets = packed_targets.data

            loss = self.loss(masked_outputs, masked_targets)

            # restore for metrics
            output_probs, _ = pad_packed_sequence(packed_outputs, batch_first=True)
            output_probs = torch.sigmoid(output_probs)  # [B, T]

            preds = (torch.sigmoid(masked_outputs) > 0.5).int()
            targets_out = masked_targets

        # metrics
        if stage == "train":
            if batch_idx % self.update_metrics_every == 0:
                self.train_metrics.update(batch, output_probs)
        elif stage == "val":
            self.val_metrics.update(batch, output_probs)
        elif stage == "test":
            self.test_metrics.update(batch, output_probs)

        return loss, preds, targets_out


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

    # def configure_optimizers(self):
    #     optimizer = torch.optim.Adam(
    #         self.parameters(),
    #         lr=self.lr,
    #         weight_decay=self.weight_decay,
    #     )
    #     return optimizer

    def to_onnx(
        self,
        file_path: str | Path | BytesIO | None = None,
        input_sample: Any | None = None,
        image_channels: int = 4,
        **kwargs: Any,
    ) -> None:
        if input_sample is None:
            input_sample = (
                torch.randn(1, 3, image_channels, 224, 224),
                torch.randn(1, 3),
                torch.tensor([3]),
            )

        # Outputs warning:
        #   Exporting a model to ONNX with a batch_size other than 1, with a variable length with
        #   LSTM can cause an error when running the ONNX model with a different batch size.
        #   Make sure to save the model with a batch size of 1, or define the initial states (h0/c0)
        #   as inputs of the model.
        # But seems to work fine.

        super().to_onnx(
            file_path,
            input_sample,
            input_names=["images", "img_ages", "lengths"],
            output_names=["logits"],
            dynamic_axes={
                "images": {0: "batch_size", 1: "seq_len"},
                "img_ages": {0: "batch_size", 1: "seq_len"},
                "lengths": {0: "batch_size"},
                "logits": {0: "batch_size", 1: "seq_len"},
            },
            **kwargs,
        )


def cli():
    return LightningCLI(
        LightningImageSequenceClassifier,
        BuildingDataModule,
        trainer_defaults={
            "max_epochs": 10,
            "log_every_n_steps": 5,
        },
        # subclass_mode_model=True,
        seed_everything_default=69420,
        # run=False,
    )


def export():
    import argparse

    parser = argparse.ArgumentParser(
        description="Export the LightningImageSequenceClassifier model to ONNX format."
    )
    parser.add_argument("ckpt_path", type=str, help="Path to the checkpoint file.")
    # parser.add_argument(
    #     "output_path", type=str,
    #     default="model.onnx",
    #     help="Path to save the exported ONNX model."
    # )

    args = parser.parse_args()

    checkpoint_path = Path(args.ckpt_path)

    if checkpoint_path.parent.name == "checkpoints":
        version_dir = checkpoint_path.parent.parent
        dest = version_dir / "model.onnx"
    else:
        dest = checkpoint_path.parent / "model.onnx"

    model = LightningImageSequenceClassifier.load_from_checkpoint(checkpoint_path)
    model.to_onnx(dest)

    logger.info(f"Model exported to {dest}")

    return 0


if __name__ == "__main__":
    cli()
